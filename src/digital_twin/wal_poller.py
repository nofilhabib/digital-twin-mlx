"""Non-blocking SQLite WAL-synchronized real-time message poller."""

from __future__ import annotations

import os
import sqlite3
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

from .filtering import PersonaPolicy, SemanticFilter, StyleEnforcer


@dataclass(frozen=True)
class PolledMessage:
    """Message record observed incrementally from the SQLite WAL stream."""

    rowid: int
    guid: str
    is_from_me: bool
    role: str
    content: str
    raw_date: int


class WALMessagePoller:
    """Read-only SQLite WAL poller using monotonic ROWID watermarks and stat fast-paths.

    Maintains a persistent read-only connection (`mode=ro`, `PRAGMA query_only=ON`)
    so concurrent writers committing transactions into the `-wal` file never block
    or contend with incremental reads.
    """

    def __init__(
        self,
        db_path: Path,
        target_handle: str,
        *,
        max_history: int = 10,
        busy_timeout_ms: int = 250,
        policy: PersonaPolicy | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.wal_path = Path(f"{self.db_path}-wal")
        self.target_handle = target_handle
        self.max_history = max_history
        self.busy_timeout_ms = busy_timeout_ms
        self.policy = policy or PersonaPolicy()
        self._filter = SemanticFilter(self.policy)
        self._style = StyleEnforcer(self.policy)

        self._conn: sqlite3.Connection | None = None
        self.last_rowid: int = 0
        self._seen_guids: set[str] = set()
        self._history: deque[PolledMessage] = deque(maxlen=max_history)
        self._last_wal_stat: tuple[int, int] | None = None

    def open(self) -> WALMessagePoller:
        if self._conn is not None:
            return self
        if not self.db_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {self.db_path}")

        uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=self.busy_timeout_ms / 1000.0)
        conn.execute("PRAGMA query_only = ON;")
        conn.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)};")
        conn.execute("PRAGMA temp_store = MEMORY;")
        self._conn = conn
        return self

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> WALMessagePoller:
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def journal_mode(self) -> str:
        conn = self._require_conn()
        row = conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else "unknown"

    def context_window(self, *, exclude_guid: str | None = None) -> list[dict[str, str]]:
        """Builds clean LLM history messages with trigger prefixes stripped to prevent loops."""
        result: list[dict[str, str]] = []
        for msg in self._history:
            if exclude_guid is not None and msg.guid == exclude_guid:
                continue
            cleaned = self._style.strip_trigger_prefix(msg.content)
            if cleaned:
                result.append({"role": msg.role, "content": cleaned})
        return result

    def hydrate(self, limit: int | None = None) -> list[PolledMessage]:
        """Loads the initial trailing window and establishes the high-watermark ROWID."""
        conn = self._require_conn()
        fetch_limit = limit if limit is not None else self.max_history
        query = """
        SELECT m.ROWID, m.guid, m.is_from_me, m.text, m.attributedBody,
               COALESCE(m.associated_message_type, 0), m.date
        FROM message AS m
        INNER JOIN handle AS h ON m.handle_id = h.ROWID
        WHERE h.id = ?
        ORDER BY m.ROWID DESC
        LIMIT ?
        """
        rows = conn.execute(query, (self.target_handle, fetch_limit)).fetchall()
        rows.reverse()

        hydrated: list[PolledMessage] = []
        for row in rows:
            msg = self._row_to_message(row)
            self.last_rowid = max(self.last_rowid, int(row[0]))
            self._seen_guids.add(str(row[1]))
            if msg is not None:
                self._history.append(msg)
                hydrated.append(msg)

        self._record_wal_stat()
        return hydrated

    def poll_once(self, *, use_wal_stat_fastpath: bool = False) -> list[PolledMessage]:
        """Fetches newly committed rows strictly above `last_rowid` without blocking writers."""
        conn = self._require_conn()

        if use_wal_stat_fastpath and self._wal_unchanged():
            return []

        query = """
        SELECT m.ROWID, m.guid, m.is_from_me, m.text, m.attributedBody,
               COALESCE(m.associated_message_type, 0), m.date
        FROM message AS m
        INNER JOIN handle AS h ON m.handle_id = h.ROWID
        WHERE m.ROWID > ? AND h.id = ?
        ORDER BY m.ROWID ASC
        """
        rows = conn.execute(query, (self.last_rowid, self.target_handle)).fetchall()
        self._record_wal_stat()

        new_messages: list[PolledMessage] = []
        for row in rows:
            rowid = int(row[0])
            guid = str(row[1])
            self.last_rowid = max(self.last_rowid, rowid)
            if guid in self._seen_guids:
                continue
            self._seen_guids.add(guid)

            msg = self._row_to_message(row)
            if msg is not None:
                self._history.append(msg)
                new_messages.append(msg)

        return new_messages

    def _row_to_message(
        self, row: tuple[int, str, int, str | None, bytes | None, int, int]
    ) -> PolledMessage | None:
        rowid, guid, is_from_me, text_col, attr_body, assoc_type, raw_date = row
        payload: str | bytes | None = text_col if text_col is not None else attr_body
        decision = self._filter.evaluate(
            payload,
            associated_message_type=int(assoc_type or 0),
            enforce_persona_semantics=False,
        )
        if not decision.accepted:
            return None

        is_me = bool(is_from_me)
        return PolledMessage(
            rowid=int(rowid),
            guid=str(guid),
            is_from_me=is_me,
            role="assistant" if is_me else "user",
            content=decision.cleaned_text,
            raw_date=int(raw_date),
        )

    def _wal_unchanged(self) -> bool:
        if not self.wal_path.exists():
            return False
        st = os.stat(self.wal_path)
        current = (st.st_mtime_ns, st.st_size)
        return self._last_wal_stat is not None and current == self._last_wal_stat

    def _record_wal_stat(self) -> None:
        if self.wal_path.exists():
            st = os.stat(self.wal_path)
            self._last_wal_stat = (st.st_mtime_ns, st.st_size)

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            return self.open()._require_conn()
        return self._conn
