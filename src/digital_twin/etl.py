"""High-throughput streaming ETL pipeline for normalizing SQLite `chat.db` interactions."""

from __future__ import annotations

import json
import random
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .filtering import FilterStats, PersonaPolicy, PersonaStylePipeline

APPLE_EPOCH_UNIX_OFFSET = 978_307_200


def apple_timestamp_to_datetime(raw_ts: int) -> datetime:
    """Converts Mac Core Data timestamps (seconds or nanoseconds since 2001-01-01) to UTC."""
    seconds = raw_ts / 1_000_000_000.0 if abs(raw_ts) >= 10_000_000_000 else float(raw_ts)
    return datetime.fromtimestamp(APPLE_EPOCH_UNIX_OFFSET + seconds, tz=timezone.utc)


@dataclass(frozen=True)
class NormalizedMessage:
    """Single cleaned, chronologically ordered chat message."""

    rowid: int
    guid: str
    is_from_me: bool
    text: str
    timestamp: datetime


@dataclass(frozen=True)
class ETLReport:
    """Telemetry summary produced by a full `ChatDBExtractor` run."""

    target_handle: str
    raw_rows_scanned: int
    coalesced_turns: int
    total_pairs: int
    train_pairs: int
    valid_pairs: int
    train_path: Path | None
    valid_path: Path | None
    filter_stats: FilterStats


def build_default_system_prompt(policy: PersonaPolicy) -> str:
    style_desc = "concise, lowercase, direct" if policy.enforce_lowercase else "concise, direct"
    return (
        f"You are {policy.persona_name}. Communicate in a {style_desc} conversational register "
        "using prior thread context without unnecessary filler."
    )


class ChatDBExtractor:
    """Streams SQLite `chat.db` records in read-only WAL mode and emits ChatML JSONL datasets."""

    def __init__(
        self,
        db_path: Path,
        *,
        policy: PersonaPolicy | None = None,
        batch_size: int = 4096,
        burst_window_seconds: int = 120,
    ) -> None:
        self.db_path = Path(db_path)
        self.policy = policy or PersonaPolicy()
        self.pipeline = PersonaStylePipeline(self.policy)
        self.batch_size = batch_size
        self.burst_window_seconds = burst_window_seconds

    def _connect_readonly(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {self.db_path}")
        uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.execute("PRAGMA query_only = ON;")
        conn.execute("PRAGMA busy_timeout = 500;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        return conn

    def iter_normalized_messages(
        self,
        target_handle: str,
        *,
        stats: FilterStats | None = None,
        counters: dict[str, int] | None = None,
    ) -> Iterator[NormalizedMessage]:
        """Yields sanitized messages for `target_handle` using parameterized chunked SQL."""
        conn = self._connect_readonly()
        query = """
        SELECT
            m.ROWID,
            m.guid,
            m.date,
            m.is_from_me,
            m.text,
            m.attributedBody,
            COALESCE(m.associated_message_type, 0) AS assoc_type
        FROM message AS m
        INNER JOIN handle AS h ON m.handle_id = h.ROWID
        WHERE h.id = ?
        ORDER BY m.date ASC, m.ROWID ASC
        """
        try:
            cursor = conn.execute(query, (target_handle,))
            while True:
                batch = cursor.fetchmany(self.batch_size)
                if not batch:
                    break
                for rowid, guid, raw_date, is_from_me, text_col, attr_body, assoc_type in batch:
                    if counters is not None:
                        counters["raw_rows"] = counters.get("raw_rows", 0) + 1
                    payload: str | bytes | None = (
                        text_col if text_col is not None else attr_body
                    )
                    is_me = bool(is_from_me)
                    decision = self.pipeline.process_candidate(
                        payload,
                        is_target_speaker=is_me,
                        associated_message_type=int(assoc_type or 0),
                        stats=stats,
                    )
                    if not decision.accepted:
                        continue
                    yield NormalizedMessage(
                        rowid=int(rowid),
                        guid=str(guid),
                        is_from_me=is_me,
                        text=decision.cleaned_text,
                        timestamp=apple_timestamp_to_datetime(int(raw_date)),
                    )
        finally:
            conn.close()

    def coalesce_turns(
        self, messages: Iterator[NormalizedMessage]
    ) -> list[NormalizedMessage]:
        """Merges consecutive same-speaker bubbles sent within `burst_window_seconds`."""
        turns: list[NormalizedMessage] = []
        for msg in messages:
            if (
                turns
                and turns[-1].is_from_me == msg.is_from_me
                and (msg.timestamp - turns[-1].timestamp).total_seconds()
                <= self.burst_window_seconds
            ):
                prev = turns[-1]
                turns[-1] = NormalizedMessage(
                    rowid=msg.rowid,
                    guid=msg.guid,
                    is_from_me=prev.is_from_me,
                    text=f"{prev.text} {msg.text}".strip(),
                    timestamp=msg.timestamp,
                )
            else:
                turns.append(msg)
        return turns

    def extract_pairs(
        self,
        target_handle: str,
        *,
        system_prompt: str | None = None,
    ) -> tuple[list[dict[str, Any]], int, int, FilterStats]:
        """Extracts normalized ChatML (incoming -> outgoing) interaction pairs."""
        stats = FilterStats()
        counters: dict[str, int] = {"raw_rows": 0}
        turns = self.coalesce_turns(
            self.iter_normalized_messages(target_handle, stats=stats, counters=counters)
        )

        prompt = system_prompt or build_default_system_prompt(self.policy)
        pairs: list[dict[str, Any]] = []
        idx = 0
        while idx < len(turns) - 1:
            incoming = turns[idx]
            outgoing = turns[idx + 1]
            if not incoming.is_from_me and outgoing.is_from_me:
                pairs.append(
                    {
                        "messages": [
                            {"role": "system", "content": prompt},
                            {"role": "user", "content": incoming.text},
                            {"role": "assistant", "content": outgoing.text},
                        ]
                    }
                )
                idx += 2
            else:
                idx += 1

        return pairs, counters["raw_rows"], len(turns), stats

    def export_jsonl(
        self,
        target_handle: str,
        output_dir: Path,
        *,
        train_ratio: float = 0.9,
        seed: int = 42,
        system_prompt: str | None = None,
    ) -> ETLReport:
        """Runs full ETL, deterministically splits train/valid, and writes MLX JSONL files."""
        if not 0.0 < train_ratio < 1.0:
            raise ValueError("train_ratio must be strictly between 0.0 and 1.0")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        pairs, raw_rows, coalesced_turns, stats = self.extract_pairs(
            target_handle, system_prompt=system_prompt
        )

        rng = random.Random(seed)
        shuffled = list(pairs)
        rng.shuffle(shuffled)

        split_idx = int(len(shuffled) * train_ratio)
        train_set = shuffled[:split_idx]
        valid_set = shuffled[split_idx:]

        train_path = output_dir / "train.jsonl"
        valid_path = output_dir / "valid.jsonl"

        self._write_jsonl(train_path, train_set)
        self._write_jsonl(valid_path, valid_set)

        return ETLReport(
            target_handle=target_handle,
            raw_rows_scanned=raw_rows,
            coalesced_turns=coalesced_turns,
            total_pairs=len(shuffled),
            train_pairs=len(train_set),
            valid_pairs=len(valid_set),
            train_path=train_path,
            valid_path=valid_path,
            filter_stats=stats,
        )

    @staticmethod
    def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False))
                handle.write("\n")


@dataclass
class ContextWindow:
    """Bounded FIFO context accumulator preserving chronological turn formatting."""

    max_turns: int = 10
    _items: list[dict[str, str]] = field(default_factory=list)

    def push(self, role: str, content: str) -> None:
        if not content:
            return
        self._items.append({"role": role, "content": content})
        if len(self._items) > self.max_turns:
            self._items = self._items[-self.max_turns :]

    def snapshot(self) -> list[dict[str, str]]:
        return list(self._items)
