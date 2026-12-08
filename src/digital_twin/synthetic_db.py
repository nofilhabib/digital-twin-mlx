"""Deterministic synthetic SQLite `chat.db` generator with WAL mode enabled.

Reproduces the core macOS Messages schema (`handle`, `chat`, `message`,
`chat_message_join`, `chat_handle_join`) without using any private or personal data.
"""

from __future__ import annotations

import random
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path

APPLE_EPOCH_UNIX_OFFSET = 978_307_200
NS_PER_SECOND = 1_000_000_000

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS handle (
    ROWID INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL UNIQUE,
    country TEXT DEFAULT 'us',
    service TEXT NOT NULL DEFAULT 'iMessage',
    uncanonicalized_id TEXT
);

CREATE TABLE IF NOT EXISTS chat (
    ROWID INTEGER PRIMARY KEY AUTOINCREMENT,
    guid TEXT NOT NULL UNIQUE,
    style INTEGER DEFAULT 45,
    state INTEGER DEFAULT 3,
    chat_identifier TEXT NOT NULL,
    service_name TEXT DEFAULT 'iMessage'
);

CREATE TABLE IF NOT EXISTS message (
    ROWID INTEGER PRIMARY KEY AUTOINCREMENT,
    guid TEXT NOT NULL UNIQUE,
    text TEXT,
    attributedBody BLOB,
    handle_id INTEGER NOT NULL DEFAULT 0,
    service TEXT DEFAULT 'iMessage',
    date INTEGER NOT NULL,
    date_read INTEGER DEFAULT 0,
    date_delivered INTEGER DEFAULT 0,
    is_from_me INTEGER NOT NULL DEFAULT 0,
    associated_message_type INTEGER NOT NULL DEFAULT 0,
    associated_message_guid TEXT,
    cache_has_attachments INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS chat_handle_join (
    chat_id INTEGER NOT NULL,
    handle_id INTEGER NOT NULL,
    UNIQUE(chat_id, handle_id)
);

CREATE TABLE IF NOT EXISTS chat_message_join (
    chat_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    message_date INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (chat_id, message_id)
);

CREATE INDEX IF NOT EXISTS idx_message_handle_date ON message(handle_id, date);
CREATE INDEX IF NOT EXISTS idx_message_handle_rowid ON message(handle_id, ROWID);
CREATE INDEX IF NOT EXISTS idx_message_date ON message(date);
"""

_INCOMING_PROMPTS: tuple[str, ...] = (
    "did you push the benchmark numbers yet",
    "what time are we syncing on the kernel build",
    "can you check the latency trace from node 4",
    "are we still meeting near the physics library at 3",
    "just sent over the updated calibration plot",
    "how did the sparse matrix solver run on m3",
    "do you want coffee before the seminar starts",
    "did the wal checkpoint complete cleanly under load",
    "let me know once the training loss flattens out",
    "which quantization preset gave lower perplexity",
    "did you see the latest compiler warning in CI",
    "can you review the protocol state diagram tonight",
    "where did you put the spectral baseline script",
    "are the unit tests green after the refactor",
    "want to grab lunch after the lecture ends",
    "how many lora layers are active in this run",
)

_CLEAN_REPLIES: tuple[str, ...] = (
    "yeah just pushed the final numbers, latency dropped by half",
    "on my way now, give me ten mins",
    "looks solid, zero lock contention under 500 writes per sec",
    "running the 16-layer lora pass right now",
    "already fixed it in the parser, CI is green",
    "let us meet outside the main hall at 3",
    "4-bit mlx build hit 95 tokens per second locally",
    "checked the trace, p99 stays under two milliseconds",
    "sounds good, bring the laptop and we can benchmark it",
    "done, cleaned up the dataset and exported the splits",
    "yeah i saw that, swapping it to a lock-free ring buffer",
    "keeping it lean, no extra dependencies needed",
    "eigenmode drift looks flat after taylor normalization",
    "give me five minutes to wrap this commit",
    "yep tested both 60hz and 120hz paths, exact match",
    "all assertions passed cleanly on the first run",
)

_UNCOOL_REPLIES: tuple[str, ...] = (
    "sorry i totally missed that earlier",
    "my bad, please forgive me for the delay",
    "didn't mean to hold up the build, sorry!",
    "I apologize for the confusion, as an AI language model I can help",
    "don't get mad, i will fix it right away",
)


@dataclass(frozen=True)
class SyntheticDBStats:
    """Summary counts describing a generated synthetic `chat.db` fixture."""

    db_path: Path
    target_handle: str
    secondary_handle: str
    total_messages: int
    target_pairs_generated: int
    attributed_body_count: int
    tapback_count: int
    attachment_noise_count: int
    semantic_noise_count: int
    journal_mode: str


def encode_streamtyped_blob(text: str) -> bytes:
    """Encodes UTF-8 text inside a synthetic Apple `streamtyped` NSString wrapper."""
    prefix = b"streamtyped\x81\xe8\x03\x84\x01@\x84\x84\x08NSString+\x01$"
    suffix = b"\x86\x84\x02iI\x01\x00NSDictionary__kIMMessagePartAttributeName"
    return prefix + text.encode("utf-8") + suffix


def unix_to_apple_ns(unix_timestamp: float) -> int:
    """Converts a Unix epoch timestamp (seconds) into Apple Core Data nanoseconds."""
    return int((unix_timestamp - APPLE_EPOCH_UNIX_OFFSET) * NS_PER_SECOND)


def generate_synthetic_chat_db(
    db_path: Path,
    *,
    num_pairs: int = 35_000,
    seed: int = 42,
    target_handle: str = "+15550100001",
    secondary_handle: str = "+15550100002",
    enable_wal: bool = True,
    clean_ratio: float = 0.94,
) -> SyntheticDBStats:
    """Generates a deterministic, WAL-enabled synthetic SQLite `chat.db` dataset.

    Defaults to 35,000+ clean-biased pairs (~75,000+ total message rows including
    binary `attributedBody` entries, tapback reactions, attachment noise,
    apologetic-phrase noise, and multi-handle isolation rows) so the full ETL
    reliably produces 33,000+ normalized interaction pairs.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{db_path}{suffix}")
        if sidecar.exists():
            sidecar.unlink()

    rng = random.Random(seed)
    conn = sqlite3.connect(str(db_path))
    try:
        if enable_wal:
            mode_row = conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            journal_mode = str(mode_row[0]).lower() if mode_row else "unknown"
            conn.execute("PRAGMA synchronous=NORMAL;")
        else:
            mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
            journal_mode = str(mode_row[0]).lower() if mode_row else "delete"

        conn.executescript(SCHEMA_SQL)

        conn.execute(
            "INSERT INTO handle(ROWID, id, country, service, uncanonicalized_id) VALUES (1, ?, 'us', 'iMessage', ?)",
            (target_handle, target_handle),
        )
        conn.execute(
            "INSERT INTO handle(ROWID, id, country, service, uncanonicalized_id) VALUES (2, ?, 'us', 'iMessage', ?)",
            (secondary_handle, secondary_handle),
        )
        conn.execute(
            "INSERT INTO chat(ROWID, guid, chat_identifier) VALUES (1, ?, ?)",
            (f"iMessage;-;{target_handle}", target_handle),
        )
        conn.execute(
            "INSERT INTO chat(ROWID, guid, chat_identifier) VALUES (2, ?, ?)",
            (f"iMessage;-;{secondary_handle}", secondary_handle),
        )
        conn.execute("INSERT INTO chat_handle_join(chat_id, handle_id) VALUES (1, 1), (2, 2)")

        # Start synthetic timeline on 2025-11-01T09:00:00Z
        base_unix = 1_761_987_600.0
        current_unix = base_unix

        message_rows: list[tuple[int, str, str | None, bytes | None, int, int, int, int, int]] = []
        join_rows: list[tuple[int, int, int]] = []

        rowid = 1
        attributed_count = 0
        tapback_count = 0
        attachment_count = 0
        semantic_noise_count = 0

        def next_guid() -> str:
            return f"syn-{rowid}-{uuid.UUID(int=rng.getrandbits(128))}"

        for idx in range(num_pairs):
            prompt_text = f"{_INCOMING_PROMPTS[idx % len(_INCOMING_PROMPTS)]} (#{idx})"
            current_unix += rng.randint(25, 180)
            in_ts = unix_to_apple_ns(current_unix)

            # 15% of incoming messages store payload in binary attributedBody with text=NULL
            if idx % 7 == 0:
                message_rows.append(
                    (
                        rowid,
                        next_guid(),
                        None,
                        encode_streamtyped_blob(prompt_text),
                        1,
                        in_ts,
                        0,
                        0,
                        0,
                    )
                )
                attributed_count += 1
            else:
                message_rows.append((rowid, next_guid(), prompt_text, None, 1, in_ts, 0, 0, 0))
            join_rows.append((1, rowid, in_ts))
            rowid += 1

            # Inject periodic attachment placeholder or tapback reaction between turns
            if idx % 20 == 3:
                current_unix += 2
                noise_ts = unix_to_apple_ns(current_unix)
                message_rows.append(
                    (rowid, next_guid(), "\ufffc", None, 1, noise_ts, 0, 0, 1)
                )
                join_rows.append((1, rowid, noise_ts))
                rowid += 1
                attachment_count += 1
            elif idx % 20 == 7:
                current_unix += 2
                tap_ts = unix_to_apple_ns(current_unix)
                message_rows.append(
                    (rowid, next_guid(), f'Liked "{prompt_text}"', None, 1, tap_ts, 0, 2000, 0)
                )
                join_rows.append((1, rowid, tap_ts))
                rowid += 1
                tapback_count += 1

            # Outgoing reply (mix of clean persona replies and intentionally rejected semantic noise)
            current_unix += rng.randint(4, 30)
            out_ts = unix_to_apple_ns(current_unix)
            is_clean = rng.random() < clean_ratio
            if is_clean:
                reply_text = f"{_CLEAN_REPLIES[idx % len(_CLEAN_REPLIES)]} [{idx}]"
            else:
                reply_text = _UNCOOL_REPLIES[idx % len(_UNCOOL_REPLIES)]
                semantic_noise_count += 1

            if idx % 9 == 0:
                message_rows.append(
                    (
                        rowid,
                        next_guid(),
                        None,
                        encode_streamtyped_blob(reply_text),
                        1,
                        out_ts,
                        1,
                        0,
                        0,
                    )
                )
                attributed_count += 1
            else:
                message_rows.append((rowid, next_guid(), reply_text, None, 1, out_ts, 1, 0, 0))
            join_rows.append((1, rowid, out_ts))
            rowid += 1

            # Every 12th pair has an immediate follow-up bubble within burst window (tests coalescing)
            if idx % 12 == 0 and is_clean:
                current_unix += 3
                burst_ts = unix_to_apple_ns(current_unix)
                message_rows.append((rowid, next_guid(), "ping me when ready", None, 1, burst_ts, 1, 0, 0))
                join_rows.append((1, rowid, burst_ts))
                rowid += 1

        # Add distractor messages for secondary_handle to prove parameterized handle isolation
        secondary_count = 0 if num_pairs == 0 else max(10, min(500, num_pairs // 20))
        for j in range(secondary_count):
            current_unix += 10
            ts_in = unix_to_apple_ns(current_unix)
            message_rows.append(
                (rowid, next_guid(), f"secondary prompt {j}", None, 2, ts_in, 0, 0, 0)
            )
            join_rows.append((2, rowid, ts_in))
            rowid += 1

            current_unix += 5
            ts_out = unix_to_apple_ns(current_unix)
            message_rows.append(
                (rowid, next_guid(), f"secondary reply {j}", None, 2, ts_out, 1, 0, 0)
            )
            join_rows.append((2, rowid, ts_out))
            rowid += 1

        with conn:
            conn.executemany(
                """
                INSERT INTO message(
                    ROWID, guid, text, attributedBody, handle_id,
                    date, is_from_me, associated_message_type, cache_has_attachments
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                message_rows,
            )
            conn.executemany(
                "INSERT INTO chat_message_join(chat_id, message_id, message_date) VALUES (?, ?, ?)",
                join_rows,
            )

        if enable_wal:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

        return SyntheticDBStats(
            db_path=db_path,
            target_handle=target_handle,
            secondary_handle=secondary_handle,
            total_messages=len(message_rows),
            target_pairs_generated=num_pairs,
            attributed_body_count=attributed_count,
            tapback_count=tapback_count,
            attachment_noise_count=attachment_count,
            semantic_noise_count=semantic_noise_count,
            journal_mode=journal_mode,
        )
    finally:
        conn.close()
