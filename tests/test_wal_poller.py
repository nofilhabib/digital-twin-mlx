"""Multi-threaded WAL concurrency tests proving zero-lock non-blocking polling."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from digital_twin.synthetic_db import generate_synthetic_chat_db, unix_to_apple_ns
from digital_twin.wal_poller import WALMessagePoller


def test_wal_concurrent_writer_and_non_blocking_poller(tmp_path: Path) -> None:
    db_path = tmp_path / "live_wal.db"
    generate_synthetic_chat_db(db_path, num_pairs=10, seed=99, enable_wal=True)

    total_writes = 300
    writer_errors: list[BaseException] = []
    poller_errors: list[BaseException] = []
    observed_contents: list[str] = []
    done_writing = threading.Event()

    with WALMessagePoller(db_path, "+15550100001", max_history=10) as poller:
        assert poller.journal_mode == "wal"
        poller.hydrate(limit=15)

        def writer_loop() -> None:
            conn = sqlite3.connect(str(db_path), timeout=5.0)
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                base_ts = 1_762_100_000.0
                for idx in range(total_writes):
                    with conn:
                        conn.execute(
                            """
                            INSERT INTO message(
                                guid, text, handle_id, date, is_from_me,
                                associated_message_type, cache_has_attachments
                            ) VALUES (?, ?, 1, ?, 0, 0, 0)
                            """,
                            (
                                f"live-guid-{idx}",
                                f"stream message {idx}",
                                unix_to_apple_ns(base_ts + idx),
                            ),
                        )
                    if idx % 25 == 0:
                        time.sleep(0.001)
            except BaseException as exc:  # pragma: no cover - asserted empty below
                writer_errors.append(exc)
            finally:
                conn.close()
                done_writing.set()

        writer = threading.Thread(target=writer_loop, daemon=True)
        writer.start()

        while not done_writing.is_set():
            try:
                batch = poller.poll_once()
                observed_contents.extend(msg.content for msg in batch)
            except BaseException as exc:  # pragma: no cover - asserted empty below
                poller_errors.append(exc)
            time.sleep(0.0005)

        writer.join(timeout=5.0)
        # Final drain after writer finishes
        observed_contents.extend(msg.content for msg in poller.poll_once())

        assert not writer_errors
        assert not poller_errors
        assert len(observed_contents) == total_writes
        assert observed_contents == [f"stream message {i}" for i in range(total_writes)]
        # Context window stays strictly bounded to max_history=10
        assert len(poller.context_window()) == 10
