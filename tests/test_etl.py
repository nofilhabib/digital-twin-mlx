"""End-to-end tests for streaming ETL normalization, burst coalescing, and SQL safety."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from digital_twin.etl import ChatDBExtractor, apple_timestamp_to_datetime
from digital_twin.lora import validate_chatml_dataset
from digital_twin.synthetic_db import generate_synthetic_chat_db, unix_to_apple_ns


def test_apple_timestamp_conversion_seconds_and_nanoseconds() -> None:
    dt_sec = apple_timestamp_to_datetime(0)
    assert dt_sec.year == 2001 and dt_sec.month == 1 and dt_sec.day == 1

    dt_ns = apple_timestamp_to_datetime(10 * 1_000_000_000)
    assert dt_ns.year == 2001 and dt_ns.second == 10


def test_end_to_end_etl_burst_coalescing_and_sql_injection_safety(tmp_path: Path) -> None:
    db_path = tmp_path / "synthetic.db"
    out_dir = tmp_path / "dataset"

    generate_synthetic_chat_db(db_path, num_pairs=400, seed=7, clean_ratio=0.9)
    extractor = ChatDBExtractor(db_path, batch_size=64)

    # SQL injection payload must be safely bound as parameter and yield 0 rows
    inj_pairs, inj_raw, _, _ = extractor.extract_pairs("' OR '1'='1")
    assert inj_raw == 0
    assert inj_pairs == []

    report = extractor.export_jsonl("+15550100001", out_dir, train_ratio=0.9, seed=7)
    assert report.total_pairs > 300
    assert report.train_pairs + report.valid_pairs == report.total_pairs
    assert report.filter_stats.rejected_semantic > 0
    assert report.filter_stats.rejected_tapback > 0
    assert report.filter_stats.rejected_attachment > 0

    val_report = validate_chatml_dataset(out_dir)
    assert val_report.train_count == report.train_pairs
    assert val_report.valid_count == report.valid_pairs


def test_burst_coalescing_merges_multi_bubble_turns(tmp_path: Path) -> None:
    db_path = tmp_path / "burst.db"
    generate_synthetic_chat_db(db_path, num_pairs=0, seed=1)

    conn = sqlite3.connect(str(db_path))
    try:
        t0 = 1_762_000_000.0
        rows = [
            (1, "g1", "hey quick question", None, 1, unix_to_apple_ns(t0), 0, 0, 0),
            (2, "g2", "are we shipping today", None, 1, unix_to_apple_ns(t0 + 4), 0, 0, 0),
            (3, "g3", "Yes", None, 1, unix_to_apple_ns(t0 + 10), 1, 0, 0),
            (4, "g4", "pushing tag right now", None, 1, unix_to_apple_ns(t0 + 12), 1, 0, 0),
        ]
        with conn:
            conn.executemany(
                """
                INSERT INTO message(
                    ROWID, guid, text, attributedBody, handle_id,
                    date, is_from_me, associated_message_type, cache_has_attachments
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
    finally:
        conn.close()

    extractor = ChatDBExtractor(db_path, burst_window_seconds=60)
    pairs, _, coalesced_turns, _ = extractor.extract_pairs("+15550100001")
    assert coalesced_turns == 2
    assert len(pairs) == 1
    assert pairs[0]["messages"][1]["content"] == "hey quick question are we shipping today"
    assert pairs[0]["messages"][2]["content"] == "yes pushing tag right now"
