"""Tests for the deterministic synthetic SQLite `chat.db` generator."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from digital_twin.synthetic_db import generate_synthetic_chat_db


def test_schema_wal_mode_and_reproducibility(tmp_path: Path) -> None:
    db_a = tmp_path / "chat_a.db"
    db_b = tmp_path / "chat_b.db"

    stats_a = generate_synthetic_chat_db(db_a, num_pairs=250, seed=123)
    stats_b = generate_synthetic_chat_db(db_b, num_pairs=250, seed=123)

    assert stats_a.journal_mode == "wal"
    assert stats_a.total_messages == stats_b.total_messages
    assert stats_a.attributed_body_count > 0
    assert stats_a.tapback_count > 0
    assert stats_a.attachment_noise_count > 0
    assert stats_a.semantic_noise_count > 0

    conn_a = sqlite3.connect(str(db_a))
    conn_b = sqlite3.connect(str(db_b))
    try:
        tables = {
            row[0]
            for row in conn_a.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"handle", "chat", "message", "chat_handle_join", "chat_message_join"}.issubset(
            tables
        )
        rows_a = conn_a.execute(
            "SELECT guid, text, attributedBody, handle_id, is_from_me, associated_message_type "
            "FROM message ORDER BY ROWID"
        ).fetchall()
        rows_b = conn_b.execute(
            "SELECT guid, text, attributedBody, handle_id, is_from_me, associated_message_type "
            "FROM message ORDER BY ROWID"
        ).fetchall()
        assert rows_a == rows_b
    finally:
        conn_a.close()
        conn_b.close()
