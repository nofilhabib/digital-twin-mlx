"""Tests for LoRA config parsing, dataset validation, and dual-mode agent inference."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from digital_twin.inference import (
    DeterministicMockBackend,
    DigitalTwinAgent,
    DryRunDispatcher,
)
from digital_twin.lora import LoRAConfig, validate_chatml_dataset
from digital_twin.synthetic_db import generate_synthetic_chat_db, unix_to_apple_ns
from digital_twin.wal_poller import WALMessagePoller


def test_lora_config_yaml_and_command_builders(tmp_path: Path) -> None:
    repo_cfg_path = Path(__file__).resolve().parents[1] / "configs" / "lora_llama3_8b.yaml"
    cfg = LoRAConfig.from_yaml(repo_cfg_path)

    assert cfg.model == "mlx-community/Meta-Llama-3-8B-Instruct-4bit"
    assert cfg.iters == 3000
    assert cfg.lora_parameters.rank == 16
    assert cfg.lora_parameters.alpha == 32.0

    roundtrip_path = tmp_path / "roundtrip.yaml"
    cfg.save_yaml(roundtrip_path)
    reloaded = LoRAConfig.from_yaml(roundtrip_path)
    assert reloaded == cfg

    train_cmd = cfg.build_mlx_train_command(config_path=repo_cfg_path)
    assert "mlx_lm" in train_cmd
    assert "lora" in train_cmd
    assert "--iters" in train_cmd and "3000" in train_cmd
    assert "--grad-checkpoint" in train_cmd

    fuse_cmd = cfg.build_mlx_fuse_command(save_path=tmp_path / "fused")
    assert "fuse" in fuse_cmd
    assert str(tmp_path / "fused") in fuse_cmd


def test_validate_chatml_dataset_rejects_malformed_jsonl(tmp_path: Path) -> None:
    (tmp_path / "train.jsonl").write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "assistant", "content": "hi"},
                    {"role": "user", "content": "check"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "valid.jsonl").write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "yo"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="trailing assistant"):
        validate_chatml_dataset(tmp_path)

    (tmp_path / "train.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "only one turn"}]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=">= 2 turns"):
        validate_chatml_dataset(tmp_path)


def test_digital_twin_agent_dual_mode_and_trigger_loop_prevention(tmp_path: Path) -> None:
    db_path = tmp_path / "agent.db"
    generate_synthetic_chat_db(db_path, num_pairs=2, seed=5)

    with WALMessagePoller(db_path, "+15550100001", max_history=10) as poller:
        poller.hydrate(limit=10)
        backend = DeterministicMockBackend(canned_reply='  "Metrics Look Solid"\nExtra line  ')
        dispatcher = DryRunDispatcher()
        agent = DigitalTwinAgent(poller, backend, dispatcher)

        conn = sqlite3.connect(str(db_path))
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO message(guid, text, handle_id, date, is_from_me)
                    VALUES
                        ('m-bg', '@twin old prompt that must be stripped', 1, ?, 0),
                        ('m-twin', '@twin check status', 1, ?, 0),
                        ('m-asst', '@assistant summarize cpu usage', 1, ?, 0)
                    """,
                    (
                        unix_to_apple_ns(1_762_200_000.0),
                        unix_to_apple_ns(1_762_200_005.0),
                        unix_to_apple_ns(1_762_200_010.0),
                    ),
                )
        finally:
            conn.close()

        records = agent.process_tick()
        assert [r.trigger_mode for r in records] == ["TWIN_MODE", "TWIN_MODE", "ASSISTANT_MODE"]
        # Twin mode normalizes to lowercase and removes quotes/extra lines
        assert records[1].output_text == "metrics look solid"
        # Assistant mode preserves standard capitalization
        assert records[2].output_text == "Metrics Look Solid"

        # Ensure prior '@twin' trigger prefix was stripped from context history to avoid loops
        assistant_prompt = backend.recorded_prompts[2]
        history_texts = [m["content"] for m in assistant_prompt]
        assert not any("@twin" in txt.lower() for txt in history_texts)
        assert len(dispatcher.sent_messages) == 3
