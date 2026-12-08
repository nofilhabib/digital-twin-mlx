"""Command-line entrypoint for synthetic DB generation, ETL, validation, and LoRA commands."""

from __future__ import annotations

import argparse
from pathlib import Path

from .etl import ChatDBExtractor
from .filtering import PersonaPolicy
from .lora import LoRAConfig, validate_chatml_dataset
from .synthetic_db import generate_synthetic_chat_db


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="digital-twin",
        description="High-throughput SQLite WAL ETL and Apple MLX LoRA pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    syn = sub.add_parser("generate-synthetic", help="Generate a WAL-enabled synthetic chat.db")
    syn.add_argument("--db-path", type=Path, required=True)
    syn.add_argument("--pairs", type=int, default=36_000)
    syn.add_argument("--seed", type=int, default=42)
    syn.add_argument("--handle", type=str, default="+15550100001")

    etl = sub.add_parser("etl", help="Run streaming ETL and export ChatML JSONL splits")
    etl.add_argument("--db-path", type=Path, required=True)
    etl.add_argument("--handle", type=str, required=True)
    etl.add_argument("--output-dir", type=Path, default=Path("data"))
    etl.add_argument("--persona-name", type=str, default="AssistantTwin")
    etl.add_argument("--seed", type=int, default=42)

    val = sub.add_parser("validate-dataset", help="Validate MLX train/valid JSONL files")
    val.add_argument("--data-dir", type=Path, default=Path("data"))

    lora = sub.add_parser("lora-cmd", help="Print the MLX LoRA fine-tuning CLI invocation")
    lora.add_argument(
        "--config", type=Path, default=Path("configs/lora_llama3_8b.yaml")
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "generate-synthetic":
        stats = generate_synthetic_chat_db(
            args.db_path,
            num_pairs=args.pairs,
            seed=args.seed,
            target_handle=args.handle,
        )
        print(
            f"Generated {stats.total_messages} messages ({stats.target_pairs_generated} raw pairs) "
            f"in {stats.db_path} [journal_mode={stats.journal_mode}]"
        )
        return 0

    if args.command == "etl":
        policy = PersonaPolicy(persona_name=args.persona_name)
        extractor = ChatDBExtractor(args.db_path, policy=policy)
        etl_report = extractor.export_jsonl(
            args.handle, args.output_dir, seed=args.seed
        )
        print(
            f"Exported {etl_report.total_pairs} normalized pairs "
            f"(train={etl_report.train_pairs}, valid={etl_report.valid_pairs}) "
            f"from {etl_report.raw_rows_scanned} scanned rows."
        )
        return 0

    if args.command == "validate-dataset":
        val_report = validate_chatml_dataset(args.data_dir)
        print(
            f"Valid dataset: train={val_report.train_count}, valid={val_report.valid_count}, "
            f"total={val_report.total_examples}"
        )
        return 0

    if args.command == "lora-cmd":
        cfg = LoRAConfig.from_yaml(args.config)
        print(" ".join(cfg.build_mlx_train_command(config_path=args.config)))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
