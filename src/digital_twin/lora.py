"""Apple MLX LoRA fine-tuning configuration, dataset validation, and CLI command builders."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class LoRAParameters:
    """Low-Rank Adaptation hyper-parameters targeting MLX linear projections."""

    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    scale: float = 2.0


@dataclass(frozen=True)
class LoRAConfig:
    """Reproducible Apple MLX LoRA training specification for Llama 3 8B."""

    model: str = "mlx-community/Meta-Llama-3-8B-Instruct-4bit"
    data_dir: Path = Path("data")
    adapter_path: Path = Path("adapters/llama3-persona-lora")
    train: bool = True
    fine_tune_type: str = "lora"
    iters: int = 3000
    batch_size: int = 4
    learning_rate: float = 1e-5
    num_layers: int = 16
    lora_parameters: LoRAParameters = field(default_factory=LoRAParameters)
    max_seq_length: int = 512
    steps_per_report: int = 50
    steps_per_eval: int = 200
    save_every: int = 500
    grad_checkpoint: bool = True
    seed: int = 42

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> LoRAConfig:
        raw: dict[str, Any] = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        lora_raw = raw.get("lora_parameters", {})
        params = LoRAParameters(
            rank=int(lora_raw.get("rank", 16)),
            alpha=float(lora_raw.get("alpha", 32.0)),
            dropout=float(lora_raw.get("dropout", 0.05)),
            scale=float(lora_raw.get("scale", 2.0)),
        )
        return cls(
            model=str(raw.get("model", cls.model)),
            data_dir=Path(raw.get("data_dir", cls.data_dir)),
            adapter_path=Path(raw.get("adapter_path", cls.adapter_path)),
            train=bool(raw.get("train", True)),
            fine_tune_type=str(raw.get("fine_tune_type", "lora")),
            iters=int(raw.get("iters", 3000)),
            batch_size=int(raw.get("batch_size", 4)),
            learning_rate=float(raw.get("learning_rate", 1e-5)),
            num_layers=int(raw.get("num_layers", 16)),
            lora_parameters=params,
            max_seq_length=int(raw.get("max_seq_length", 512)),
            steps_per_report=int(raw.get("steps_per_report", 50)),
            steps_per_eval=int(raw.get("steps_per_eval", 200)),
            save_every=int(raw.get("save_every", 500)),
            grad_checkpoint=bool(raw.get("grad_checkpoint", True)),
            seed=int(raw.get("seed", 42)),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["data_dir"] = str(self.data_dir)
        payload["adapter_path"] = str(self.adapter_path)
        return payload

    def save_yaml(self, yaml_path: Path) -> None:
        yaml_path = Path(yaml_path)
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        yaml_path.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8"
        )

    def build_mlx_train_command(self, *, config_path: Path | None = None) -> list[str]:
        """Builds an argv list invoking `mlx_lm lora` without shell interpolation."""
        cmd = [
            sys.executable,
            "-m",
            "mlx_lm",
            "lora",
            "--model",
            self.model,
            "--data",
            str(self.data_dir),
            "--adapter-path",
            str(self.adapter_path),
            "--iters",
            str(self.iters),
            "--batch-size",
            str(self.batch_size),
            "--learning-rate",
            str(self.learning_rate),
            "--num-layers",
            str(self.num_layers),
            "--max-seq-length",
            str(self.max_seq_length),
            "--seed",
            str(self.seed),
        ]
        if self.train:
            cmd.append("--train")
        if self.grad_checkpoint:
            cmd.append("--grad-checkpoint")
        if config_path is not None:
            cmd.extend(["--config", str(config_path)])
        return cmd

    def build_mlx_fuse_command(self, *, save_path: Path) -> list[str]:
        """Builds an argv list fusing trained LoRA adapters into the quantized base weights."""
        return [
            sys.executable,
            "-m",
            "mlx_lm",
            "fuse",
            "--model",
            self.model,
            "--adapter-path",
            str(self.adapter_path),
            "--save-path",
            str(save_path),
        ]


@dataclass(frozen=True)
class DatasetValidationReport:
    """Validation metrics for MLX `train.jsonl` / `valid.jsonl` ChatML files."""

    train_count: int
    valid_count: int
    total_examples: int


def validate_chatml_dataset(data_dir: Path) -> DatasetValidationReport:
    """Validates that `train.jsonl` and `valid.jsonl` conform to MLX ChatML schema."""
    data_dir = Path(data_dir)
    train_path = data_dir / "train.jsonl"
    valid_path = data_dir / "valid.jsonl"

    if not train_path.exists():
        raise FileNotFoundError(f"Missing required training split: {train_path}")
    if not valid_path.exists():
        raise FileNotFoundError(f"Missing required validation split: {valid_path}")

    train_count = _validate_split(train_path)
    valid_count = _validate_split(valid_path)
    return DatasetValidationReport(
        train_count=train_count,
        valid_count=valid_count,
        total_examples=train_count + valid_count,
    )


def _validate_split(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                raise ValueError(f"{path}:{line_no}: unexpected blank line")
            obj = json.loads(stripped)
            messages = obj.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"{path}:{line_no}: 'messages' must contain >= 2 turns")
            roles = [m.get("role") for m in messages if isinstance(m, dict)]
            if "user" not in roles or roles[-1] != "assistant":
                raise ValueError(
                    f"{path}:{line_no}: expected user turn and trailing assistant turn, got {roles}"
                )
            for msg in messages:
                content = msg.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(f"{path}:{line_no}: empty message content")
            count += 1
    if count == 0:
        raise ValueError(f"{path}: dataset split is empty")
    return count
