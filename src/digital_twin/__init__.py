"""High-throughput SQLite WAL ETL, semantic filtering, and Apple MLX LoRA package."""

from .etl import ChatDBExtractor, ContextWindow, ETLReport, NormalizedMessage
from .filtering import (
    FilterDecision,
    FilterStats,
    PersonaPolicy,
    PersonaStylePipeline,
    SemanticFilter,
    StyleEnforcer,
    clean_apple_artifacts,
)
from .inference import (
    AgentDispatchRecord,
    AppleScriptDispatcher,
    DeterministicMockBackend,
    DigitalTwinAgent,
    DryRunDispatcher,
    MLXInferenceEngine,
)
from .lora import DatasetValidationReport, LoRAConfig, LoRAParameters, validate_chatml_dataset
from .synthetic_db import SyntheticDBStats, generate_synthetic_chat_db
from .wal_poller import PolledMessage, WALMessagePoller

__all__ = [
    "AgentDispatchRecord",
    "AppleScriptDispatcher",
    "ChatDBExtractor",
    "ContextWindow",
    "DatasetValidationReport",
    "DeterministicMockBackend",
    "DigitalTwinAgent",
    "DryRunDispatcher",
    "ETLReport",
    "FilterDecision",
    "FilterStats",
    "LoRAConfig",
    "LoRAParameters",
    "MLXInferenceEngine",
    "NormalizedMessage",
    "PersonaPolicy",
    "PersonaStylePipeline",
    "PolledMessage",
    "SemanticFilter",
    "StyleEnforcer",
    "SyntheticDBStats",
    "WALMessagePoller",
    "clean_apple_artifacts",
    "generate_synthetic_chat_db",
    "validate_chatml_dataset",
]
