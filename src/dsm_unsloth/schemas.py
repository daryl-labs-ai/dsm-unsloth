"""ML domain schemas for dsm-unsloth.

Immutable data contracts for training runs, metrics, evaluations,
artifacts, and dataset recipes. These schemas have ZERO dependencies
on DSM or Unsloth — they are pure data definitions.

Design rules:
    - All dataclasses are frozen (immutable)
    - All timestamps are ISO 8601 strings (not datetime objects)
    - All collections use tuple (not list) for hashability
    - Dict fields are present for JSON serialization but excluded from hashing
      via a custom __hash__ — only hashable fields participate in the hash
    - No logic beyond simple validation helpers
    - NOTE: frozen=True freezes the top-level container only; nested dict values
      are not deeply immutable. Callers should treat dict fields as read-only.
      Deep immutability via MappingProxyType is planned for V0.4.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, asdict
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class EventType(str, Enum):
    """Types of events that can occur during a training lifecycle."""

    TRAINING_START = "training_start"
    TRAINING_END = "training_end"
    EPOCH_END = "epoch_end"
    EVAL_COMPLETE = "eval_complete"
    ARTIFACT_EXPORTED = "artifact_exported"
    DATASET_PREPARED = "dataset_prepared"
    ERROR = "error"


class ArtifactKind(str, Enum):
    """Types of artifacts produced during training."""

    MODEL_WEIGHTS = "model_weights"
    LORA_ADAPTER = "lora_adapter"
    TOKENIZER = "tokenizer"
    EXPORT_GGUF = "export_gguf"
    EXPORT_SHARDED = "export_sharded"
    DATASET = "dataset"
    CONFIG = "config"


class RunStatus(str, Enum):
    """Status of a training run."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskType(str, Enum):
    """Types of training tasks."""

    SFT = "sft"
    DPO = "dpo"
    PPO = "ppo"
    GRPO = "grpo"
    KTO = "kto"
    CONTINUED_PRETRAINING = "continued_pretraining"


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainingRun:
    """Identity and metadata for a single training run.

    This is the root entity — all other schemas reference a run_id.
    """

    run_id: str
    model_name: str
    task_type: str  # TaskType value as string for flexibility
    status: str = RunStatus.PENDING.value
    started_at: str = ""
    ended_at: Optional[str] = None
    base_model_revision: Optional[str] = None
    parent_run_id: Optional[str] = None
    config_hash: Optional[str] = None
    dataset_hash: Optional[str] = None
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingRun:
        """Create from dict, filtering unknown keys."""
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


@dataclass(frozen=True)
class MetricEvent:
    """A single metric data point at a specific point in training.

    Stored as immutable snapshot — never updated after creation.
    """

    event_id: str
    run_id: str
    event_type: str  # EventType value as string
    metrics: dict[str, float] = field(default_factory=dict)
    epoch: Optional[int] = None
    step: Optional[int] = None
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __hash__(self) -> int:
        # metrics is a dict (unhashable) — hash only the other fields
        return hash((
            self.event_id, self.run_id, self.event_type,
            self.epoch, self.step, self.timestamp,
            tuple(sorted(self.metrics.items())),
        ))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MetricEvent:
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


@dataclass(frozen=True)
class EvalResult:
    """Result of an evaluation benchmark run against a model."""

    event_id: str
    run_id: str
    eval_name: str  # e.g. "eval_truthfulqa", "eval_mmlu"
    metrics: dict[str, float] = field(default_factory=dict)
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __hash__(self) -> int:
        return hash((
            self.event_id, self.run_id, self.eval_name,
            self.timestamp,
            tuple(sorted(self.metrics.items())),
        ))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalResult:
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


@dataclass(frozen=True)
class ExportArtifact:
    """Metadata record for an exported artifact.

    DSM stores ONLY metadata — the actual file stays on disk
    at file_path (managed by Unsloth / filesystem / object store).

    Integrity is verified by comparing file_hash (stored in DSM)
    against the real file's hash on demand.
    """

    artifact_id: str
    run_id: str
    kind: str  # ArtifactKind value as string
    name: str
    file_path: str
    file_hash: str  # SHA-256 of the file
    file_size_bytes: int = 0
    parent_artifact_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __hash__(self) -> int:
        # metadata is a dict (unhashable) — convert values for hashing
        def _make_hashable(v):
            if isinstance(v, list):
                return tuple(v)
            return v
        hashable_meta = tuple(sorted(
            (k, _make_hashable(v)) for k, v in self.metadata.items()
        ))
        return hash((
            self.artifact_id, self.run_id, self.kind,
            self.name, self.file_path, self.file_hash,
            self.file_size_bytes, self.parent_artifact_id,
            self.timestamp, hashable_meta,
        ))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExportArtifact:
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


@dataclass(frozen=True)
class DatasetRecipe:
    """Record of a dataset preparation step.

    Tracks what data was used and how it was preprocessed.
    Enriched in V0.2 with anti-recompute logic.
    """

    recipe_id: str
    run_id: str
    name: str  # e.g. "alpaca-cleaned-52k"
    source_paths: tuple[str, ...] = ()
    preprocessing_steps: tuple[str, ...] = ()
    sample_count: int = 0
    hash: str = ""  # hash of the prepared dataset
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetRecipe:
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)
