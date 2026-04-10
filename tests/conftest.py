"""Shared test fixtures for dsm-unsloth.

All fixtures produce immutable, schema-only objects.
No DSM or Unsloth imports required.
"""

from __future__ import annotations

import uuid
import pytest
from datetime import datetime, timezone

from dsm_unsloth.schemas import (
    TrainingRun,
    MetricEvent,
    EvalResult,
    ExportArtifact,
    DatasetRecipe,
    EventType,
    ArtifactKind,
    RunStatus,
    TaskType,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _iso_now() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _uuid() -> str:
    """Return a random UUID4 string."""
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Schema fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_run_id() -> str:
    return "run-001-test-abc123"


@pytest.fixture
def sample_training_run(sample_run_id: str) -> TrainingRun:
    """A typical TrainingRun with all common fields populated."""
    return TrainingRun(
        run_id=sample_run_id,
        model_name="unsloth/llama-3.1-8b",
        task_type=TaskType.SFT.value,
        status=RunStatus.RUNNING.value,
        started_at="2026-04-10T14:00:00+00:00",
        config_hash="sha256:a1b2c3d4",
        dataset_hash="sha256:e5f6a7b8",
        tags=("fast-run", "baseline"),
    )


@pytest.fixture
def sample_completed_run() -> TrainingRun:
    """A completed training run for query tests."""
    return TrainingRun(
        run_id="run-002-completed",
        model_name="unsloth/llama-3.1-8b",
        task_type=TaskType.SFT.value,
        status=RunStatus.COMPLETED.value,
        started_at="2026-04-09T10:00:00+00:00",
        ended_at="2026-04-09T12:30:00+00:00",
        config_hash="sha256:a1b2c3d4",
        dataset_hash="sha256:e5f6a7b8",
        tags=("baseline",),
    )


@pytest.fixture
def sample_metric_event(sample_run_id: str) -> MetricEvent:
    """A typical epoch-end metric event."""
    return MetricEvent(
        event_id="evt-001-epoch3",
        run_id=sample_run_id,
        event_type=EventType.EPOCH_END.value,
        epoch=3,
        step=450,
        metrics={"loss": 0.452, "lr": 2e-5, "grad_norm": 1.23},
        timestamp="2026-04-10T14:15:00+00:00",
    )


@pytest.fixture
def sample_eval_result(sample_run_id: str) -> EvalResult:
    """A typical evaluation result."""
    return EvalResult(
        event_id="eval-001-mmlu",
        run_id=sample_run_id,
        eval_name="eval_mmlu",
        metrics={"accuracy": 0.72, "em": 0.65},
        timestamp="2026-04-10T14:20:00+00:00",
    )


@pytest.fixture
def sample_export_artifact(sample_run_id: str) -> ExportArtifact:
    """A typical LoRA adapter export."""
    return ExportArtifact(
        artifact_id="art-001-lora",
        run_id=sample_run_id,
        kind=ArtifactKind.LORA_ADAPTER.value,
        name="llama-3.1-8b-lora-r16",
        file_path="/models/llama-3.1-8b-lora-r16/adapter_model.safetensors",
        file_hash="sha256:deadbeef1234567890abcdef",
        file_size_bytes=134_217_728,  # 128 MB
        metadata={"r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]},
        timestamp="2026-04-10T14:25:00+00:00",
    )


@pytest.fixture
def sample_dataset_recipe(sample_run_id: str) -> DatasetRecipe:
    """A typical dataset preparation record."""
    return DatasetRecipe(
        recipe_id="ds-001-alpaca",
        run_id=sample_run_id,
        name="alpaca-cleaned-52k",
        source_paths=("/data/alpaca/train.jsonl",),
        preprocessing_steps=("deduplicate", "filter_short", "format_chatml"),
        sample_count=52000,
        hash="sha256:dataset123abc",
        timestamp="2026-04-10T13:50:00+00:00",
    )


@pytest.fixture
def sample_metrics_dict() -> dict[str, float]:
    """A reusable metrics dictionary."""
    return {"loss": 0.452, "lr": 2e-5, "grad_norm": 1.23}
