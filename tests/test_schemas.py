"""Tests for dsm_unsloth.schemas — ML domain data contracts.

Tests cover:
    1. Immutability (frozen dataclasses cannot be mutated)
    2. Construction with all fields
    3. Construction with defaults
    4. Round-trip serialization (to_dict / from_dict)
    5. from_dict filters unknown keys
    6. Enum values are correct
    7. Hashability (frozen dataclasses are hashable)
    8. Edge cases (empty strings, None fields, empty collections)
"""

from __future__ import annotations

import copy
import dataclasses

import pytest

from dsm_unsloth.schemas import (
    ArtifactKind,
    DatasetRecipe,
    EvalResult,
    EventType,
    ExportArtifact,
    MetricEvent,
    RunStatus,
    TaskType,
    TrainingRun,
)


# ===================================================================
# 1. Enums
# ===================================================================

class TestEventType:
    def test_values_match_blueprint(self):
        expected = {
            "training_start", "training_end", "epoch_end",
            "eval_complete", "artifact_exported", "dataset_prepared", "error",
        }
        actual = {e.value for e in EventType}
        assert actual == expected

    def test_is_string_enum(self):
        assert EventType.TRAINING_START == "training_start"
        assert isinstance(EventType.TRAINING_START.value, str)


class TestArtifactKind:
    def test_values_match_blueprint(self):
        expected = {
            "model_weights", "lora_adapter", "tokenizer",
            "export_gguf", "export_sharded", "dataset", "config",
        }
        actual = {e.value for e in ArtifactKind}
        assert actual == expected


class TestRunStatus:
    def test_values_match_blueprint(self):
        expected = {"pending", "running", "completed", "failed", "cancelled"}
        actual = {e.value for e in RunStatus}
        assert actual == expected


class TestTaskType:
    def test_values_match_blueprint(self):
        expected = {"sft", "dpo", "ppo", "grpo", "kto", "continued_pretraining"}
        actual = {e.value for e in TaskType}
        assert actual == expected


# ===================================================================
# 2. TrainingRun
# ===================================================================

class TestTrainingRun:
    def test_construction_with_all_fields(self, sample_training_run):
        run = sample_training_run
        assert run.run_id == "run-001-test-abc123"
        assert run.model_name == "unsloth/llama-3.1-8b"
        assert run.task_type == "sft"
        assert run.status == "running"
        assert run.config_hash == "sha256:a1b2c3d4"
        assert run.dataset_hash == "sha256:e5f6a7b8"
        assert run.tags == ("fast-run", "baseline")

    def test_defaults_are_sensible(self):
        run = TrainingRun(run_id="r1", model_name="m1", task_type="sft")
        assert run.status == "pending"
        assert run.started_at == ""
        assert run.ended_at is None
        assert run.parent_run_id is None
        assert run.config_hash is None
        assert run.dataset_hash is None
        assert run.tags == ()

    def test_frozen_immutable(self, sample_training_run):
        with pytest.raises(dataclasses.FrozenInstanceError):
            sample_training_run.status = "completed"  # type: ignore[misc]

    def test_hashable(self, sample_training_run):
        h = hash(sample_training_run)
        assert isinstance(h, int)

    def test_equality(self):
        r1 = TrainingRun(run_id="r1", model_name="m", task_type="sft")
        r2 = TrainingRun(run_id="r1", model_name="m", task_type="sft")
        assert r1 == r2

    def test_inequality(self):
        r1 = TrainingRun(run_id="r1", model_name="m", task_type="sft")
        r2 = TrainingRun(run_id="r2", model_name="m", task_type="sft")
        assert r1 != r2

    def test_to_dict(self, sample_training_run):
        d = sample_training_run.to_dict()
        assert isinstance(d, dict)
        assert d["run_id"] == "run-001-test-abc123"
        assert d["model_name"] == "unsloth/llama-3.1-8b"
        assert d["tags"] == ("fast-run", "baseline")

    def test_from_dict_round_trip(self, sample_training_run):
        d = sample_training_run.to_dict()
        restored = TrainingRun.from_dict(d)
        assert restored == sample_training_run

    def test_from_dict_filters_unknown_keys(self):
        data = {
            "run_id": "r1",
            "model_name": "m",
            "task_type": "sft",
            "unknown_field": "should_be_ignored",
            "another_unknown": 42,
        }
        run = TrainingRun.from_dict(data)
        assert run.run_id == "r1"
        assert not hasattr(run, "unknown_field")

    def test_completed_run(self, sample_completed_run):
        assert sample_completed_run.status == "completed"
        assert sample_completed_run.ended_at is not None


# ===================================================================
# 3. MetricEvent
# ===================================================================

class TestMetricEvent:
    def test_construction(self, sample_metric_event):
        evt = sample_metric_event
        assert evt.event_id == "evt-001-epoch3"
        assert evt.run_id == "run-001-test-abc123"
        assert evt.event_type == "epoch_end"
        assert evt.epoch == 3
        assert evt.step == 450
        assert evt.metrics["loss"] == pytest.approx(0.452)
        assert evt.metrics["lr"] == pytest.approx(2e-5)

    def test_defaults(self):
        evt = MetricEvent(event_id="e1", run_id="r1", event_type="epoch_end")
        assert evt.metrics == {}
        assert evt.epoch is None
        assert evt.step is None
        assert evt.timestamp == ""

    def test_frozen(self, sample_metric_event):
        with pytest.raises(dataclasses.FrozenInstanceError):
            sample_metric_event.epoch = 99  # type: ignore[misc]

    def test_hashable(self, sample_metric_event):
        assert isinstance(hash(sample_metric_event), int)

    def test_round_trip(self, sample_metric_event):
        restored = MetricEvent.from_dict(sample_metric_event.to_dict())
        assert restored == sample_metric_event

    def test_from_dict_filters_unknown(self):
        data = {"event_id": "e1", "run_id": "r1", "event_type": "error", "bogus": True}
        evt = MetricEvent.from_dict(data)
        assert evt.event_id == "e1"
        assert not hasattr(evt, "bogus")


# ===================================================================
# 4. EvalResult
# ===================================================================

class TestEvalResult:
    def test_construction(self, sample_eval_result):
        ev = sample_eval_result
        assert ev.event_id == "eval-001-mmlu"
        assert ev.run_id == "run-001-test-abc123"
        assert ev.eval_name == "eval_mmlu"
        assert ev.metrics["accuracy"] == pytest.approx(0.72)

    def test_defaults(self):
        ev = EvalResult(event_id="e1", run_id="r1", eval_name="test")
        assert ev.metrics == {}
        assert ev.timestamp == ""

    def test_frozen(self, sample_eval_result):
        with pytest.raises(dataclasses.FrozenInstanceError):
            sample_eval_result.eval_name = "changed"  # type: ignore[misc]

    def test_round_trip(self, sample_eval_result):
        restored = EvalResult.from_dict(sample_eval_result.to_dict())
        assert restored == sample_eval_result


# ===================================================================
# 5. ExportArtifact
# ===================================================================

class TestExportArtifact:
    def test_construction(self, sample_export_artifact):
        art = sample_export_artifact
        assert art.artifact_id == "art-001-lora"
        assert art.kind == "lora_adapter"
        assert art.name == "llama-3.1-8b-lora-r16"
        assert art.file_hash == "sha256:deadbeef1234567890abcdef"
        assert art.file_size_bytes == 134_217_728
        assert art.metadata["r"] == 16

    def test_defaults(self):
        art = ExportArtifact(
            artifact_id="a1", run_id="r1", kind="model_weights",
            name="m1", file_path="/tmp/model.bin", file_hash="sha256:abc",
        )
        assert art.file_size_bytes == 0
        assert art.parent_artifact_id is None
        assert art.metadata == {}
        assert art.timestamp == ""

    def test_frozen(self, sample_export_artifact):
        with pytest.raises(dataclasses.FrozenInstanceError):
            sample_export_artifact.kind = "gguf"  # type: ignore[misc]

    def test_hashable(self, sample_export_artifact):
        assert isinstance(hash(sample_export_artifact), int)

    def test_round_trip(self, sample_export_artifact):
        restored = ExportArtifact.from_dict(sample_export_artifact.to_dict())
        assert restored == sample_export_artifact

    def test_lineage_field(self):
        parent = ExportArtifact(
            artifact_id="a1", run_id="r1", kind="model_weights",
            name="base", file_path="/base.bin", file_hash="sha256:aaa",
        )
        child = ExportArtifact(
            artifact_id="a2", run_id="r1", kind="lora_adapter",
            name="finetuned", file_path="/ft.bin", file_hash="sha256:bbb",
            parent_artifact_id="a1",
        )
        assert child.parent_artifact_id == "a1"


# ===================================================================
# 6. DatasetRecipe
# ===================================================================

class TestDatasetRecipe:
    def test_construction(self, sample_dataset_recipe):
        ds = sample_dataset_recipe
        assert ds.recipe_id == "ds-001-alpaca"
        assert ds.name == "alpaca-cleaned-52k"
        assert ds.source_paths == ("/data/alpaca/train.jsonl",)
        assert ds.preprocessing_steps == ("deduplicate", "filter_short", "format_chatml")
        assert ds.sample_count == 52000

    def test_defaults(self):
        ds = DatasetRecipe(recipe_id="d1", run_id="r1", name="test")
        assert ds.source_paths == ()
        assert ds.preprocessing_steps == ()
        assert ds.sample_count == 0
        assert ds.hash == ""

    def test_frozen(self, sample_dataset_recipe):
        with pytest.raises(dataclasses.FrozenInstanceError):
            sample_dataset_recipe.name = "changed"  # type: ignore[misc]

    def test_round_trip(self, sample_dataset_recipe):
        restored = DatasetRecipe.from_dict(sample_dataset_recipe.to_dict())
        assert restored == sample_dataset_recipe


# ===================================================================
# 7. Cross-schema tests
# ===================================================================

class TestCrossSchema:
    def test_all_schemas_are_frozen(self):
        """Every schema dataclass must be frozen."""
        for cls in [TrainingRun, MetricEvent, EvalResult, ExportArtifact, DatasetRecipe]:
            # dataclasses.is_dataclass returns True, fields() gives the descriptor
            # For frozen check: attempt mutation should raise
            import dataclasses as dc
            assert dc.is_dataclass(cls)
            # frozen is stored in __dataclass_params__
            params = getattr(cls, "__dataclass_params__", None)
            assert params is not None and params.frozen, f"{cls.__name__} is not frozen"

    def test_all_schemas_have_to_dict(self):
        """Every schema must have to_dict()."""
        for cls in [TrainingRun, MetricEvent, EvalResult, ExportArtifact, DatasetRecipe]:
            assert hasattr(cls, "to_dict"), f"{cls.__name__} missing to_dict()"

    def test_all_schemas_have_from_dict(self):
        """Every schema must have from_dict()."""
        for cls in [TrainingRun, MetricEvent, EvalResult, ExportArtifact, DatasetRecipe]:
            assert hasattr(cls, "from_dict"), f"{cls.__name__} missing from_dict()"

    def test_all_schemas_are_hashable(self):
        """Every schema instance must be hashable (for use in sets/dicts)."""
        instances = [
            TrainingRun(run_id="r1", model_name="m", task_type="sft"),
            MetricEvent(event_id="e1", run_id="r1", event_type="epoch_end"),
            EvalResult(event_id="e1", run_id="r1", eval_name="test"),
            ExportArtifact(
                artifact_id="a1", run_id="r1", kind="model_weights",
                name="m", file_path="/p", file_hash="sha256:abc",
            ),
            DatasetRecipe(recipe_id="d1", run_id="r1", name="d"),
        ]
        for inst in instances:
            assert isinstance(hash(inst), int), f"{type(inst).__name__} is not hashable"

    def test_all_schemas_use_string_enums(self):
        """Enums stored as str values, not Enum objects."""
        run = TrainingRun(run_id="r1", model_name="m", task_type="sft")
        assert isinstance(run.task_type, str)
        assert isinstance(run.status, str)

        evt = MetricEvent(event_id="e1", run_id="r1", event_type="epoch_end")
        assert isinstance(evt.event_type, str)

        art = ExportArtifact(
            artifact_id="a1", run_id="r1", kind="model_weights",
            name="m", file_path="/p", file_hash="sha256:abc",
        )
        assert isinstance(art.kind, str)

    def test_all_schemas_zero_external_deps(self):
        """Verify no DSM or Unsloth imports in schemas module."""
        import dsm_unsloth.schemas as mod
        source = open(mod.__file__).read()
        # Check only import lines, not docstrings/comments
        import_lines = [
            line for line in source.splitlines()
            if line.strip().startswith("import ") or line.strip().startswith("from ")
        ]
        for line in import_lines:
            assert "dsm.core" not in line, f"Forbidden import: {line}"
            assert "daryl" not in line, f"Forbidden import: {line}"
            # "unsloth" in imports means actual library dependency
            assert "unsloth" not in line, f"Forbidden import: {line}"
