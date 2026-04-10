"""Tests for dsm_unsloth.tracker — TrainingTracker with DI stub.

Tests cover:
    1. create_run with all fields
    2. record_epoch with metrics
    3. record_eval with metrics
    4. record_export with hash + lineage
    5. complete_run / fail_run
    6. get_active_run / get_run_history
    7. Errors without active session
    8. Multiple runs lifecycle
    9. DSM writes are actually logged
    10. No direct DSM imports in tracker module
"""

from __future__ import annotations

import pytest

from dsm_unsloth.backend import StubDSMBackend
from dsm_unsloth.config import UnslothDSMConfig
from dsm_unsloth.exceptions import TrainingSessionNotFoundError
from dsm_unsloth.schemas import (
    ArtifactKind,
    DatasetRecipe,
    EvalResult,
    ExportArtifact,
    MetricEvent,
    RunStatus,
    TaskType,
    TrainingRun,
)
from dsm_unsloth.tracker import TrainingTracker


# ===================================================================
# Fixtures
# ===================================================================

@pytest.fixture
def stub_backend() -> StubDSMBackend:
    """Fresh stub backend for each test."""
    return StubDSMBackend()


@pytest.fixture
def config() -> UnslothDSMConfig:
    return UnslothDSMConfig()


@pytest.fixture
def tracker(stub_backend: StubDSMBackend, config: UnslothDSMConfig) -> TrainingTracker:
    """Tracker with injected stub backend (session already started)."""
    stub_backend.start_session(
        agent_id=config.dsm_agent_id,
        label=config.dsm_session_label,
    )
    return TrainingTracker(backend=stub_backend, config=config)


# ===================================================================
# 1. create_run
# ===================================================================

class TestCreateRun:
    def test_create_run_returns_training_run(self, tracker: TrainingTracker):
        run = tracker.create_run(
            model_name="unsloth/llama-3.1-8b",
            task_type="sft",
        )
        assert isinstance(run, TrainingRun)
        assert run.model_name == "unsloth/llama-3.1-8b"
        assert run.task_type == "sft"
        assert run.status == RunStatus.RUNNING.value

    def test_create_run_generates_id(self, tracker: TrainingTracker):
        run = tracker.create_run(model_name="m", task_type="sft")
        assert run.run_id  # non-empty
        assert len(run.run_id) > 0

    def test_create_run_with_tags(self, tracker: TrainingTracker):
        run = tracker.create_run(
            model_name="m", task_type="sft",
            tags=("baseline", "fast"),
        )
        assert run.tags == ("baseline", "fast")

    def test_create_run_with_hashes(self, tracker: TrainingTracker):
        run = tracker.create_run(
            model_name="m", task_type="sft",
            config_hash="sha256:abc",
            dataset_hash="sha256:def",
        )
        assert run.config_hash == "sha256:abc"
        assert run.dataset_hash == "sha256:def"

    def test_create_run_sets_started_at(self, tracker: TrainingTracker):
        run = tracker.create_run(model_name="m", task_type="sft")
        assert run.started_at  # non-empty ISO timestamp


# ===================================================================
# 2. record_epoch
# ===================================================================

class TestRecordEpoch:
    def test_record_epoch_returns_metric_event(self, tracker: TrainingTracker):
        run = tracker.create_run(model_name="m", task_type="sft")
        evt = tracker.record_epoch(run.run_id, epoch=3, metrics={"loss": 0.45})
        assert isinstance(evt, MetricEvent)
        assert evt.run_id == run.run_id
        assert evt.epoch == 3
        assert evt.metrics["loss"] == pytest.approx(0.45)
        assert evt.event_type == "epoch_end"

    def test_record_epoch_generates_id(self, tracker: TrainingTracker):
        run = tracker.create_run(model_name="m", task_type="sft")
        evt = tracker.record_epoch(run.run_id, epoch=1, metrics={})
        assert evt.event_id

    def test_record_epoch_unknown_run_raises(self, tracker: TrainingTracker):
        with pytest.raises(TrainingSessionNotFoundError):
            tracker.record_epoch("nonexistent-run", epoch=1, metrics={})


# ===================================================================
# 3. record_eval
# ===================================================================

class TestRecordEval:
    def test_record_eval_returns_eval_result(self, tracker: TrainingTracker):
        run = tracker.create_run(model_name="m", task_type="sft")
        ev = tracker.record_eval(
            run.run_id, eval_name="eval_mmlu",
            metrics={"accuracy": 0.72},
        )
        assert isinstance(ev, EvalResult)
        assert ev.run_id == run.run_id
        assert ev.eval_name == "eval_mmlu"
        assert ev.metrics["accuracy"] == pytest.approx(0.72)

    def test_record_eval_unknown_run_raises(self, tracker: TrainingTracker):
        with pytest.raises(TrainingSessionNotFoundError):
            tracker.record_eval("nonexistent", eval_name="test", metrics={})


# ===================================================================
# 4. record_export
# ===================================================================

class TestRecordExport:
    def test_record_export_returns_artifact(self, tracker: TrainingTracker):
        run = tracker.create_run(model_name="m", task_type="sft")
        art = tracker.record_export(
            run_id=run.run_id,
            kind=ArtifactKind.LORA_ADAPTER.value,
            name="llama-8b-lora",
            file_path="/models/lora/adapter.safetensors",
            file_hash="sha256:abc123",
            file_size_bytes=128_000_000,
        )
        assert isinstance(art, ExportArtifact)
        assert art.run_id == run.run_id
        assert art.kind == "lora_adapter"
        assert art.file_hash == "sha256:abc123"

    def test_record_export_with_parent_lineage(self, tracker: TrainingTracker):
        run = tracker.create_run(model_name="m", task_type="sft")
        parent = tracker.record_export(
            run_id=run.run_id, kind="model_weights",
            name="base", file_path="/base.bin", file_hash="sha256:aaa",
        )
        child = tracker.record_export(
            run_id=run.run_id, kind="lora_adapter",
            name="finetuned", file_path="/ft.bin", file_hash="sha256:bbb",
            parent_artifact_id=parent.artifact_id,
        )
        assert child.parent_artifact_id == parent.artifact_id


# ===================================================================
# 5. complete_run / fail_run
# ===================================================================

class TestCompleteFailRun:
    def test_complete_run_changes_status(self, tracker: TrainingTracker):
        run = tracker.create_run(model_name="m", task_type="sft")
        completed = tracker.complete_run(run.run_id, status="completed")
        assert completed.status == "completed"
        assert completed.ended_at  # non-empty

    def test_fail_run_changes_status(self, tracker: TrainingTracker):
        run = tracker.create_run(model_name="m", task_type="sft")
        failed = tracker.fail_run(run.run_id, error="OOM")
        assert failed.status == "failed"
        assert failed.ended_at

    def test_complete_unknown_run_raises(self, tracker: TrainingTracker):
        with pytest.raises(TrainingSessionNotFoundError):
            tracker.complete_run("nonexistent")

    def test_fail_unknown_run_raises(self, tracker: TrainingTracker):
        with pytest.raises(TrainingSessionNotFoundError):
            tracker.fail_run("nonexistent", error="test")


# ===================================================================
# 6. get_active_run / get_run_history
# ===================================================================

class TestRunHistory:
    def test_get_active_run_returns_current(self, tracker: TrainingTracker):
        run = tracker.create_run(model_name="m", task_type="sft")
        active = tracker.get_active_run()
        assert active is not None
        assert active.run_id == run.run_id

    def test_get_active_run_none_when_no_run(self, tracker: TrainingTracker):
        assert tracker.get_active_run() is None

    def test_get_active_run_none_after_complete(self, tracker: TrainingTracker):
        run = tracker.create_run(model_name="m", task_type="sft")
        tracker.complete_run(run.run_id)
        assert tracker.get_active_run() is None

    def test_get_run_history_multiple(self, tracker: TrainingTracker):
        tracker.create_run(model_name="m1", task_type="sft")
        tracker.complete_run(tracker.get_active_run().run_id)
        tracker.create_run(model_name="m2", task_type="dpo")
        history = tracker.get_run_history()
        assert len(history) == 2

    def test_get_run_history_limit(self, tracker: TrainingTracker):
        for i in range(5):
            tracker.create_run(model_name=f"m{i}", task_type="sft")
            tracker.complete_run(tracker.get_active_run().run_id)
        history = tracker.get_run_history(limit=3)
        assert len(history) == 3


# ===================================================================
# 7. Errors without active session
# ===================================================================

class TestSessionErrors:
    def test_record_epoch_without_run_raises(self, tracker: TrainingTracker):
        with pytest.raises(TrainingSessionNotFoundError):
            tracker.record_epoch("no-such-run", epoch=1, metrics={})

    def test_record_eval_without_run_raises(self, tracker: TrainingTracker):
        with pytest.raises(TrainingSessionNotFoundError):
            tracker.record_eval("no-such-run", eval_name="test", metrics={})

    def test_record_export_without_run_raises(self, tracker: TrainingTracker):
        with pytest.raises(TrainingSessionNotFoundError):
            tracker.record_export(
                run_id="no-such-run", kind="lora_adapter",
                name="x", file_path="/x", file_hash="sha256:x",
            )


# ===================================================================
# 8. Multiple runs lifecycle
# ===================================================================

class TestMultipleRuns:
    def test_sequential_runs(self, tracker: TrainingTracker):
        r1 = tracker.create_run(model_name="m1", task_type="sft")
        tracker.record_epoch(r1.run_id, epoch=1, metrics={"loss": 0.5})
        tracker.complete_run(r1.run_id)

        r2 = tracker.create_run(model_name="m2", task_type="dpo")
        tracker.record_epoch(r2.run_id, epoch=1, metrics={"loss": 0.3})
        tracker.complete_run(r2.run_id)

        history = tracker.get_run_history()
        assert len(history) == 2
        # get_run_history returns most recent first
        assert history[0].model_name == "m2"
        assert history[1].model_name == "m1"


# ===================================================================
# 9. DSM writes are logged
# ===================================================================

class TestDSMWrites:
    def test_create_run_logs_to_backend(self, tracker: TrainingTracker, stub_backend: StubDSMBackend):
        tracker.create_run(model_name="m", task_type="sft")
        entries = stub_backend.entries
        assert len(entries) >= 1
        assert any(e.action_name == "create_run" for e in entries)

    def test_record_epoch_logs_to_backend(self, tracker: TrainingTracker, stub_backend: StubDSMBackend):
        run = tracker.create_run(model_name="m", task_type="sft")
        tracker.record_epoch(run.run_id, epoch=1, metrics={"loss": 0.5})
        entries = stub_backend.entries
        assert any(e.action_name == "record_epoch" for e in entries)

    def test_complete_run_logs_to_backend(self, tracker: TrainingTracker, stub_backend: StubDSMBackend):
        run = tracker.create_run(model_name="m", task_type="sft")
        tracker.complete_run(run.run_id)
        entries = stub_backend.entries
        assert any(e.action_name == "complete_run" for e in entries)


# ===================================================================
# 10. No direct DSM imports
# ===================================================================

class TestNoDirectImports:
    def test_tracker_has_no_dsm_core_imports(self):
        import dsm_unsloth.tracker as mod
        source = open(mod.__file__).read()
        import_lines = [
            line for line in source.splitlines()
            if line.strip().startswith("import ") or line.strip().startswith("from ")
        ]
        for line in import_lines:
            assert "dsm.core" not in line, f"Forbidden import: {line}"
            assert "dsm.agent" not in line, f"Forbidden import: {line}"
            assert "dsm.rr" not in line, f"Forbidden import: {line}"
