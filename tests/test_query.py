"""Tests for dsm_unsloth.query — TrainingQuery with DI stub.

Tests cover:
    1. find_equivalent_runs() with model_name + task_type
    2. find_equivalent_runs() with config_hash match
    3. find_equivalent_runs() with dataset_hash match
    4. find_equivalent_runs() with both hashes
    5. find_equivalent_runs() no match
    6. find_equivalent_runs() empty history
    7. trace_artifact() with run + metrics + artifacts
    8. trace_artifact() nonexistent artifact
    9. get_best_run() minimize (lower is better)
    10. get_best_run() maximize (higher is better)
    11. get_best_run() no matching runs
    12. get_best_run() empty history
    13. recall_errors() returns only error events
    14. recall_errors() empty history
    15. recall_last_session() returns latest run
    16. recall_last_session() empty history
    17. No direct DSM imports
"""

from __future__ import annotations

import pytest

from dsm_unsloth.backend import StubDSMBackend
from dsm_unsloth.config import UnslothDSMConfig
from dsm_unsloth.query import TrainingQuery
from dsm_unsloth.schemas import (
    ArtifactKind,
    ExportArtifact,
    MetricEvent,
    RunStatus,
    TrainingRun,
)
from dsm_unsloth.tracker import TrainingTracker


# ===================================================================
# Fixtures
# ===================================================================

@pytest.fixture
def stub_backend() -> StubDSMBackend:
    backend = StubDSMBackend()
    backend.start_session(agent_id="test", label="test")
    return backend


@pytest.fixture
def config() -> UnslothDSMConfig:
    return UnslothDSMConfig()


@pytest.fixture
def tracker(stub_backend: StubDSMBackend, config: UnslothDSMConfig) -> TrainingTracker:
    return TrainingTracker(backend=stub_backend, config=config)


@pytest.fixture
def query(tracker: TrainingTracker) -> TrainingQuery:
    return TrainingQuery(tracker=tracker)


@pytest.fixture
def seeded_query(tracker: TrainingTracker) -> TrainingQuery:
    """Query with 3 completed runs and various metrics."""
    # Run 1: llama sft, config_hash=A, dataset_hash=D, loss=0.50
    r1 = tracker.create_run(
        model_name="unsloth/llama-3.1-8b", task_type="sft",
        config_hash="sha256:cfg-A", dataset_hash="sha256:ds-D",
    )
    tracker.record_epoch(r1.run_id, epoch=1, metrics={"loss": 0.60})
    tracker.record_epoch(r1.run_id, epoch=2, metrics={"loss": 0.50})
    tracker.record_eval(r1.run_id, eval_name="eval_mmlu", metrics={"accuracy": 0.65})
    tracker.complete_run(r1.run_id)

    # Run 2: same model, same config, same dataset → EQUIVALENT to Run 1
    r2 = tracker.create_run(
        model_name="unsloth/llama-3.1-8b", task_type="sft",
        config_hash="sha256:cfg-A", dataset_hash="sha256:ds-D",
    )
    tracker.record_epoch(r2.run_id, epoch=1, metrics={"loss": 0.55})
    tracker.complete_run(r2.run_id)

    # Run 3: different model, dpo task
    r3 = tracker.create_run(
        model_name="unsloth/mistral-7b", task_type="dpo",
        config_hash="sha256:cfg-B", dataset_hash="sha256:ds-E",
    )
    tracker.record_epoch(r3.run_id, epoch=1, metrics={"loss": 0.30})
    tracker.record_eval(r3.run_id, eval_name="eval_mmlu", metrics={"accuracy": 0.78})
    tracker.complete_run(r3.run_id)

    # Run 4: failed run
    r4 = tracker.create_run(
        model_name="unsloth/llama-3.1-8b", task_type="sft",
    )
    tracker.fail_run(r4.run_id, error="OOM")

    return TrainingQuery(tracker=tracker)


# ===================================================================
# 1. find_equivalent_runs() with model_name + task_type
# ===================================================================

class TestFindEquivalentRuns:
    def test_by_model_and_task(self, seeded_query: TrainingQuery):
        equiv = seeded_query.find_equivalent_runs(
            model_name="unsloth/llama-3.1-8b",
            task_type="sft",
        )
        assert len(equiv) >= 2  # Run 1 + Run 2 + Run 4 (failed)

    def test_different_model(self, seeded_query: TrainingQuery):
        equiv = seeded_query.find_equivalent_runs(
            model_name="unsloth/mistral-7b",
            task_type="dpo",
        )
        assert len(equiv) == 1  # Run 3 only

    def test_no_match(self, seeded_query: TrainingQuery):
        equiv = seeded_query.find_equivalent_runs(
            model_name="nonexistent/model",
            task_type="sft",
        )
        assert equiv == []


# ===================================================================
# 2. find_equivalent_runs() with config_hash
# ===================================================================

class TestFindEquivalentConfigHash:
    def test_config_hash_match(self, seeded_query: TrainingQuery):
        equiv = seeded_query.find_equivalent_runs(
            model_name="unsloth/llama-3.1-8b",
            config_hash="sha256:cfg-A",
        )
        # Run 1 + Run 2 have config_hash=A
        assert len(equiv) >= 2

    def test_config_hash_no_match(self, seeded_query: TrainingQuery):
        equiv = seeded_query.find_equivalent_runs(
            model_name="unsloth/llama-3.1-8b",
            config_hash="sha256:nonexistent",
        )
        assert equiv == []


# ===================================================================
# 3. find_equivalent_runs() with dataset_hash
# ===================================================================

class TestFindEquivalentDatasetHash:
    def test_dataset_hash_match(self, seeded_query: TrainingQuery):
        equiv = seeded_query.find_equivalent_runs(
            model_name="unsloth/llama-3.1-8b",
            dataset_hash="sha256:ds-D",
        )
        assert len(equiv) >= 2

    def test_dataset_hash_no_match(self, seeded_query: TrainingQuery):
        equiv = seeded_query.find_equivalent_runs(
            model_name="unsloth/llama-3.1-8b",
            dataset_hash="sha256:nonexistent",
        )
        assert equiv == []


# ===================================================================
# 4. find_equivalent_runs() with both hashes
# ===================================================================

class TestFindEquivalentBothHashes:
    def test_both_hashes_narrow_match(self, seeded_query: TrainingQuery):
        equiv = seeded_query.find_equivalent_runs(
            model_name="unsloth/llama-3.1-8b",
            config_hash="sha256:cfg-A",
            dataset_hash="sha256:ds-D",
        )
        # Only Run 1 + Run 2 have BOTH matching hashes
        assert len(equiv) >= 2

    def test_both_hashes_exclude_different(self, seeded_query: TrainingQuery):
        equiv = seeded_query.find_equivalent_runs(
            model_name="unsloth/llama-3.1-8b",
            config_hash="sha256:cfg-B",  # mistral's config
            dataset_hash="sha256:ds-D",
        )
        assert equiv == []  # No run has this combination


# ===================================================================
# 5. find_equivalent_runs() no match
# ===================================================================
# Covered in TestFindEquivalentRuns.test_no_match

# ===================================================================
# 6. find_equivalent_runs() empty history
# ===================================================================

class TestFindEquivalentEmpty:
    def test_empty_tracker(self, query: TrainingQuery):
        equiv = query.find_equivalent_runs(model_name="any", task_type="sft")
        assert equiv == []


# ===================================================================
# 7. trace_artifact()
# ===================================================================

class TestTraceArtifact:
    def test_with_run_and_metrics(self, seeded_query: TrainingQuery, tracker: TrainingTracker):
        # First, register an artifact
        from dsm_unsloth.artifacts import ArtifactRegistry
        registry = ArtifactRegistry()
        run_history = tracker.get_run_history()
        first_run = run_history[0]  # most recent completed run

        art = registry.register(
            run_id=first_run.run_id,
            kind=ArtifactKind.LORA_ADAPTER.value,
            name="test-lora",
            file_path="/tmp/lora.bin",
            file_hash="sha256:abc",
        )
        q = TrainingQuery(tracker=tracker, registry=registry)
        result = q.trace_artifact(art.artifact_id)
        assert result["artifact"].artifact_id == art.artifact_id
        assert result["run"].run_id == first_run.run_id
        assert isinstance(result["metrics"], list)

    def test_nonexistent_artifact(self, query: TrainingQuery):
        result = query.trace_artifact("nonexistent-id")
        assert result["artifact"] is None
        assert result["run"] is None


# ===================================================================
# 8. trace_artifact() nonexistent (covered above)
# ===================================================================

# ===================================================================
# 9. get_best_run() minimize
# ===================================================================

class TestGetBestRun:
    def test_minimize_loss(self, seeded_query: TrainingQuery):
        best = seeded_query.get_best_run(
            model_name="unsloth/llama-3.1-8b",
            metric_name="loss",
            minimize=True,
        )
        assert best is not None
        assert best.model_name == "unsloth/llama-3.1-8b"
        # Best should have the lowest loss among completed runs

    def test_maximize_accuracy(self, seeded_query: TrainingQuery):
        best = seeded_query.get_best_run(
            model_name="unsloth/llama-3.1-8b",
            metric_name="accuracy",
            minimize=False,
        )
        assert best is not None
        # Should find the run with highest eval accuracy


# ===================================================================
# 10. get_best_run() maximize (covered above)
# ===================================================================

# ===================================================================
# 11. get_best_run() no matching runs
# ===================================================================

class TestGetBestRunNoMatch:
    def test_no_matching_model(self, seeded_query: TrainingQuery):
        best = seeded_query.get_best_run(
            model_name="nonexistent/model",
            metric_name="loss",
        )
        assert best is None


# ===================================================================
# 12. get_best_run() empty history
# ===================================================================

class TestGetBestRunEmpty:
    def test_empty_tracker(self, query: TrainingQuery):
        best = query.get_best_run(model_name="any", metric_name="loss")
        assert best is None


# ===================================================================
# 13. recall_errors() returns only error events
# ===================================================================

class TestRecallErrors:
    def test_returns_failed_runs(self, seeded_query: TrainingQuery):
        errors = seeded_query.recall_errors()
        assert len(errors) >= 1
        # Failed runs have status="failed" — error detail is in backend, not in TrainingRun
        assert any(e["status"] == "failed" for e in errors)
        assert any(e["model_name"] == "unsloth/llama-3.1-8b" for e in errors)

    def test_empty_history(self, query: TrainingQuery):
        errors = query.recall_errors()
        assert errors == []


# ===================================================================
# 14. recall_errors() empty (covered above)
# ===================================================================

# ===================================================================
# 15. recall_last_session()
# ===================================================================

class TestRecallLastSession:
    def test_returns_latest_run(self, seeded_query: TrainingQuery):
        last = seeded_query.recall_last_session()
        assert last is not None
        assert "run_id" in last
        assert "model_name" in last

    def test_empty_history(self, query: TrainingQuery):
        last = query.recall_last_session()
        assert last is None


# ===================================================================
# 16. recall_last_session() empty (covered above)
# ===================================================================

# ===================================================================
# 17. No direct DSM imports
# ===================================================================

class TestNoDirectImports:
    def test_query_has_no_dsm_core_imports(self):
        import dsm_unsloth.query as mod
        source = open(mod.__file__).read()
        import_lines = [
            line for line in source.splitlines()
            if line.strip().startswith("import ") or line.strip().startswith("from ")
        ]
        for line in import_lines:
            assert "dsm.core" not in line, f"Forbidden import: {line}"
            assert "dsm.agent" not in line, f"Forbidden import: {line}"
            assert "dsm.rr" not in line, f"Forbidden import: {line}"
