"""Tests for dsm_unsloth.bridge — UnslothDSMBridge with DI stub.

Tests cover:
    1. start() creates DSM session + returns session_id
    2. stop() ends session + returns summary
    3. is_running() state tracking
    4. register_training_run() logs to DSM
    5. log_metric() logs MetricEvent to DSM
    6. log_eval() logs EvalResult to DSM
    7. register_export() logs ExportArtifact to DSM
    8. log_error() logs error event to DSM
    9. verify_chain() returns integrity result
    10. Error if bridge not started
    11. Double start is idempotent
    12. Operations after stop raise
    13. No direct DSM imports
"""

from __future__ import annotations

import pytest

from dsm_unsloth.backend import StubDSMBackend
from dsm_unsloth.bridge import UnslothDSMBridge
from dsm_unsloth.config import UnslothDSMConfig
from dsm_unsloth.exceptions import BridgeNotStartedError
from dsm_unsloth.schemas import (
    ArtifactKind,
    EvalResult,
    ExportArtifact,
    MetricEvent,
    TrainingRun,
)


# ===================================================================
# Fixtures
# ===================================================================

@pytest.fixture
def stub_backend() -> StubDSMBackend:
    return StubDSMBackend()


@pytest.fixture
def config() -> UnslothDSMConfig:
    return UnslothDSMConfig()


@pytest.fixture
def bridge(stub_backend: StubDSMBackend, config: UnslothDSMConfig) -> UnslothDSMBridge:
    """Bridge with injected stub — NOT started."""
    return UnslothDSMBridge(backend=stub_backend, config=config)


@pytest.fixture
def started_bridge(bridge: UnslothDSMBridge) -> UnslothDSMBridge:
    """Bridge that is already started."""
    bridge.start()
    return bridge


# ===================================================================
# 1. start()
# ===================================================================

class TestStart:
    def test_start_returns_session_id(self, bridge: UnslothDSMBridge):
        session_id = bridge.start()
        assert session_id  # non-empty string
        assert isinstance(session_id, str)

    def test_start_activates_is_running(self, bridge: UnslothDSMBridge):
        assert not bridge.is_running()
        bridge.start()
        assert bridge.is_running()

    def test_start_verifies_chain_if_configured(self, config: UnslothDSMConfig, stub_backend: StubDSMBackend):
        config_with_verify = UnslothDSMConfig(verify_on_start=True)
        b = UnslothDSMBridge(backend=stub_backend, config=config_with_verify)
        b.start()
        # Should have called verify on the backend
        verify_entries = [e for e in stub_backend.entries if e.action_name == "verify_chain"]
        assert len(verify_entries) >= 1


# ===================================================================
# 2. stop()
# ===================================================================

class TestStop:
    def test_stop_returns_summary(self, started_bridge: UnslothDSMBridge):
        result = started_bridge.stop()
        assert isinstance(result, dict)
        assert "session_id" in result
        assert "entries_count" in result
        assert "integrity" in result

    def test_stop_deactivates_is_running(self, started_bridge: UnslothDSMBridge):
        started_bridge.stop()
        assert not started_bridge.is_running()

    def test_stop_without_start_raises(self, bridge: UnslothDSMBridge):
        with pytest.raises(BridgeNotStartedError):
            bridge.stop()


# ===================================================================
# 3. is_running()
# ===================================================================

class TestIsRunning:
    def test_initial_state_not_running(self, bridge: UnslothDSMBridge):
        assert not bridge.is_running()

    def test_after_start(self, bridge: UnslothDSMBridge):
        bridge.start()
        assert bridge.is_running()

    def test_after_stop(self, bridge: UnslothDSMBridge):
        bridge.start()
        bridge.stop()
        assert not bridge.is_running()


# ===================================================================
# 4. register_training_run()
# ===================================================================

class TestRegisterTrainingRun:
    def test_returns_intent_id(self, started_bridge: UnslothDSMBridge):
        run = TrainingRun(
            run_id="r1", model_name="m", task_type="sft",
            status="running", started_at="2026-04-10T14:00:00Z",
        )
        intent_id = started_bridge.register_training_run(run)
        assert intent_id  # non-empty

    def test_logs_to_backend(self, started_bridge: UnslothDSMBridge, stub_backend: StubDSMBackend):
        run = TrainingRun(
            run_id="r1", model_name="m", task_type="sft",
        )
        started_bridge.register_training_run(run)
        entries = stub_backend.entries
        assert any("training_run" in str(e.content) for e in entries)

    def test_without_start_raises(self, bridge: UnslothDSMBridge):
        run = TrainingRun(run_id="r1", model_name="m", task_type="sft")
        with pytest.raises(BridgeNotStartedError):
            bridge.register_training_run(run)


# ===================================================================
# 5. log_metric()
# ===================================================================

class TestLogMetric:
    def test_returns_intent_id(self, started_bridge: UnslothDSMBridge):
        evt = MetricEvent(
            event_id="e1", run_id="r1", event_type="epoch_end",
            epoch=1, metrics={"loss": 0.5},
        )
        intent_id = started_bridge.log_metric(evt)
        assert intent_id

    def test_logs_to_backend(self, started_bridge: UnslothDSMBridge, stub_backend: StubDSMBackend):
        evt = MetricEvent(
            event_id="e1", run_id="r1", event_type="epoch_end",
            epoch=1, metrics={"loss": 0.5},
        )
        started_bridge.log_metric(evt)
        entries = stub_backend.entries
        assert any(e.action_name == "log_metric" for e in entries)

    def test_without_start_raises(self, bridge: UnslothDSMBridge):
        evt = MetricEvent(event_id="e1", run_id="r1", event_type="epoch_end")
        with pytest.raises(BridgeNotStartedError):
            bridge.log_metric(evt)


# ===================================================================
# 6. log_eval()
# ===================================================================

class TestLogEval:
    def test_returns_intent_id(self, started_bridge: UnslothDSMBridge):
        ev = EvalResult(
            event_id="e1", run_id="r1", eval_name="eval_mmlu",
            metrics={"accuracy": 0.72},
        )
        intent_id = started_bridge.log_eval(ev)
        assert intent_id

    def test_without_start_raises(self, bridge: UnslothDSMBridge):
        ev = EvalResult(event_id="e1", run_id="r1", eval_name="test")
        with pytest.raises(BridgeNotStartedError):
            bridge.log_eval(ev)


# ===================================================================
# 7. register_export()
# ===================================================================

class TestRegisterExport:
    def test_returns_intent_id(self, started_bridge: UnslothDSMBridge):
        art = ExportArtifact(
            artifact_id="a1", run_id="r1", kind="lora_adapter",
            name="test-lora", file_path="/tmp/lora.bin", file_hash="sha256:abc",
        )
        intent_id = started_bridge.register_export(art)
        assert intent_id

    def test_logs_to_backend(self, started_bridge: UnslothDSMBridge, stub_backend: StubDSMBackend):
        art = ExportArtifact(
            artifact_id="a1", run_id="r1", kind="lora_adapter",
            name="test-lora", file_path="/tmp/lora.bin", file_hash="sha256:abc",
        )
        started_bridge.register_export(art)
        entries = stub_backend.entries
        assert any(e.action_name == "register_export" for e in entries)

    def test_without_start_raises(self, bridge: UnslothDSMBridge):
        art = ExportArtifact(
            artifact_id="a1", run_id="r1", kind="model_weights",
            name="m", file_path="/p", file_hash="sha256:x",
        )
        with pytest.raises(BridgeNotStartedError):
            bridge.register_export(art)


# ===================================================================
# 8. log_error()
# ===================================================================

class TestLogError:
    def test_returns_intent_id(self, started_bridge: UnslothDSMBridge):
        intent_id = started_bridge.log_error(
            run_id="r1",
            error=RuntimeError("OOM"),
            context={"epoch": 5, "gpu": "A100"},
        )
        assert intent_id

    def test_logs_error_details(self, started_bridge: UnslothDSMBridge, stub_backend: StubDSMBackend):
        started_bridge.log_error(
            run_id="r1",
            error=ValueError("bad data"),
            context={"step": 100},
        )
        entries = stub_backend.entries
        assert any(e.action_name == "log_error" for e in entries)

    def test_without_start_raises(self, bridge: UnslothDSMBridge):
        with pytest.raises(BridgeNotStartedError):
            bridge.log_error("r1", RuntimeError("test"), {})


# ===================================================================
# 9. verify_chain()
# ===================================================================

class TestVerifyChain:
    def test_returns_integrity_result(self, started_bridge: UnslothDSMBridge):
        result = started_bridge.verify_chain()
        assert isinstance(result, dict)
        assert "integrity" in result
        assert result["integrity"] is True  # Stub always returns True

    def test_without_start_raises(self, bridge: UnslothDSMBridge):
        with pytest.raises(BridgeNotStartedError):
            bridge.verify_chain()


# ===================================================================
# 10. Error if bridge not started
# ===================================================================

class TestNotStartedGuard:
    """All write operations should raise BridgeNotStartedError before start()."""

    def test_register_training_run(self, bridge: UnslothDSMBridge):
        with pytest.raises(BridgeNotStartedError):
            bridge.register_training_run(
                TrainingRun(run_id="r1", model_name="m", task_type="sft")
            )

    def test_log_metric(self, bridge: UnslothDSMBridge):
        with pytest.raises(BridgeNotStartedError):
            bridge.log_metric(
                MetricEvent(event_id="e1", run_id="r1", event_type="epoch_end")
            )

    def test_log_eval(self, bridge: UnslothDSMBridge):
        with pytest.raises(BridgeNotStartedError):
            bridge.log_eval(
                EvalResult(event_id="e1", run_id="r1", eval_name="test")
            )

    def test_register_export(self, bridge: UnslothDSMBridge):
        with pytest.raises(BridgeNotStartedError):
            bridge.register_export(
                ExportArtifact(
                    artifact_id="a1", run_id="r1", kind="model_weights",
                    name="m", file_path="/p", file_hash="sha256:x",
                )
            )

    def test_log_error(self, bridge: UnslothDSMBridge):
        with pytest.raises(BridgeNotStartedError):
            bridge.log_error("r1", RuntimeError("test"), {})


# ===================================================================
# 11. Double start
# ===================================================================

class TestDoubleStart:
    def test_double_start_is_idempotent(self, bridge: UnslothDSMBridge):
        id1 = bridge.start()
        id2 = bridge.start()
        assert bridge.is_running()
        # Second start must return the same session ID (idempotent)
        assert id1 == id2


# ===================================================================
# 12. Operations after stop
# ===================================================================

class TestAfterStop:
    def test_register_after_stop_raises(self, bridge: UnslothDSMBridge):
        bridge.start()
        bridge.stop()
        with pytest.raises(BridgeNotStartedError):
            bridge.register_training_run(
                TrainingRun(run_id="r1", model_name="m", task_type="sft")
            )

    def test_log_metric_after_stop_raises(self, bridge: UnslothDSMBridge):
        bridge.start()
        bridge.stop()
        with pytest.raises(BridgeNotStartedError):
            bridge.log_metric(
                MetricEvent(event_id="e1", run_id="r1", event_type="epoch_end")
            )


# ===================================================================
# 13. No direct DSM imports
# ===================================================================

class TestNoDirectImports:
    def test_bridge_has_no_dsm_core_imports(self):
        import dsm_unsloth.bridge as mod
        source = open(mod.__file__).read()
        import_lines = [
            line for line in source.splitlines()
            if line.strip().startswith("import ") or line.strip().startswith("from ")
        ]
        for line in import_lines:
            assert "dsm.core" not in line, f"Forbidden import: {line}"
            assert "dsm.agent" not in line, f"Forbidden import: {line}"
            assert "dsm.rr" not in line, f"Forbidden import: {line}"

    def test_bridge_contains_hypothesis_note(self):
        """Bridge must contain the 'hypothèse à vérifier' design note."""
        import dsm_unsloth.bridge as mod
        source = open(mod.__file__).read().lower()
        assert "hypothesis" in source or "hypothèse" in source, \
            "bridge.py must document that integration strategy is hypothesis-driven"
