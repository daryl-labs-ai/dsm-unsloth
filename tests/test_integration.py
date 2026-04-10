"""Integration tests — DSMCallback → Bridge → Tracker → Adapter.

Tests the complete flow from HF trainer events through to DSM backend.
Uses FakeDarylAgent + DarylAgentAdapter (no real DSM, no real Unsloth).

This is the proof that V0.2 components work together as a system:
    Trainer events → DSMCallback → TrainingTracker → UnslothDSMBridge → DarylAgentAdapter → FakeDarylAgent
"""

from __future__ import annotations

import pytest

from dsm_unsloth.adapter import DarylAgentAdapter
from dsm_unsloth.backend import StubDSMBackend
from dsm_unsloth.bridge import UnslothDSMBridge
from dsm_unsloth.config import UnslothDSMConfig
from dsm_unsloth.integrations.dsm_callback import DSMCallback
from dsm_unsloth.tracker import TrainingTracker


# ---------------------------------------------------------------------------
# Minimal HF mocks
# ---------------------------------------------------------------------------

class DummyArgs:
    output_dir = "/tmp/integration-test"


class DummyState:
    def __init__(self, epoch=0.0, global_step=0):
        self.epoch = epoch
        self.global_step = global_step
        self.log_history = []


class DummyControl:
    should_training_stop = False


# ---------------------------------------------------------------------------
# FakeDarylAgent (minimal, matches adapter contract)
# ---------------------------------------------------------------------------

class _TinyFakeAgent:
    """Minimal fake matching DarylAgent public API shape."""

    def __init__(self):
        self._started = False
        self._entries: list[dict] = []
        self._intents: dict[str, dict] = {}
        self._counter = 0

    def start(self):
        self._started = True
        return {"session_id": "int-session-001"}

    def end(self, sync=True):
        self._started = False
        return {"session_id": "int-session-001", "entries_count": len(self._entries)}

    def intend(self, action_name, params=None):
        if not self._started:
            return None
        self._counter += 1
        intent_id = f"int-{self._counter:04d}"
        self._intents[intent_id] = {"action_name": action_name, "params": params or {}}
        self._entries.append({"intent_id": intent_id, "action_name": action_name, "params": params or {}})
        return intent_id

    def confirm(self, intent_id, result=None, success=True, raw_input=None):
        if intent_id not in self._intents:
            return None
        self._intents[intent_id]["confirmed"] = True
        return {"intent_id": intent_id, "success": success}

    def verify(self, shard_id=None):
        if shard_id:
            return {"shard_id": shard_id, "total_entries": 5, "verified": 5, "tampered": 0, "chain_breaks": 0, "status": "OK"}
        return [{"shard_id": "shard-001", "total_entries": 5, "verified": 5, "tampered": 0, "chain_breaks": 0, "status": "OK"}]

    def query_actions(self, action_name="", hours_back=168.0, limit=50):
        if action_name:
            return [e for e in self._entries if e.get("action_name") == action_name][-limit:]
        return self._entries[-limit:]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def full_stack():
    """Wire up the complete stack: FakeAgent → Adapter → Bridge + Tracker → Callback.

    Returns (agent, adapter, bridge, tracker, callback).
    """
    agent = _TinyFakeAgent()
    adapter = DarylAgentAdapter(agent=agent, agent_id="int-test", session_label="integration")
    config = UnslothDSMConfig(verify_on_start=False, verify_on_stop=False)
    bridge = UnslothDSMBridge(backend=adapter, config=config)
    tracker = TrainingTracker(backend=adapter, config=config)
    callback = DSMCallback(bridge=bridge, tracker=tracker, config=config, model_name="integration-test-model")

    yield agent, adapter, bridge, tracker, callback


def _run_full_lifecycle(callback):
    """Simulate a complete HF trainer lifecycle through the callback."""
    args = DummyArgs()
    state = DummyState()
    control = DummyControl()

    # 1. Training begins
    callback.on_train_begin(args=args, state=state, control=control)

    # 2. Log metrics at epoch 0
    state.epoch = 0.0
    state.global_step = 50
    callback.on_log(args=args, state=state, control=control, logs={"loss": 0.82, "learning_rate": 2e-5})

    # 3. Log metrics at epoch 1
    state.epoch = 1.0
    state.global_step = 150
    callback.on_log(args=args, state=state, control=control, logs={"loss": 0.54, "learning_rate": 2e-5})

    # 4. Evaluation at epoch 2
    state.epoch = 2.0
    callback.on_evaluate(args=args, state=state, control=control, metrics={"eval_loss": 0.38, "eval_accuracy": 0.81})

    # 5. Checkpoint save
    callback.on_save(args=args, state=state, control=control)

    # 6. Training ends
    state.epoch = 3.0
    callback.on_train_end(args=args, state=state, control=control)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestFullLifecycleIntegration:
    """A complete training cycle flows correctly through the entire stack."""

    def test_run_is_created_and_completed(self, full_stack):
        """Run starts as running, ends as completed."""
        _, _, _, tracker, callback = full_stack

        _run_full_lifecycle(callback)

        history = tracker.get_run_history()
        assert len(history) == 1
        assert history[0].status == "completed"
        assert history[0].model_name == "integration-test-model"
        assert history[0].ended_at != ""

    def test_dsm_session_lifecycle(self, full_stack):
        """Adapter session is opened on begin, closed on end."""
        _, adapter, _, _, callback = full_stack

        _run_full_lifecycle(callback)

        # After on_train_end, session should be inactive
        assert not adapter.is_session_active()

    def test_metrics_are_recorded(self, full_stack):
        """Two on_log calls produce two record_epoch entries in the adapter."""
        agent, adapter, _, _, callback = full_stack

        _run_full_lifecycle(callback)

        epoch_entries = [e for e in agent._entries if e["action_name"] == "record_epoch"]
        assert len(epoch_entries) == 2

    def test_eval_is_recorded(self, full_stack):
        """on_evaluate produces a record_eval entry in the adapter."""
        agent, _, _, _, callback = full_stack

        _run_full_lifecycle(callback)

        eval_entries = [e for e in agent._entries if e["action_name"] == "record_eval"]
        assert len(eval_entries) == 1

    def test_artifact_is_recorded(self, full_stack):
        """on_save produces a record_export entry in the adapter."""
        agent, _, _, _, callback = full_stack

        _run_full_lifecycle(callback)

        export_entries = [e for e in agent._entries if e["action_name"] == "record_export"]
        assert len(export_entries) == 1

    def test_correct_action_sequence(self, full_stack):
        """The full lifecycle produces the expected sequence of action types."""
        agent, _, _, _, callback = full_stack

        _run_full_lifecycle(callback)

        action_names = [e["action_name"] for e in agent._entries]
        # Expected: create_run, record_epoch x2, record_eval, record_export, complete_run
        assert "create_run" in action_names
        assert action_names.count("record_epoch") == 2
        assert action_names.count("record_eval") == 1
        assert action_names.count("record_export") == 1
        assert action_names.count("complete_run") == 1

    def test_verify_returns_coherent_state(self, full_stack):
        """After the full lifecycle, verify returns integrity=True."""
        _, adapter, _, _, callback = full_stack

        # Start session for verify (adapter needs active session)
        _run_full_lifecycle(callback)

        # Start a new session to verify
        adapter.start_session(agent_id="verify-test", label="verify")
        result = adapter.verify_chain()
        assert result.integrity is True


class TestResilience:
    """The callback must never crash the training loop, even if DSM writes fail."""

    def test_callback_survives_backend_failure(self, full_stack):
        """Training completes even if the agent fails mid-way."""
        agent, _, _, tracker, callback = full_stack

        args = DummyArgs()
        state = DummyState()
        control = DummyControl()

        # Start training normally
        callback.on_train_begin(args=args, state=state, control=control)

        # Break the agent — intend() will now return None (simulates DSM failure)
        original_intend = agent.intend
        agent.intend = lambda *a, **kw: None

        # These should not crash — callback catches exceptions
        state.epoch = 1.0
        callback.on_log(args=args, state=state, control=control, logs={"loss": 0.5})
        callback.on_evaluate(args=args, state=state, control=control, metrics={"eval_loss": 0.4})

        # Training should still end cleanly
        callback.on_train_end(args=args, state=state, control=control)

        # Run was still created (before the failure)
        history = tracker.get_run_history()
        assert len(history) >= 1


class TestMultipleRuns:
    """Multiple sequential training runs through the same stack."""

    def test_two_sequential_runs(self, full_stack):
        """Two full lifecycles produce two completed runs."""
        _, _, _, tracker, callback = full_stack

        # Run 1
        callback.on_train_begin(args=DummyArgs(), state=DummyState(), control=DummyControl())
        callback.on_log(args=DummyArgs(), state=DummyState(epoch=1), control=DummyControl(), logs={"loss": 0.5})
        callback.on_train_end(args=DummyArgs(), state=DummyState(epoch=1), control=DummyControl())

        # Run 2
        callback.on_train_begin(args=DummyArgs(), state=DummyState(), control=DummyControl())
        callback.on_log(args=DummyArgs(), state=DummyState(epoch=1), control=DummyControl(), logs={"loss": 0.3})
        callback.on_train_end(args=DummyArgs(), state=DummyState(epoch=1), control=DummyControl())

        history = tracker.get_run_history()
        assert len(history) == 2
        assert all(r.status == "completed" for r in history)

    def test_second_run_has_different_id(self, full_stack):
        """Each run gets a unique run_id."""
        _, _, _, tracker, callback = full_stack

        # Run 1
        callback.on_train_begin(args=DummyArgs(), state=DummyState(), control=DummyControl())
        run1_id = callback.run_id
        callback.on_train_end(args=DummyArgs(), state=DummyState(), control=DummyControl())

        # Run 2
        callback.on_train_begin(args=DummyArgs(), state=DummyState(), control=DummyControl())
        run2_id = callback.run_id
        callback.on_train_end(args=DummyArgs(), state=DummyState(), control=DummyControl())

        assert run1_id != run2_id
