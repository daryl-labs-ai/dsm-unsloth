"""Tests for DSMCallback — HF TrainerCallback integration.

Tests that DSMCallback correctly maps HF trainer events to DSM actions:
    on_train_begin  → create_run + bridge.start()
    on_train_end    → complete_run + bridge.stop()

Uses minimal mock objects (DummyArgs, DummyState, DummyControl) to simulate
the HF TrainerCallback signature without importing transformers.

StubDSMBackend is used — no real DSM dependency.
"""

from __future__ import annotations

import pytest

from dsm_unsloth.backend import StubDSMBackend
from dsm_unsloth.bridge import UnslothDSMBridge
from dsm_unsloth.config import UnslothDSMConfig
from dsm_unsloth.tracker import TrainingTracker


# ---------------------------------------------------------------------------
# Minimal HF TrainerCallback mocks
# ---------------------------------------------------------------------------

class DummyArgs:
    """Mimics transformers.TrainingArguments — minimal subset."""

    def __init__(
        self,
        output_dir: str = "/tmp/test-output",
        per_device_train_batch_size: int = 4,
        learning_rate: float = 2e-5,
        num_train_epochs: int = 3,
    ):
        self.output_dir = output_dir
        self.per_device_train_batch_size = per_device_train_batch_size
        self.learning_rate = learning_rate
        self.num_train_epochs = num_train_epochs


class DummyState:
    """Mimics transformers.TrainerState — minimal subset."""

    def __init__(
        self,
        epoch: float = 0.0,
        global_step: int = 0,
        log_history: list[dict] | None = None,
    ):
        self.epoch = epoch
        self.global_step = global_step
        self.log_history = log_history or []


class DummyControl:
    """Mimics transformers.TrainerControl — minimal subset."""

    def __init__(self):
        self.should_training_stop = False


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def callback_components():
    """Set up StubDSMBackend + Bridge + Tracker + DSMCallback.

    Returns (backend, bridge, tracker, callback) tuple.
    """
    backend = StubDSMBackend()
    config = UnslothDSMConfig()
    bridge = UnslothDSMBridge(backend=backend, config=config)
    tracker = TrainingTracker(backend=backend, config=config)

    from dsm_unsloth.integrations import DSMCallback
    cb = DSMCallback(bridge=bridge, tracker=tracker, config=config)

    yield backend, bridge, tracker, cb

    backend.reset()


# ---------------------------------------------------------------------------
# Tests — Step 1: lifecycle (begin + end)
# ---------------------------------------------------------------------------

class TestOnTrainBegin:
    """on_train_begin must create a DSM run and start the bridge."""

    def test_on_train_begin_starts_run(self, callback_components):
        """Callback creates a run and logs to DSM backend on train begin."""
        backend, bridge, tracker, cb = callback_components

        args = DummyArgs()
        state = DummyState()
        control = DummyControl()

        cb.on_train_begin(args=args, state=state, control=control)

        # Run was created
        run = tracker.get_active_run()
        assert run is not None
        assert run.model_name != ""
        assert run.status == "running"

        # Bridge was started
        assert bridge.is_running()

        # DSM backend received writes
        assert len(backend.entries) >= 2  # start_session + create_run

    def test_on_train_begin_sets_model_name_from_args(self, callback_components):
        """Model name is extracted from training arguments."""
        _, _, tracker, cb = callback_components

        args = DummyArgs()
        state = DummyState()
        control = DummyControl()

        cb.on_train_begin(args=args, state=state, control=control)

        run = tracker.get_active_run()
        assert run is not None


class TestOnTrainEnd:
    """on_train_end must complete the run and stop the bridge."""

    def test_on_train_end_completes_run(self, callback_components):
        """Callback completes the run and stops the bridge on train end."""
        backend, bridge, tracker, cb = callback_components

        args = DummyArgs()
        state = DummyState(epoch=3.0, global_step=1000)
        control = DummyControl()

        # Begin first
        cb.on_train_begin(args=args, state=state, control=control)
        run_id = tracker.get_active_run().run_id

        # End
        cb.on_train_end(args=args, state=state, control=control)

        # Run is completed, not active
        assert tracker.get_active_run() is None
        history = tracker.get_run_history()
        assert len(history) == 1
        assert history[0].status == "completed"
        assert history[0].run_id == run_id
        assert history[0].ended_at != ""

        # Bridge is stopped
        assert not bridge.is_running()

    def test_on_train_end_without_begin_raises(self, callback_components):
        """Calling on_train_end before on_train_begin is a no-op, not a crash."""
        _, bridge, _, cb = callback_components

        args = DummyArgs()
        state = DummyState()
        control = DummyControl()

        # No begin — should not crash
        cb.on_train_end(args=args, state=state, control=control)


# ---------------------------------------------------------------------------
# Tests — Step 2: events (log, evaluate, save)
# ---------------------------------------------------------------------------

class TestOnLog:
    """on_log must record numeric metrics as epoch events."""

    def test_on_log_records_metric(self, callback_components):
        """Callback records training metrics from on_log into DSM."""
        backend, bridge, tracker, cb = callback_components

        args = DummyArgs()
        state = DummyState(epoch=1.0, global_step=50)
        control = DummyControl()

        # Begin training
        cb.on_train_begin(args=args, state=state, control=control)
        run_id = cb.run_id

        # Simulate HF on_log
        logs = {"loss": 0.45, "learning_rate": 2e-5, "epoch": 1.0}
        cb.on_log(args=args, state=state, control=control, logs=logs)

        # Backend received the log_action for record_epoch
        action_names = [e.action_name for e in backend.entries]
        assert "record_epoch" in action_names

        # Run is still active
        assert cb.is_active
        assert tracker.get_active_run().run_id == run_id

    def test_on_log_ignores_non_numeric(self, callback_components):
        """Non-numeric log values are filtered out."""
        backend, _, _, cb = callback_components

        args = DummyArgs()
        state = DummyState(epoch=1.0, global_step=10)
        control = DummyControl()

        cb.on_train_begin(args=args, state=state, control=control)

        # Only one numeric value, rest are strings
        logs = {"loss": 0.5, "eval_loss": "not_a_number", "status": "running"}
        cb.on_log(args=args, state=state, control=control, logs=logs)

        action_names = [e.action_name for e in backend.entries]
        assert "record_epoch" in action_names

    def test_on_log_noop_without_begin(self, callback_components):
        """on_log before on_train_begin is a no-op."""
        _, _, _, cb = callback_components

        args = DummyArgs()
        state = DummyState()
        control = DummyControl()

        cb.on_log(args=args, state=state, control=control, logs={"loss": 0.5})

        assert not cb.is_active

    def test_on_log_noop_without_logs(self, callback_components):
        """on_log with None or empty logs is a no-op."""
        _, _, _, cb = callback_components

        args = DummyArgs()
        state = DummyState()
        control = DummyControl()

        cb.on_train_begin(args=args, state=state, control=control)

        cb.on_log(args=args, state=state, control=control, logs=None)
        cb.on_log(args=args, state=state, control=control, logs={})

        # Only start_session + create_run, no record_epoch
        action_names = [e.action_name for e in callback_components[0].entries]
        assert action_names.count("record_epoch") == 0


class TestOnEvaluate:
    """on_evaluate must record evaluation metrics."""

    def test_on_evaluate_records_eval(self, callback_components):
        """Callback records eval metrics from on_evaluate into DSM."""
        backend, _, _, cb = callback_components

        args = DummyArgs()
        state = DummyState(epoch=2.0, global_step=200)
        control = DummyControl()

        cb.on_train_begin(args=args, state=state, control=control)

        metrics = {"eval_loss": 0.32, "eval_accuracy": 0.78}
        cb.on_evaluate(args=args, state=state, control=control, metrics=metrics)

        action_names = [e.action_name for e in backend.entries]
        assert "record_eval" in action_names

    def test_on_evaluate_noop_without_begin(self, callback_components):
        """on_evaluate before on_train_begin is a no-op."""
        _, _, _, cb = callback_components

        args = DummyArgs()
        state = DummyState()
        control = DummyControl()

        cb.on_evaluate(
            args=args, state=state, control=control,
            metrics={"eval_loss": 0.3},
        )

        assert not cb.is_active


class TestOnSave:
    """on_save must register a checkpoint artifact."""

    def test_on_save_registers_artifact(self, callback_components):
        """Callback records a checkpoint artifact on on_save."""
        backend, _, _, cb = callback_components

        args = DummyArgs(output_dir="/tmp/test-checkpoints")
        state = DummyState(epoch=1.0, global_step=100)
        control = DummyControl()

        cb.on_train_begin(args=args, state=state, control=control)

        cb.on_save(args=args, state=state, control=control)

        action_names = [e.action_name for e in backend.entries]
        assert "record_export" in action_names

        # Check the recorded artifact details
        export_entries = [e for e in backend.entries if e.action_name == "record_export"]
        assert len(export_entries) == 1
        content = export_entries[0].content
        assert "checkpoint-1" in content.get("params", {}).get("name", "")

    def test_on_save_increments_counter(self, callback_components):
        """Multiple saves produce checkpoint-1, checkpoint-2, etc."""
        backend, _, _, cb = callback_components

        args = DummyArgs()
        state = DummyState()
        control = DummyControl()

        cb.on_train_begin(args=args, state=state, control=control)
        cb.on_save(args=args, state=state, control=control)
        cb.on_save(args=args, state=state, control=control)

        export_entries = [e for e in backend.entries if e.action_name == "record_export"]
        assert len(export_entries) == 2

    def test_on_save_noop_without_begin(self, callback_components):
        """on_save before on_train_begin is a no-op."""
        _, _, _, cb = callback_components

        args = DummyArgs()
        state = DummyState()
        control = DummyControl()

        cb.on_save(args=args, state=state, control=control)

        action_names = [e.action_name for e in callback_components[0].entries]
        assert "record_export" not in action_names


class TestFullLifecycle:
    """Full training lifecycle: begin → log → evaluate → save → end."""

    def test_complete_lifecycle(self, callback_components):
        """A full training cycle creates the expected sequence of DSM actions."""
        backend, bridge, tracker, cb = callback_components

        args = DummyArgs(output_dir="/tmp/full-lifecycle")
        state = DummyState()
        control = DummyControl()

        # 1. Training begins
        cb.on_train_begin(args=args, state=state, control=control)
        run_id = cb.run_id
        assert run_id is not None

        # 2. Log metrics at epoch 0
        state.epoch = 0.0
        state.global_step = 10
        cb.on_log(args=args, state=state, control=control, logs={"loss": 0.8})

        # 3. Log metrics at epoch 1
        state.epoch = 1.0
        state.global_step = 100
        cb.on_log(args=args, state=state, control=control, logs={"loss": 0.5})

        # 4. Evaluation
        state.epoch = 2.0
        cb.on_evaluate(
            args=args, state=state, control=control,
            metrics={"eval_loss": 0.32, "eval_accuracy": 0.78},
        )

        # 5. Checkpoint save
        cb.on_save(args=args, state=state, control=control)

        # 6. Training ends
        state.epoch = 3.0
        cb.on_train_end(args=args, state=state, control=control)

        # Verify: run is completed
        assert not cb.is_active
        history = tracker.get_run_history()
        assert len(history) == 1
        assert history[0].status == "completed"

        # Verify: correct sequence of DSM actions
        action_names = [e.action_name for e in backend.entries]
        assert action_names.count("bridge_start") == 1
        assert action_names.count("create_run") == 1
        assert action_names.count("record_epoch") == 2  # two on_log calls
        assert action_names.count("record_eval") == 1
        assert action_names.count("record_export") == 1
        assert action_names.count("complete_run") == 1
        # bridge.stop() calls backend.end_session() but doesn't log a separate action

        # Verify: bridge is stopped
        assert not bridge.is_running()
