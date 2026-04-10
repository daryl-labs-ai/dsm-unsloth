"""DSMCallback — HF TrainerCallback that logs training events to DSM.

Maps HuggingFace TrainerCallback events to DSM actions:

    HF Event          →  DSM Action
    on_train_begin    →  bridge.start() + tracker.create_run()
    on_log            →  tracker.record_epoch()
    on_evaluate       →  tracker.record_eval()
    on_save           →  tracker.record_export()
    on_train_end      →  tracker.complete_run() + bridge.stop()

Design:
    - Extends transformers.TrainerCallback (if available)
    - Falls back to a duck-typed base if transformers is not installed
    - Uses injected TrainingTracker + UnslothDSMBridge (never imports DSM directly)
    - Graceful no-op if called out of order (e.g., on_train_end before on_train_begin)
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from dsm_unsloth.config import UnslothDSMConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Duck-typed base — mirrors HF TrainerCallback interface without importing it
# ---------------------------------------------------------------------------

class _TrainerCallbackBase:
    """Minimal duck-type of transformers.TrainerCallback.

    If transformers is installed, DSMCallback can also be used as a real
    TrainerCallback subclass. If not, this base provides the same interface.
    """

    def on_train_begin(self, args, state, control, **kwargs):
        pass

    def on_train_end(self, args, state, control, **kwargs):
        pass

    def on_log(self, args, state, control, logs=None, **kwargs):
        pass

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        pass

    def on_save(self, args, state, control, **kwargs):
        pass


# Try to use the real HF base class if available
try:
    from transformers import TrainerCallback
    _HF_CALLBACK_AVAILABLE = True
except ImportError:
    TrainerCallback = _TrainerCallbackBase
    _HF_CALLBACK_AVAILABLE = False


# ---------------------------------------------------------------------------
# DSMCallback
# ---------------------------------------------------------------------------

class DSMCallback(TrainerCallback):
    """HuggingFace TrainerCallback that persists training events to DSM.

    Usage::

        from dsm_unsloth.integrations import DSMCallback
        from dsm_unsloth.backend import StubDSMBackend
        from dsm_unsloth.bridge import UnslothDSMBridge
        from dsm_unsloth.tracker import TrainingTracker

        backend = StubDSMBackend()
        config = UnslothDSMConfig()
        bridge = UnslothDSMBridge(backend=backend, config=config)
        tracker = TrainingTracker(backend=backend, config=config)

        callback = DSMCallback(bridge=bridge, tracker=tracker, config=config)

        # Pass to any HF Trainer / SFTTrainer / UnslothTrainer
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            callbacks=[callback],
        )
        trainer.train()

    Args:
        bridge: UnslothDSMBridge instance for session lifecycle.
        tracker: TrainingTracker instance for event recording.
        config: Optional UnslothDSMConfig.
        model_name: Optional model name override (default: extracted from args).
        task_type: Training task type (default: "sft").
        config_hash: Optional hash of training config for anti-recompute.
        dataset_hash: Optional hash of dataset for anti-recompute.
    """

    def __init__(
        self,
        bridge: Any,
        tracker: Any,
        config: Optional[UnslothDSMConfig] = None,
        model_name: str = "",
        task_type: str = "sft",
        config_hash: Optional[str] = None,
        dataset_hash: Optional[str] = None,
    ) -> None:
        self._bridge = bridge
        self._tracker = tracker
        self._config = config or UnslothDSMConfig()
        self._model_name = model_name
        self._task_type = task_type
        self._config_hash = config_hash
        self._dataset_hash = dataset_hash
        self._run_id: Optional[str] = None
        self._save_counter: int = 0

    # --- Factory ---

    @classmethod
    def from_config(
        cls,
        model_name: str = "",
        task_type: str = "sft",
        config_hash: Optional[str] = None,
        dataset_hash: Optional[str] = None,
        backend: Optional[Any] = None,
        dsm_config: Optional[UnslothDSMConfig] = None,
    ) -> "DSMCallback":
        """Create a DSMCallback with default backend/bridge/tracker.

        This is the recommended way to create a DSMCallback for quick use::

            callback = DSMCallback.from_config(model_name="llama-3.1-8b")
            trainer = SFTTrainer(..., callbacks=[callback])

        Args:
            model_name: Model name for provenance tracking.
            task_type: Training task type (default: "sft").
            config_hash: Optional hash of training config for anti-recompute.
            dataset_hash: Optional hash of dataset for anti-recompute.
            backend: Optional DSMBackendProtocol. Defaults to StubDSMBackend.
            dsm_config: Optional UnslothDSMConfig.
        """
        if backend is None:
            from dsm_unsloth.backend import StubDSMBackend
            backend = StubDSMBackend()
        config = dsm_config or UnslothDSMConfig()
        from dsm_unsloth.bridge import UnslothDSMBridge
        bridge = UnslothDSMBridge(backend=backend, config=config)
        from dsm_unsloth.tracker import TrainingTracker
        tracker = TrainingTracker(backend=backend, config=config)
        return cls(
            bridge=bridge,
            tracker=tracker,
            config=config,
            model_name=model_name,
            task_type=task_type,
            config_hash=config_hash,
            dataset_hash=dataset_hash,
        )

    # --- Lifecycle ---

    def on_train_begin(self, args, state, control, **kwargs):
        """Create a DSM run and start the bridge session."""
        if self._run_id is not None:
            logger.debug("DSMCallback: on_train_begin called but run already active")
            return

        # Extract model name from args if not provided
        model = self._model_name
        if not model:
            model = getattr(args, "_frozen_or_model_name", "")
        if not model:
            model = getattr(args, "model_name", "")
        if not model:
            model = "unknown-model"

        # Start bridge session
        try:
            self._bridge.start()
        except Exception:
            logger.warning("DSMCallback: failed to start bridge session", exc_info=True)

        # Create training run
        try:
            run = self._tracker.create_run(
                model_name=model,
                task_type=self._task_type,
                config_hash=self._config_hash,
                dataset_hash=self._dataset_hash,
            )
        except Exception:
            logger.warning("DSMCallback: failed to create training run, stopping bridge", exc_info=True)
            try:
                self._bridge.stop()
            except Exception:
                pass
            return
        self._run_id = run.run_id

    def on_train_end(self, args, state, control, **kwargs):
        """Complete the DSM run and stop the bridge session."""
        if self._run_id is None:
            logger.debug("DSMCallback: on_train_end called but no active run")
            return

        # Complete the run
        try:
            self._tracker.complete_run(self._run_id)
        except Exception:
            logger.warning("DSMCallback: failed to complete run", exc_info=True)

        # Stop bridge session
        try:
            self._bridge.stop()
        except Exception:
            logger.warning("DSMCallback: failed to stop bridge session", exc_info=True)

        self._run_id = None

    # --- Events ---

    def on_log(self, args, state, control, logs=None, **kwargs):
        """Record training metrics from on_log callback.

        HF on_log is called for 3 distinct event types:
          1. Training step metrics: {loss, grad_norm, learning_rate, epoch}
          2. Eval metrics:          {eval_loss, eval_runtime, eval_samples_per_second, ...}
          3. Final summary:         {train_runtime, train_loss, total_flos, ...}

        We only record type 1 (training metrics) here.
        Eval metrics are handled by on_evaluate.
        Summary metrics are skipped (not useful for provenance).
        """
        if self._run_id is None or logs is None:
            return

        # Detect eval log vs training log vs summary log
        log_keys = set(logs.keys())

        # Skip eval metrics — handled by on_evaluate
        # Only skip if eval_loss has a numeric value (string "not_a_number" is not a real eval)
        if "eval_loss" in log_keys and isinstance(logs.get("eval_loss"), (int, float)):
            return

        # Skip final summary — not useful for per-step provenance
        summary_keys = {"train_runtime", "train_loss", "total_flos", "train_samples_per_second"}
        if log_keys <= summary_keys:
            return

        epoch = int(getattr(state, "epoch", 0))
        step = int(getattr(state, "global_step", 0))

        # Filter to numeric metrics only
        numeric_logs = {
            k: float(v) for k, v in logs.items()
            if isinstance(v, (int, float))
        }
        if not numeric_logs:
            return

        try:
            self._tracker.record_epoch(
                run_id=self._run_id,
                epoch=epoch,
                metrics=numeric_logs,
            )
        except Exception:
            logger.warning("DSMCallback: failed to record epoch metrics", exc_info=True)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Record evaluation metrics from on_evaluate callback."""
        if self._run_id is None or metrics is None:
            return

        # Filter to numeric metrics only
        numeric_metrics = {
            k: float(v) for k, v in metrics.items()
            if isinstance(v, (int, float))
        }
        if not numeric_metrics:
            return

        try:
            self._tracker.record_eval(
                run_id=self._run_id,
                eval_name="evaluation",
                metrics=numeric_metrics,
            )
        except Exception:
            logger.warning("DSMCallback: failed to record evaluation", exc_info=True)

    def on_save(self, args, state, control, **kwargs):
        """Record a checkpoint save as an artifact."""
        if self._run_id is None:
            return

        self._save_counter += 1
        output_dir = getattr(args, "output_dir", "unknown")
        checkpoint_name = f"checkpoint-{self._save_counter}"

        try:
            self._tracker.record_export(
                run_id=self._run_id,
                kind="checkpoint",
                name=checkpoint_name,
                file_path=output_dir,
                file_hash="",  # Not computing hash for checkpoints in V0.2
                metadata={"save_counter": self._save_counter, "output_dir": output_dir},
            )
        except Exception:
            logger.warning("DSMCallback: failed to record save artifact", exc_info=True)

    # --- Properties ---

    @property
    def run_id(self) -> Optional[str]:
        """Current active run ID, or None if no run is active."""
        return self._run_id

    @property
    def is_active(self) -> bool:
        """Whether a training run is currently being tracked."""
        return self._run_id is not None
