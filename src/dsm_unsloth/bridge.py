"""Bridge between DSM (provable memory) and Unsloth (fast training).

This is the main integration point. All DSM interactions go through
the injected DSMBackendProtocol — never directly to DSM internals.

INTEGRATION STRATEGY (hypothesis — must be validated after clone audit):
    - Primary: Hook into HF/TRL SFTTrainer callbacks if available
    - Fallback: Thin non-invasive wrapper around the training loop
    - Last resort: Manual instrumentation / user-driven hook injection

This module does NOT import or depend on Unsloth directly.
It accepts schemas (TrainingRun, MetricEvent, etc.) and persists
them through the backend protocol.

IMPORTANT: This integration strategy is hypothesis-driven and must be
validated against the actual Unsloth codebase after local clone audit.
See docs/ADR-003-unsloth-strategy.md for details.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from dsm_unsloth.backend import DSMBackendProtocol
from dsm_unsloth.config import UnslothDSMConfig
from dsm_unsloth.exceptions import BridgeNotStartedError
from dsm_unsloth.schemas import (
    EvalResult,
    ExportArtifact,
    MetricEvent,
    TrainingRun,
)


class UnslothDSMBridge:
    """Bidirectional bridge between DSM memory and Unsloth training.

    Wraps DSM public API via the injected backend protocol.
    Never touches DSM internals, never patches Unsloth.

    Args:
        backend: DSM backend implementing DSMBackendProtocol.
                 StubDSMBackend for tests, DarylAgentAdapter for production.
        config: Optional configuration. Uses defaults if not provided.

    Usage:
        bridge = UnslothDSMBridge(backend=my_backend)
        bridge.start()
        bridge.register_training_run(run)
        bridge.log_metric(metric_event)
        bridge.stop()
    """

    def __init__(
        self,
        backend: Optional[DSMBackendProtocol] = None,
        config: Optional[UnslothDSMConfig] = None,
    ) -> None:
        self._backend = backend
        self._config = config or UnslothDSMConfig()
        self._running = False
        self._session_id = ""

    # --- Internal helpers ---

    def _require_backend(self) -> DSMBackendProtocol:
        if self._backend is None:
            raise RuntimeError(
                "No DSM backend configured. "
                "Pass a backend via UnslothDSMBridge(backend=...)."
            )
        return self._backend

    def _require_running(self) -> None:
        if not self._running:
            raise BridgeNotStartedError(
                "Bridge is not started. Call bridge.start() first."
            )

    # --- Lifecycle ---

    def start(self) -> str:
        """Start a DSM session and activate the bridge.

        Starts the DSM session FIRST, then optionally verifies chain
        integrity if config.verify_on_start is True.

        Returns:
            session_id: The DSM session identifier.

        Raises:
            RuntimeError: If no backend is configured.
        """
        backend = self._require_backend()

        # Idempotent: return existing session if already running
        if self._running:
            return self._session_id

        # Start the DSM session first (log_action requires active session)
        self._session_id = backend.start_session(
            agent_id=self._config.dsm_agent_id,
            label=self._config.dsm_session_label,
        )
        self._running = True

        # Verify chain integrity after starting if configured
        if self._config.verify_on_start:
            verify_result = backend.verify_chain()
            backend.log_action(
                action_name="verify_chain",
                description="Post-start chain integrity verification",
                params=json.dumps({
                    "integrity": verify_result.integrity,
                    "details": verify_result.details,
                }),
            )

        # Log bridge start
        backend.log_action(
            action_name="bridge_start",
            description="DSM × Unsloth bridge started",
            params=json.dumps({
                "session_id": self._session_id,
                "agent_id": self._config.dsm_agent_id,
                "config": {
                    "verify_on_start": self._config.verify_on_start,
                    "verify_on_stop": self._config.verify_on_stop,
                    "auto_register_artifacts": self._config.auto_register_artifacts,
                },
            }),
        )

        return self._session_id

    def stop(self) -> dict:
        """End the DSM session and deactivate the bridge.

        If config.verify_on_stop is True, verifies chain integrity
        before ending the session.

        Returns:
            Summary dict with keys: session_id, entries_count, integrity.

        Raises:
            BridgeNotStartedError: If bridge is not running.
        """
        self._require_running()
        backend = self._require_backend()

        # Verify chain before stopping if configured
        integrity = True
        if self._config.verify_on_stop:
            verify_result = backend.verify_chain()
            integrity = verify_result.integrity

        # End the DSM session
        summary = backend.end_session()
        self._running = False

        # Enrich summary
        summary["integrity"] = integrity

        return summary

    def is_running(self) -> bool:
        """Check if the bridge is currently active."""
        return self._running

    # --- Event registration ---

    def register_training_run(self, run: TrainingRun) -> str:
        """Persist a TrainingRun to DSM.

        Args:
            run: The training run to register.

        Returns:
            intent_id: DSM hash chain reference.

        Raises:
            BridgeNotStartedError: If bridge is not started.
        """
        self._require_running()
        backend = self._require_backend()

        result = backend.log_action(
            action_name="register_training_run",
            description=f"Training run: {run.model_name} ({run.task_type})",
            params=json.dumps(run.to_dict()),
        )
        return result.intent_id

    def log_metric(self, event: MetricEvent) -> str:
        """Log a metric event to DSM.

        Args:
            event: The metric event to log.

        Returns:
            intent_id: DSM hash chain reference.

        Raises:
            BridgeNotStartedError: If bridge is not started.
        """
        self._require_running()
        backend = self._require_backend()

        result = backend.log_action(
            action_name="log_metric",
            description=f"Metric: {event.event_type} epoch={event.epoch}",
            params=json.dumps(event.to_dict()),
        )
        return result.intent_id

    def log_eval(self, result: EvalResult) -> str:
        """Log an evaluation result to DSM.

        Args:
            result: The evaluation result to log.

        Returns:
            intent_id: DSM hash chain reference.

        Raises:
            BridgeNotStartedError: If bridge is not started.
        """
        self._require_running()
        backend = self._require_backend()

        log_result = backend.log_action(
            action_name="log_eval",
            description=f"Evaluation: {result.eval_name}",
            params=json.dumps(result.to_dict()),
        )
        return log_result.intent_id

    def register_export(self, artifact: ExportArtifact) -> str:
        """Register an exported artifact's metadata in DSM.

        Only metadata is stored — the actual file stays on disk.

        Args:
            artifact: The export artifact to register.

        Returns:
            intent_id: DSM hash chain reference.

        Raises:
            BridgeNotStartedError: If bridge is not started.
        """
        self._require_running()
        backend = self._require_backend()

        result = backend.log_action(
            action_name="register_export",
            description=f"Artifact: {artifact.name} ({artifact.kind})",
            params=json.dumps(artifact.to_dict()),
        )
        return result.intent_id

    def log_error(
        self,
        run_id: str,
        error: Exception,
        context: dict[str, Any],
    ) -> str:
        """Log a training error to DSM.

        Args:
            run_id: The training run that encountered the error.
            error: The exception that was raised.
            context: Additional context dict (epoch, step, gpu, etc.).

        Returns:
            intent_id: DSM hash chain reference.

        Raises:
            BridgeNotStartedError: If bridge is not started.
        """
        self._require_running()
        backend = self._require_backend()

        result = backend.log_action(
            action_name="log_error",
            description=f"Error in run {run_id}: {type(error).__name__}: {error}",
            params=json.dumps({
                "run_id": run_id,
                "error_type": type(error).__name__,
                "error_message": str(error),
                "context": context,
            }),
        )
        return result.intent_id

    # --- Verification ---

    def verify_chain(self) -> dict:
        """Verify the integrity of the DSM hash chain.

        Returns:
            Dict with keys: integrity (bool), details (dict).

        Raises:
            BridgeNotStartedError: If bridge is not started.
        """
        self._require_running()
        backend = self._require_backend()

        result = backend.verify_chain()
        return {
            "integrity": result.integrity,
            "details": result.details,
        }
