"""Training lifecycle tracker for dsm-unsloth.

Records training runs, metrics, evaluations, and exports into DSM
via the injected DSMBackendProtocol. Zero direct DSM imports.

All writes go through the backend protocol:
    - StubDSMBackend for tests (deterministic, in-memory)
    - DarylAgentAdapter for production (wraps real DarylAgent)
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from dsm_unsloth.backend import DSMBackendProtocol
from dsm_unsloth.config import UnslothDSMConfig
from dsm_unsloth.exceptions import TrainingSessionNotFoundError
logger = logging.getLogger(__name__)
from dsm_unsloth.schemas import (
    EventType,
    ExportArtifact,
    MetricEvent,
    RunStatus,
    TrainingRun,
)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _uuid() -> str:
    return uuid.uuid4().hex[:16]


class TrainingTracker:
    """Tracks the lifecycle of training runs and persists events to DSM.

    Uses dependency injection: accepts any DSMBackendProtocol implementation.
    Never imports DSM internals directly.

    Args:
        backend: DSM backend (StubDSMBackend for tests, real adapter for prod).
        config: Optional configuration.
    """

    def __init__(
        self,
        backend: Optional[DSMBackendProtocol] = None,
        config: Optional[UnslothDSMConfig] = None,
    ) -> None:
        self._backend = backend
        self._config = config or UnslothDSMConfig()
        self._active_run: Optional[TrainingRun] = None
        self._runs: list[TrainingRun] = []

    # --- Internal: ensure backend ---

    def _require_backend(self) -> DSMBackendProtocol:
        if self._backend is None:
            raise RuntimeError(
                "No DSM backend configured. "
                "Pass a backend via TrainingTracker(backend=...) or install dsm-unsloth[dsm]."
            )
        return self._backend

    # --- Run lifecycle ---

    def create_run(
        self,
        model_name: str,
        task_type: str = "sft",
        tags: tuple[str, ...] = (),
        config_hash: Optional[str] = None,
        dataset_hash: Optional[str] = None,
        parent_run_id: Optional[str] = None,
    ) -> TrainingRun:
        """Create a new training run and log it to DSM.

        Args:
            model_name: HuggingFace model identifier (e.g. "unsloth/llama-3.1-8b").
            task_type: Training task type (sft, dpo, ppo, grpo, kto, continued_pretraining).
            tags: Optional tags for categorization.
            config_hash: Hash of the training configuration for anti-recompute.
            dataset_hash: Hash of the prepared dataset for anti-recompute.
            parent_run_id: Optional parent run ID for lineage tracking.

        Returns:
            TrainingRun with generated run_id and timestamps.
        """
        run = TrainingRun(
            run_id=_uuid(),
            model_name=model_name,
            task_type=task_type,
            status=RunStatus.RUNNING.value,
            started_at=_iso_now(),
            config_hash=config_hash,
            dataset_hash=dataset_hash,
            parent_run_id=parent_run_id,
            tags=tags,
        )

        self._active_run = run
        self._runs.append(run)

        # Log to backend
        try:
            backend = self._require_backend()
            backend.log_action(
                action_name="create_run",
                description=f"Training run created: {model_name}",
                params=json.dumps(run.to_dict()),
            )
        except RuntimeError:
            logger.debug("Tracker: no backend configured, event not persisted")

        return run

    def complete_run(
        self,
        run_id: str,
        status: str = RunStatus.COMPLETED.value,
    ) -> TrainingRun:
        """Mark a run as completed (or cancelled).

        Args:
            run_id: The run to complete.
            status: Final status (default: "completed").

        Returns:
            Updated TrainingRun with ended_at set.

        Raises:
            TrainingSessionNotFoundError: If run_id is not found.
        """
        run = self._find_run(run_id)
        if run is None:
            raise TrainingSessionNotFoundError(f"Run not found: {run_id}")

        # Create updated copy (frozen, so we need to rebuild)
        completed = TrainingRun(
            run_id=run.run_id,
            model_name=run.model_name,
            task_type=run.task_type,
            status=status,
            started_at=run.started_at,
            ended_at=_iso_now(),
            base_model_revision=run.base_model_revision,
            parent_run_id=run.parent_run_id,
            config_hash=run.config_hash,
            dataset_hash=run.dataset_hash,
            tags=run.tags,
        )

        # Replace in history
        self._runs = [completed if r.run_id == run_id else r for r in self._runs]

        # Clear active if it was this run
        if self._active_run and self._active_run.run_id == run_id:
            self._active_run = None

        # Log to backend
        try:
            backend = self._require_backend()
            backend.log_action(
                action_name="complete_run",
                description=f"Run {run_id} completed with status: {status}",
                params=json.dumps(completed.to_dict()),
            )
        except RuntimeError:
            logger.debug("Tracker: no backend configured, event not persisted")

        return completed

    def fail_run(self, run_id: str, error: str) -> TrainingRun:
        """Mark a run as failed.

        Args:
            run_id: The run to fail.
            error: Error description.

        Returns:
            Updated TrainingRun with status="failed".

        Raises:
            TrainingSessionNotFoundError: If run_id is not found.
        """
        try:
            backend = self._require_backend()
            backend.log_action(
                action_name="fail_run",
                description=f"Run {run_id} failed: {error}",
                params=json.dumps({"run_id": run_id, "error": error}),
            )
        except RuntimeError:
            logger.debug("Tracker: no backend configured, event not persisted")

        return self.complete_run(run_id, status=RunStatus.FAILED.value)

    # --- Event recording ---

    def record_epoch(
        self,
        run_id: str,
        epoch: int,
        metrics: dict[str, float],
    ) -> MetricEvent:
        """Record a metric event at the end of an epoch.

        Args:
            run_id: The training run ID.
            epoch: Epoch number (0-indexed).
            metrics: Dictionary of metric names to values.

        Returns:
            MetricEvent with generated event_id.

        Raises:
            TrainingSessionNotFoundError: If run_id is not found.
        """
        self._require_run(run_id)

        evt = MetricEvent(
            event_id=_uuid(),
            run_id=run_id,
            event_type=EventType.EPOCH_END.value,
            epoch=epoch,
            metrics=metrics,
            timestamp=_iso_now(),
        )

        try:
            backend = self._require_backend()
            backend.log_action(
                action_name="record_epoch",
                description=f"Epoch {epoch} completed for run {run_id}",
                params=json.dumps(evt.to_dict()),
            )
        except RuntimeError:
            logger.debug("Tracker: no backend configured, event not persisted")

        return evt

    def record_eval(
        self,
        run_id: str,
        eval_name: str,
        metrics: dict[str, float],
    ) -> "EvalResult":
        """Record an evaluation result.

        Args:
            run_id: The training run ID.
            eval_name: Name of the evaluation (e.g. "eval_mmlu").
            metrics: Dictionary of metric names to values.

        Returns:
            EvalResult with generated event_id.

        Raises:
            TrainingSessionNotFoundError: If run_id is not found.
        """
        self._require_run(run_id)

        from dsm_unsloth.schemas import EvalResult

        ev = EvalResult(
            event_id=_uuid(),
            run_id=run_id,
            eval_name=eval_name,
            metrics=metrics,
            timestamp=_iso_now(),
        )

        try:
            backend = self._require_backend()
            backend.log_action(
                action_name="record_eval",
                description=f"Evaluation {eval_name} completed for run {run_id}",
                params=json.dumps(ev.to_dict()),
            )
        except RuntimeError:
            logger.debug("Tracker: no backend configured, event not persisted")

        return ev

    def record_export(
        self,
        run_id: str,
        kind: str,
        name: str,
        file_path: str,
        file_hash: str,
        file_size_bytes: int = 0,
        parent_artifact_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ExportArtifact:
        """Record an exported artifact.

        Only metadata is stored in DSM — the actual file stays on disk.

        Args:
            run_id: The training run ID.
            kind: Artifact type (from ArtifactKind enum).
            name: Human-readable artifact name.
            file_path: Path to the actual file on disk.
            file_hash: SHA-256 hash of the file.
            file_size_bytes: Size of the file in bytes.
            parent_artifact_id: Optional parent artifact for lineage.
            metadata: Optional additional metadata dict.

        Returns:
            ExportArtifact with generated artifact_id.

        Raises:
            TrainingSessionNotFoundError: If run_id is not found.
        """
        self._require_run(run_id)

        art = ExportArtifact(
            artifact_id=_uuid(),
            run_id=run_id,
            kind=kind,
            name=name,
            file_path=file_path,
            file_hash=file_hash,
            file_size_bytes=file_size_bytes,
            parent_artifact_id=parent_artifact_id,
            metadata=metadata or {},
            timestamp=_iso_now(),
        )

        try:
            backend = self._require_backend()
            backend.log_action(
                action_name="record_export",
                description=f"Artifact exported: {name} ({kind})",
                params=json.dumps(art.to_dict()),
            )
        except RuntimeError:
            logger.debug("Tracker: no backend configured, event not persisted")

        return art

    # --- History ---

    def get_active_run(self) -> Optional[TrainingRun]:
        """Get the currently active (running) run, or None."""
        return self._active_run

    def get_run_history(self, limit: int = 50) -> list[TrainingRun]:
        """Get the history of all runs, most recent first.

        Args:
            limit: Maximum number of runs to return.
        """
        return list(reversed(self._runs[-limit:]))

    # --- Internal helpers ---

    def _find_run(self, run_id: str) -> Optional[TrainingRun]:
        """Find a run by ID in the history."""
        for run in self._runs:
            if run.run_id == run_id:
                return run
        return None

    def _require_run(self, run_id: str) -> TrainingRun:
        """Find a run by ID or raise TrainingSessionNotFoundError."""
        run = self._find_run(run_id)
        if run is None:
            raise TrainingSessionNotFoundError(f"Run not found: {run_id}")
        return run
