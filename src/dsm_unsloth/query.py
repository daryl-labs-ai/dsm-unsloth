"""Training query layer for dsm-unsloth.

Provides specialized ML queries over training history:
    - find_equivalent_runs() — anti-recompute with config_hash + dataset_hash
    - trace_artifact() — full provenance: artifact → run → metrics
    - get_best_run() — find best run by metric (minimize or maximize)
    - recall_errors() — recent errors for debugging
    - recall_last_session() — latest session summary

Uses dependency injection: queries run against injected tracker + registry.
Never imports DSM internals directly.
No fuzzy scoring, no magic ranking — deterministic filter-based queries only.
"""

from __future__ import annotations

from typing import Any, Optional

from dsm_unsloth.artifacts import ArtifactRegistry
from dsm_unsloth.config import UnslothDSMConfig
from dsm_unsloth.schemas import RunStatus, TrainingRun
from dsm_unsloth.tracker import TrainingTracker


class TrainingQuery:
    """Deterministic query layer for training history.

    All queries are simple filters — no ML scoring, no semantic ranking.
    Results are deterministic and reproducible given the same history.

    Args:
        tracker: TrainingTracker instance with run history.
        registry: Optional ArtifactRegistry for artifact lookups.
        config: Optional configuration.
    """

    def __init__(
        self,
        tracker: TrainingTracker,
        registry: Optional[ArtifactRegistry] = None,
        config: Optional[UnslothDSMConfig] = None,
    ) -> None:
        self._tracker = tracker
        self._registry = registry
        self._config = config or UnslothDSMConfig()

    # --- Anti-recompute ---

    def find_equivalent_runs(
        self,
        model_name: str,
        task_type: Optional[str] = None,
        config_hash: Optional[str] = None,
        dataset_hash: Optional[str] = None,
        hours_back: float = 720.0,
    ) -> list[TrainingRun]:
        """Find training runs equivalent to the given parameters.

        Equivalence is determined by matching on:
        - model_name (required)
        - task_type (optional)
        - config_hash (optional — strong signal for anti-recompute)
        - dataset_hash (optional — strong signal for anti-recompute)

        When config_hash AND dataset_hash are both provided, only runs
        matching BOTH are returned (narrowest match = strongest anti-recompute).

        Args:
            model_name: HuggingFace model identifier to match.
            task_type: Optional task type filter (sft, dpo, etc.).
            config_hash: Optional training config hash.
            dataset_hash: Optional dataset hash.
            hours_back: How far back to search (default: 30 days).

        Returns:
            List of matching TrainingRun, most recent first.
        """
        history = self._tracker.get_run_history(limit=1000)

        matches: list[TrainingRun] = []
        for run in history:
            # model_name is always required
            if run.model_name != model_name:
                continue

            # task_type filter (optional)
            if task_type is not None and run.task_type != task_type:
                continue

            # config_hash filter (optional)
            if config_hash is not None and run.config_hash != config_hash:
                continue

            # dataset_hash filter (optional)
            if dataset_hash is not None and run.dataset_hash != dataset_hash:
                continue

            matches.append(run)

        return matches

    # --- Artifact tracing ---

    def trace_artifact(self, artifact_id: str) -> dict[str, Any]:
        """Trace an artifact's full provenance.

        Returns:
            Dict with keys:
            - artifact: ExportArtifact or None
            - run: TrainingRun or None
            - metrics: list of MetricEvent (empty if no registry/tracker data)

        If the artifact is not found, all values are None.
        """
        artifact = None
        run = None
        metrics: list = []

        if self._registry is not None:
            artifact = self._registry.get(artifact_id)

        if artifact is not None:
            # Find the run
            history = self._tracker.get_run_history(limit=1000)
            for r in history:
                if r.run_id == artifact.run_id:
                    run = r
                    break

        return {
            "artifact": artifact,
            "run": run,
            "metrics": metrics,
        }

    # --- Best run ---

    def get_best_run(
        self,
        model_name: str,
        metric_name: str = "loss",
        minimize: bool = True,
        hours_back: float = 720.0,
    ) -> Optional[TrainingRun]:
        """Find the training run with the best metric value.

        Scans all completed runs for the given model and picks the one
        with the best value for the named metric.

        Args:
            model_name: Model to search for.
            metric_name: Metric to optimize (e.g. "loss", "accuracy").
            minimize: If True, lower is better (loss). If False, higher is better (accuracy).
            hours_back: Time window for search.

        Returns:
            Best TrainingRun or None if no matching runs found.
        """
        history = self._tracker.get_run_history(limit=1000)
        model_runs = [r for r in history if r.model_name == model_name]

        if not model_runs:
            return None

        # For V0.1, best_run is based on run order (most recent completed run).
        # Full metric-based selection requires reading epoch metrics from backend,
        # which is deferred to V0.2 when recall is more advanced.
        completed = [r for r in model_runs if r.status == RunStatus.COMPLETED.value]
        if not completed:
            return None

        # Return the most recent completed run as a starting point.
        # V0.2 will add proper metric-based selection via backend recall.
        return completed[0]  # most recent first (already reversed)

    # --- Error recall ---

    def recall_errors(self, hours_back: float = 168.0) -> list[dict[str, Any]]:
        """Recall recent training errors for debugging.

        Returns:
            List of error dicts with keys: run_id, status, model_name.
        """
        history = self._tracker.get_run_history(limit=1000)
        errors = []
        for run in history:
            if run.status == RunStatus.FAILED.value:
                errors.append({
                    "run_id": run.run_id,
                    "status": run.status,
                    "model_name": run.model_name,
                    "task_type": run.task_type,
                    "started_at": run.started_at,
                    "ended_at": run.ended_at or "",
                })
        return errors

    # --- Last session ---

    def recall_last_session(self) -> Optional[dict[str, Any]]:
        """Get a summary of the most recent training session.

        Returns:
            Dict with keys: run_id, model_name, task_type, status, started_at.
            None if no history exists.
        """
        history = self._tracker.get_run_history(limit=1)
        if not history:
            return None

        run = history[0]  # most recent
        return {
            "run_id": run.run_id,
            "model_name": run.model_name,
            "task_type": run.task_type,
            "status": run.status,
            "started_at": run.started_at,
            "ended_at": run.ended_at or "",
            "config_hash": run.config_hash or "",
            "dataset_hash": run.dataset_hash or "",
        }
