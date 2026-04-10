"""Artifact registry for dsm-unsloth.

Tracks exported artifacts (models, LoRA adapters, GGUF exports, etc.)
in DSM as metadata-only records. Actual binary files stay on disk,
managed by Unsloth / filesystem / object store.

DSM stores ONLY:
    - file_path (reference to real file)
    - file_hash (SHA-256 for integrity verification)
    - file_size_bytes (metadata)
    - kind (artifact type)
    - parent_artifact_id (lineage)
    - metadata (arbitrary key-value pairs)

Integrity verification compares the hash stored in DSM against
the real file's hash on demand — no continuous monitoring.

Uses dependency injection: accepts any DSMBackendProtocol implementation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from dsm_unsloth.backend import DSMBackendProtocol
from dsm_unsloth.config import UnslothDSMConfig
from dsm_unsloth.schemas import ExportArtifact


def _iso_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _uuid() -> str:
    import uuid
    return uuid.uuid4().hex[:16]


def _compute_file_hash(file_path: str) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


class ArtifactRegistry:
    """Registry for training artifacts — metadata + hash + lineage.

    All artifact metadata is persisted to DSM via the backend protocol.
    Binary files are never touched — only referenced by path and hash.

    Args:
        backend: DSM backend implementing DSMBackendProtocol.
        config: Optional configuration.
    """

    def __init__(
        self,
        backend: Optional[DSMBackendProtocol] = None,
        config: Optional[UnslothDSMConfig] = None,
    ) -> None:
        self._backend = backend
        self._config = config or UnslothDSMConfig()
        self._artifacts: dict[str, ExportArtifact] = {}

    def _require_backend(self) -> DSMBackendProtocol:
        if self._backend is None:
            raise RuntimeError(
                "No DSM backend configured. "
                "Pass a backend via ArtifactRegistry(backend=...)."
            )
        return self._backend

    # --- Registration ---

    def register(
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
        """Register an artifact's metadata in DSM.

        Only metadata is stored — the actual file stays on disk.
        The registry is decoupled from the tracker: any run_id is accepted.

        Args:
            run_id: The training run that produced this artifact.
            kind: Artifact type (from ArtifactKind enum values).
            name: Human-readable artifact name.
            file_path: Path to the actual file on disk.
            file_hash: SHA-256 hash of the file (format: "sha256:...").
            file_size_bytes: Size of the file in bytes.
            parent_artifact_id: Optional parent artifact for lineage.
            metadata: Optional additional metadata dict.

        Returns:
            ExportArtifact with generated artifact_id.

        Raises:
            ArtifactRegistrationError: If registration fails.
        """
        artifact = ExportArtifact(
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

        self._artifacts[artifact.artifact_id] = artifact

        # Log to backend
        try:
            backend = self._require_backend()
            backend.log_action(
                action_name="register_artifact",
                description=f"Artifact registered: {name} ({kind})",
                params=json.dumps(artifact.to_dict()),
            )
        except RuntimeError:
            pass  # No backend configured — silent

        return artifact

    # --- Retrieval ---

    def get(self, artifact_id: str) -> Optional[ExportArtifact]:
        """Get an artifact by ID.

        Args:
            artifact_id: The artifact to retrieve.

        Returns:
            ExportArtifact or None if not found.
        """
        return self._artifacts.get(artifact_id)

    def list_for_run(self, run_id: str, limit: int = 50) -> list[ExportArtifact]:
        """List artifacts for a specific training run.

        Args:
            run_id: The training run ID.
            limit: Maximum number of artifacts to return.

        Returns:
            List of ExportArtifact, most recent first.
        """
        run_arts = [a for a in self._artifacts.values() if a.run_id == run_id]
        return list(reversed(run_arts[-limit:]))

    def list_all(
        self,
        kind: Optional[str] = None,
        limit: int = 100,
    ) -> list[ExportArtifact]:
        """List all artifacts, optionally filtered by kind.

        Args:
            kind: Optional ArtifactKind value to filter by.
            limit: Maximum number of artifacts to return.

        Returns:
            List of ExportArtifact, most recent first.
        """
        if kind is not None:
            filtered = [a for a in self._artifacts.values() if a.kind == kind]
        else:
            filtered = list(self._artifacts.values())
        return list(reversed(filtered[-limit:]))

    # --- Lineage ---

    def trace_lineage(self, artifact_id: str) -> list[ExportArtifact]:
        """Trace the lineage chain of an artifact.

        Follows parent_artifact_id links from the given artifact
        up to the root (no parent). Returns the chain ordered
        from most recent (given artifact) to oldest (root).

        Args:
            artifact_id: The artifact to trace.

        Returns:
            Ordered list of ExportArtifact. Empty if artifact not found.
            Stops gracefully if a parent in the chain is missing (broken chain).
        """
        chain: list[ExportArtifact] = []
        current_id = artifact_id

        visited: set[str] = set()
        max_depth = 100  # Prevent infinite loops

        while current_id and len(chain) < max_depth:
            if current_id in visited:
                break  # Cycle detected — stop
            visited.add(current_id)

            artifact = self._artifacts.get(current_id)
            if artifact is None:
                break  # Broken chain — stop gracefully

            chain.append(artifact)
            current_id = artifact.parent_artifact_id

        return chain

    # --- Integrity ---

    def verify_integrity(self, artifact_id: str) -> dict:
        """Verify that the stored hash matches the real file's hash.

        Compares the file_hash stored in DSM against a fresh SHA-256
        computation of the file at file_path.

        Args:
            artifact_id: The artifact to verify.

        Returns:
            Dict with keys:
            - match (bool): Whether hashes match
            - file_exists (bool): Whether the file exists on disk
            - artifact_id (str): The artifact ID
            - error (str, optional): Error description if applicable
        """
        artifact = self._artifacts.get(artifact_id)
        if artifact is None:
            return {
                "artifact_id": artifact_id,
                "match": False,
                "file_exists": False,
                "error": "artifact_not_found",
            }

        path = Path(artifact.file_path)
        if not path.exists():
            return {
                "artifact_id": artifact_id,
                "match": False,
                "file_exists": False,
            }

        # Compute actual hash
        try:
            actual_hash = _compute_file_hash(str(path))
        except (OSError, PermissionError) as e:
            return {
                "artifact_id": artifact_id,
                "match": False,
                "file_exists": True,
                "error": str(e),
            }

        match = actual_hash == artifact.file_hash

        return {
            "artifact_id": artifact_id,
            "match": match,
            "file_exists": True,
            "stored_hash": artifact.file_hash,
            "actual_hash": actual_hash,
        }
