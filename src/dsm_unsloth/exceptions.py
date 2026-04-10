"""Domain-specific exceptions for dsm-unsloth.

All exceptions inherit from DSMUnslothError for easy catch-all handling.
These are intentionally simple — no custom logic, just clear error taxonomy.
"""


class DSMUnslothError(Exception):
    """Base exception for all dsm-unsloth errors."""

    pass


class ConfigValidationError(DSMUnslothError):
    """Raised when configuration validation fails."""

    pass


class BridgeNotStartedError(DSMUnslothError):
    """Raised when bridge methods are called before bridge.start()."""

    pass


class TrainingSessionNotFoundError(DSMUnslothError):
    """Raised when a referenced training run does not exist in DSM."""

    pass


class ArtifactRegistrationError(DSMUnslothError):
    """Raised when artifact registration fails (e.g., hash mismatch, missing file)."""

    pass


class ChainIntegrityError(DSMUnslothError):
    """Raised when DSM hash chain verification fails.

    This indicates potential tampering or corruption in the memory store.
    """

    pass


class QueryError(DSMUnslothError):
    """Raised when a training history query fails."""

    pass
