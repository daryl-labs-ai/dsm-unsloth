"""dsm-unsloth — Provable memory for Unsloth training runs.

This package records training provenance, metrics, artifact lineage,
and evaluation results from Unsloth into DSM (Deterministic Sharding Memory).

Design Principles:
    1. DSM core is immutable — we never touch src/dsm/core/
    2. Unsloth hot path is untouchable — we never patch kernels, trainers, or save pipelines
    3. All integration is external — this is a standalone companion package
    4. Logging is non-blocking — DSM writes must not slow down training
    5. Artifacts are referenced, not stored — DSM stores hashes and metadata, files stay on disk
    6. Lineage is first-class — every artifact traces back to its origin

See Also:
    - docs/ADR-001-architecture.md — External bridge pattern decision
    - docs/ADR-002-dsm-boundary.md — Allowed vs forbidden DSM imports
    - docs/ADR-003-unsloth-strategy.md — Unsloth integration strategy (hypothesis-driven)
"""

__version__ = "0.3.1"

# Lazy imports — these will raise ImportError only when actually used,
# not at package import time. This keeps dsm-unsloth importable even
# without daryl-dsm installed (useful for schema-only usage).

def __getattr__(name: str):
    """Lazy-load public API symbols to avoid hard dependency at import time.

    Raises AttributeError with a consistent message pattern:
    - Module not yet implemented: "{name} is not yet available — module not implemented"
    - Optional dependency missing:  "{name} is not available — optional dependency not installed"
    - Unknown symbol:               "module 'dsm_unsloth' has no attribute {name}"
    """
    _LAZY_MAP = {
        "UnslothDSMBridge": ".bridge",
        "TrainingTracker": ".tracker",
        "ArtifactRegistry": ".artifacts",
        "TrainingQuery": ".query",
        "UnslothDSMConfig": ".config",
    }
    if name in _LAZY_MAP:
        try:
            mod = __import__(
                f"{__name__}{_LAZY_MAP[name]}", fromlist=[name]
            )
            return getattr(mod, name)
        except ModuleNotFoundError:
            raise AttributeError(
                f"'{name}' is not yet available — module not implemented"
            ) from None
        except ImportError as exc:
            raise AttributeError(
                f"'{name}' is not available — optional dependency not installed: {exc}"
            ) from None
    raise AttributeError(f"module 'dsm_unsloth' has no attribute {name!r}")


# Public API — expanded as modules stabilize.
# Lazy-loaded symbols are available via __getattr__ and listed here for tooling.
__all__ = [
    "__version__",
    "exceptions",
    "DSMCallback",
    "TrainingTracker",
    "UnslothDSMBridge",
    "DarylAgentAdapter",
    "ArtifactRegistry",
    "TrainingQuery",
    "UnslothDSMConfig",
]
