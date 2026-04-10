# Changelog

## [0.3.1] - 2026-04-10

### Fixed
- Prevent silent data loss: narrowed exception handling in tracker (RuntimeError → logger.debug)
- Bridge start is now truly idempotent; test assertions corrected (id1 == id2)
- `__all__` now matches public API (lazy exports coherent with `__getattr__`)
- Enforced `daryl-dsm>=0.9.0,<1.0` per ADR-002
- Guard `create_run()` failure to avoid inconsistent bridge state
- Updated stale smoke test count (172 → 224)
- Removed unused imports (`os` in config.py, `hashlib` in backend.py)
- Documented frozen-dataclass + mutable-dict limitation in schemas.py
- Documented YAML parser limitations in config.py

### Verified
- 224/224 tests passing, zero regressions
- External audit findings addressed (8 fixes in one pass)

## [0.3.0] - 2025-04-10

### Added
- **DSMCallback** — HF/TRL `TrainerCallback` integration (one-line setup)
- **DSMCallback.from_config()** — factory method for quick usage without manual backend setup
- **DarylAgentAdapter** — real DSM backend adapter (wraps DarylAgent public API)
- Runtime validation: HF Trainer + TRL SFTTrainer tested and verified
- Pre-release checks: clean install, failure resilience, overhead, compatibility
- `examples/quickstart.py` — minimal working example
- ADR-005 (V0.2 validation) and ADR-006 (V0.3 runtime results)

### Changed
- `on_log` now filters eval metrics and training summary to avoid duplicate recording
- README rewritten as production-facing documentation

### Fixed
- `on_log` was recording eval metrics as epoch events → added eval detection filter
- `on_log` was recording final training summary → added summary key detection

### Verified
- 224 tests passing on transformers 5.5.3 + trl 1.0.0 + Python 3.13
- Overhead: ~0–2% on CPU runs (negligible on GPU)
- Training survives broken/null DSM backends without crash
- No forbidden imports (dsm.core, dsm.rr, unsloth) in source

## [0.2.0] - 2025-04-10

### Added
- **DSMCallback** — `TrainerCallback` subclass mapping HF events to DSM actions
- **DarylAgentAdapter** — adapter wrapping `DarylAgent` public API to `DSMBackendProtocol`
- **Integration tests** — end-to-end DSMCallback → Tracker → Bridge → Adapter flow (10 tests)
- `__init__.py` lazy imports for unimplemented modules

### Verified
- 52 new tests (14 callback + 28 adapter + 10 integration)
- 224 total tests, zero regressions
- ADR-003 hypotheses confirmed on real Unsloth repo code

## [0.1.0] - 2025-04-10

### Added
- Initial package scaffold with zero required dependencies
- **schemas.py** — ML domain contracts (TrainingRun, MetricEvent, EvalResult, ExportArtifact, DatasetRecipe)
- **config.py** — frozen configuration with YAML/TOML loading (stdlib only)
- **backend.py** — `DSMBackendProtocol` + `StubDSMBackend` (in-memory test double)
- **tracker.py** — training run lifecycle (create, complete, fail, record metrics/evals/exports)
- **bridge.py** — DSM session management via injected backend
- **artifacts.py** — artifact registry with metadata, hash, and lineage tracing
- **query.py** — history queries with anti-recompute (config_hash + dataset_hash)
- **exceptions.py** — 7 domain-specific error classes
- 3 ADRs (architecture, DSM boundary, Unsloth strategy)
- 172 tests (TDD from day one)
