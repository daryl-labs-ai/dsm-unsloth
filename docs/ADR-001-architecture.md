# ADR-001: Architecture — External Bridge Pattern

| Field | Value |
|-------|-------|
| **Status** | Accepted |
| **Date** | 2026-04-10 |
| **Deciders** | DSM × Unsloth integration team |
| **Scope** | dsm-unsloth V0.1 |

---

## Context

dsm-unsloth must integrate two independent systems with conflicting constraints:

- **DSM** (daryl-labs-ai/daryl): Append-only provable memory with SHA-256 hash chain.
  - Core kernel (`src/dsm/core/`) is frozen since March 2026.
  - Public API surface: `DarylAgent` (SDK facade), `DSMReadRelay` (read/query layer).
  - Design principle: immutable core, extensible upper layers.

- **Unsloth** (unslothai/unsloth): High-performance LLM training/RL/export engine.
  - Core is Apache 2.0, some components (Studio UI) are AGPL-3.0.
  - Hot path (kernels, attention, gradient checkpointing) is performance-critical.
  - No officially documented plugin/callback API confirmed at time of writing.

Both systems are actively maintained by third parties. dsm-unsloth has no authority to modify either codebase.

---

## Decision

**dsm-unsloth is a standalone external package. It does NOT fork, patch, or modify either upstream project.**

### Architecture Pattern: External Bridge

```
┌─────────────────────────────────────────────────────────┐
│                    User Code                             │
│         (SFTTrainer, DPOTrainer, custom loops)          │
└──────────────────────┬──────────────────────────────────┘
                       │ callbacks / wrapper calls
                       ▼
┌─────────────────────────────────────────────────────────┐
│              dsm-unsloth (THIS PACKAGE)                 │
│                                                         │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────┐  │
│  │  Bridge   │  │ Tracker  │  │ Artifacts│  │ Query  │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └───┬────┘  │
│       │             │             │             │        │
│       ▼             ▼             ▼             ▼        │
│  ┌─────────────────────────────────────────────────┐    │
│  │            DSM Public API Layer                  │    │
│  │    (DarylAgent · DSMReadRelay · verify_*)        │    │
│  └──────────────────────┬──────────────────────────┘    │
└─────────────────────────┼───────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│               DSM Core (FROZEN — DO NOT TOUCH)          │
│         src/dsm/core/ · storage · models · session      │
│         hash chain · append-only · SHA-256              │
└─────────────────────────────────────────────────────────┘
```

### What this means in practice

| Aspect | Decision |
|--------|----------|
| Fork DSM? | ❌ No |
| Fork Unsloth? | ❌ No |
| Monkey-patch Unsloth internals? | ❌ No |
| Import from `dsm.core.*` directly? | ❌ No — only `dsm.agent`, `dsm.rr.relay`, `dsm.verify` |
| Modify Unsloth trainer.py, loader.py, save.py? | ❌ No |
| Ship binary model weights in DSM? | ❌ No — only metadata, hashes, and lineage |
| Run asynchronously? | ✅ Yes — DSM writes must not block the training hot path |

---

## Alternatives Considered

### A1: Fork both repos and add integration natively
- **Rejected**: Violates the frozen-core principle of DSM. Creates maintenance burden for two upstreams. License risk with Unsloth AGPL components.

### A2: MCP-only integration (like dsm-mcp for Goose)
- **Rejected for V0.1**: MCP adds latency and complexity. Training loops need sub-millisecond event capture. MCP is a good fit for V0.3 (interactive tools), not V0.1 (training loop).

### A3: Unsloth plugin system
- **Rejected**: No confirmed stable plugin API exists in Unsloth at time of writing. This may become viable in the future.

### A4: Sidecar process with message queue
- **Rejected for V0.1**: Over-engineered. A Python function call through the DSM public API is sufficient. Revisit for distributed training scenarios.

---

## Consequences

### Positive
- Zero coupling with upstream release cycles.
- No license contamination (bridge is independent, can be MIT/Apache).
- DSM core integrity is preserved.
- Unsloth performance is untouched.
- Easy to test in isolation (mock DSM, mock Unsloth).

### Negative
- Cannot access DSM internal optimizations directly.
- Must work within the public API contract (which may be less expressive than internals).
- Callback-based integration with Unsloth is hypothesis-driven — must be validated on the local clone (see ADR-003).

### Risks
- DSM public API may lack a method we need → request upstream, don't fork.
- Unsloth may not expose sufficient hooks → fall back to thin wrapper pattern.
- Version skew between daryl-dsm dependency and local DSM version → pin carefully.

---

## Validation Criteria

This ADR is validated when:
1. dsm-unsloth imports ONLY from `dsm.agent`, `dsm.rr.relay`, `dsm.verify`, `dsm.core.models` (dataclasses only).
2. dsm-unsloth contains ZERO references to `dsm.core.storage`, `dsm.core.shard_segments`, `dsm.core.session`.
3. dsm-unsloth contains ZERO monkey-patches of Unsloth modules.
4. All tests pass without modifying files in `daryl/` or `unsloth/` workspace directories.
