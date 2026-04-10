# ADR-003: Unsloth Integration Strategy — Hypothesis-Driven

| Field | Value |
|-------|-------|
| **Status** | Proposed (hypothesis — requires validation) |
| **Date** | 2026-04-10 |
| **Deciders** | DSM × Unsloth integration team |
| **Scope** | dsm-unsloth V0.1 |
| **Related** | ADR-001 (Architecture), ADR-002 (DSM Boundary) |

---

## Context

Unsloth is a high-performance LLM training framework built on top of HuggingFace Transformers and TRL. Its public README and repo structure highlight:

- **Training**: SFT, DPO, PPO, GRPO via TRL trainers
- **RL**: Reinforcement learning pipelines
- **Data Recipes**: Dataset preparation and transformation
- **Observability**: Live training metrics (W&B, TensorBoard)
- **Export**: GGUF, sharded, Ollama formats
- **Studio UI**: Web interface (AGPL-3.0 licensed)

### What we know for certain
- Unsloth uses HuggingFace `Trainer` / `SFTTrainer` under the hood (confirmed by public docs and repo structure).
- HuggingFace `Trainer` exposes `CallbackHandler` with well-documented hooks: `on_train_begin`, `on_epoch_end`, `on_log`, `on_save`, `on_train_end`, etc.
- Unsloth's own export pipeline writes to disk via standard paths.

### What we do NOT know for certain
- Whether Unsloth wraps, extends, or replaces the standard HF callback system.
- Whether Unsloth's custom kernels or gradient checkpointing interfere with callback timing.
- Whether there is an Unsloth-specific plugin/hook API not documented in the public README.
- The exact internal module paths (e.g., `unsloth/models/trainer.py`) — these have not been audited on the local clone yet.

### ⚠️ CRITICAL NOTE

**This ADR is hypothesis-driven. The integration strategy described below MUST be validated by auditing the local clone at `~/DsmUnsloth/unsloth/` before any implementation code is written.**

---

## Decision (HYPOTHESIS)

### Strategy: HF/TRL Callback Pattern (primary) + Thin Wrapper (fallback)

```
┌───────────────────────────────────────────────────┐
│  Unsloth Training Loop                             │
│  (SFTTrainer / DPOTrainer / custom loop)           │
│                                                   │
│  ┌─────────────────────────────────────────────┐  │
│  │  HF Trainer CallbackHandler                  │  │
│  │  on_train_begin → DSM: register_training_run │  │
│  │  on_epoch_end    → DSM: record_epoch          │  │
│  │  on_log          → DSM: log_metric            │  │
│  │  on_save         → DSM: register_export       │  │
│  │  on_train_end    → DSM: complete_run          │  │
│  └─────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────┘
         │
         │ (if HF callbacks are intercepted or insufficient)
         ▼
┌───────────────────────────────────────────────────┐
│  FALLBACK: Thin Wrapper                            │
│  user_code.train() → bridge.wrap_training_loop()  │
│  bridge captures events at known control points    │
│  bridge calls DSM via public API                   │
└───────────────────────────────────────────────────┘
```

### Hypothesis H1: HF Callbacks Work Through Unsloth

**Statement**: Unsloth's `FastLanguageModel` + `SFTTrainer` pipeline preserves the standard HuggingFace callback system. A custom `TrainerCallback` subclass will receive all training events without modification.

**Validation steps** (to perform on local clone):
1. Locate Unsloth's trainer integration: search for `SFTTrainer`, `Trainer`, `CallbackHandler` in `unsloth/`
2. Check if Unsloth wraps or overrides `TrainerCallback`
3. Verify callback execution order with a test script
4. Measure callback latency to ensure non-blocking behavior

**Acceptance criteria**: A custom callback fires at `on_train_begin`, `on_epoch_end`, `on_log`, `on_save`, and `on_train_end` with correct arguments.

### Hypothesis H2: Thin Wrapper is Non-Invasive

**Statement**: If H1 fails, a thin wrapper that wraps the training function call can capture all necessary events without modifying Unsloth internals.

**Pattern**:
```python
# User code (minimal change)
bridge = UnslothDSMBridge(config)
bridge.start()

model, tokenizer = FastLanguageModel.from_pretrained(...)
model = FastLanguageModel.for_inference(model)  # or for_training

# Instead of: trainer.train()
bridge.wrap_training(trainer.train)()  # captures events around the call

bridge.stop()
```

**Validation steps**:
1. Confirm no Unsloth internal state is affected by the wrapper
2. Measure overhead of the wrapper (target: < 1% of total training time)
3. Verify all events are captured correctly

### Hypothesis H3: Artifact Paths Are Standard and Predictable

**Statement**: Unsloth saves models to predictable paths that can be registered as artifacts without intercepting the save pipeline.

**Validation steps**:
1. Run a minimal training + save in the local clone
2. Observe output paths and file formats
3. Confirm hash-based artifact registration works with these paths

---

## What dsm-unsloth Will NOT Do to Unsloth

| Action | Status |
|--------|--------|
| Fork the Unsloth repo | ❌ Never |
| Monkey-patch `unsloth.models.trainer` | ❌ Never |
| Monkey-patch `unsloth.models.loader` | ❌ Never |
| Monkey-patch `unsloth.save` | ❌ Never |
| Modify Unsloth's gradient checkpointing | ❌ Never |
| Modify Unsloth's flash attention kernels | ❌ Never |
| Import from `unsloth.*` internals | ❌ Never (except public API) |
| Replace Unsloth's W&B / TensorBoard integration | ❌ Never — DSM is additive |

---

## License Considerations

Unsloth has a dual license structure:
- **Core (Apache 2.0)**: Training, inference, export — this is what we integrate with.
- **Studio UI (AGPL-3.0)**: Web interface — we do NOT depend on this.

dsm-unsloth will:
- Depend only on Unsloth's Apache 2.0 core functionality.
- NOT import or depend on `unsloth/studio/` or any AGPL-licensed component.
- Be licensed independently (MIT recommended).

---

## Validation Plan

Before writing ANY implementation code in dsm-unsloth:

1. [ ] Audit `~/DsmUnsloth/unsloth/` repo structure
2. [ ] Locate trainer integration code (search: SFTTrainer, Trainer, CallbackHandler)
3. [ ] Verify H1: Write a minimal callback test script
4. [ ] Verify H2: Test thin wrapper pattern
5. [ ] Verify H3: Run a minimal training + save, observe paths
6. [ ] Document findings in this ADR (update status from "Proposed" to "Accepted" or "Modified")
7. [ ] If any hypothesis is rejected, update the strategy before proceeding

---

## Consequences

### Positive
- Hypothesis-driven approach prevents premature commitment to an unvalidated strategy.
- Clear validation criteria prevent "it should work" assumptions.
- Fallback strategy ensures we don't get blocked.

### Negative
- Cannot start implementation until validation is complete.
- If both H1 and H2 fail, we need a fundamentally different approach (e.g., subprocess monitoring, log parsing).

### Risks
- Unsloth may break HF callback compatibility in a future version → version-pin.
- Thin wrapper may miss events if Unsloth uses async/multiprocessing → investigate Unsloth's parallelism model.
- Artifact paths may change between Unsloth versions → document assumptions, add path discovery logic.
