# ADR-006: V0.3 Runtime Validation Results

**Status**: Accepted
**Date**: 2025-04-10
**Context**: V0.3-alpha/beta validation phase

## Summary

V0.3 validates that dsm-unsloth works out-of-the-box with standard HF Trainer and TRL SFTTrainer, with no patches, no forks, and negligible overhead.

## Hypotheses Tested

| ID | Hypothesis | Result |
|----|-----------|--------|
| H1 | HF TrainerCallback works on SFTTrainer | ✅ Confirmed |
| H2 | Thin wrapper viable as fallback | ✅ Confirmed |
| H3 | Artifact-only tracking works | ✅ Confirmed |

## Phase A: HF Trainer (Pure HuggingFace)

- **Model**: GPT-2 tiny (1 layer, 64 dim, 118K params)
- **Steps**: 64
- **Callback sequence**: begin → on_log×11 → on_evaluate×2 → on_save×1 → end
- **DSM entries**: 15 (run + epochs + evals + artifacts)
- **Overhead**: 1.7%

### Surprises Found and Fixed

1. `on_log` receives eval metrics → added filter (skip if `eval_loss` is numeric)
2. `on_log` receives training summary → added filter (skip if keys ⊆ summary set)
3. After fix: 8 training metrics recorded out of 11 total on_log calls

## Phase B: TRL SFTTrainer (trl 1.0.0)

- **Model**: GPT-2 tiny (same config)
- **Steps**: 32
- **Callback sequence**: identical to Phase A
- **TRL-specific metrics**: entropy, num_tokens, mean_token_accuracy (additional to HF)

### Key Finding

TRL 1.0.0 enriches `on_log` with custom metrics. These are correctly recorded by DSMCallback without any code change.

| Metric Source | Phase A (HF) | Phase B (TRL) |
|--------------|-------------|---------------|
| loss | ✅ | ✅ |
| grad_norm | ✅ | ✅ |
| learning_rate | ✅ | ✅ |
| entropy | — | ✅ (TRL) |
| num_tokens | — | ✅ (TRL) |
| mean_token_accuracy | — | ✅ (TRL) |

## Pre-Release Checks

| Check | Result |
|-------|--------|
| Clean install (no forbidden imports) | ✅ |
| Real user path (14-step flow) | ✅ |
| Failure resilience (broken/null backend) | ✅ |
| Overhead repeated (5 runs) | ✅ avg -9.7% (noise) |
| Version compatibility (transformers 5.5.3, trl 1.0.0) | ✅ 224 tests |

## Decision

- **DSMCallback works identically on HF Trainer and TRL SFTTrainer**
- **No adaptation required between Phase A and Phase B**
- **Overhead is negligible (~0–2%)**
- **Training never crashes due to DSM failures**

## Impact on Architecture

No changes to the architecture were required. The V0.1/V0.2 design was correct:
- External bridge pattern validated
- DSMBackendProtocol abstraction validated
- Callback-first integration strategy validated

## Validation Criteria (from ADR-003)

All criteria met:

- [x] Callback is invoked in expected order
- [x] Hooks receive expected data shapes (logs, state, control)
- [x] No silent errors in DSM integration
- [x] DSM does not slow down training visibly
- [x] Compatible with HF Trainer + TRL SFTTrainer
