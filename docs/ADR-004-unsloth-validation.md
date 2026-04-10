# ADR-004: Unsloth Integration Strategy — Validated

**Status:** Accepted
**Date:** 2026-04-10
**Supersedes:** ADR-003 (hypothesis → validated)
**Auditor:** DSM × Unsloth integration audit on local clone

---

## Context

ADR-003 proposed three hypotheses (H1/H2/H3) for integrating dsm-unsloth with Unsloth's training runtime. This ADR documents the results of a hands-on audit of the Unsloth repository (`unslothai/unsloth`, cloned locally at `~/DsmUnsloth/unsloth/`) to validate or reject each hypothesis.

## Audit Scope

- **Repository:** `unslothai/unsloth` (83 Python files in `unsloth/`)
- **Files analyzed:** `trainer.py`, `save.py`, `rl.py`, `rl_replacements.py`, `models/loader.py`, `dataprep/`, `studio/`, `tests/utils/hf_utils.py`
- **Date:** 2026-04-10

---

## Findings

### H1: HF/TRL TrainerCallback — ✅ VALIDATED

**Verdict: CONFIRMED — Primary integration path.**

**Evidence:**

1. **`UnslothTrainer` inherits from `trl.SFTTrainer`** (trainer.py:214)
   ```python
   class UnslothTrainer(SFTTrainer):
       def create_optimizer(self):
           ...
   ```
   Since `SFTTrainer` inherits from `transformers.Trainer`, it natively supports `TrainerCallback`.

2. **Unsloth's own Studio uses `TrainerCallback`** (studio/backend/core/training/trainer.py)
   - Line 250: `from transformers import TrainerCallback`
   - Line 254: `class _ProgressCallback(TrainerCallback):`
   - Line 255: `def on_log(self, args, state, control, logs=None, **kwargs):`
   - Line 291: `def on_epoch_end(self, args, state, control, **kwargs):`
   - Line 2812: `self.trainer.add_callback(self._create_progress_callback())`

3. **Unsloth's own tests use `TrainerCallback`** (tests/utils/hf_utils.py)
   ```python
   from transformers.trainer_callback import TrainerCallback, TrainerControl, TrainerState
   class PeftWeightCallback(TrainerCallback):
       def on_log(self, args, state, control, logs, **kwargs):
           print(f"DEBUG::CALLBACK::on_log::{state.log_history}")
       def on_train_begin(self, args, state, control, **kwargs):
   ```

4. **RL trainer accesses `callback_handler.callbacks` directly** (models/rl.py:389)
   ```python
   for cb in self.callback_handler.callbacks:
       if type(cb).__name__ == 'WandbCallback':
           cb._initialized = False
   ```
   This proves Unsloth's internal code already treats the callback list as a stable interface.

**Conclusion for H1:**
- `TrainerCallback` is a **first-class, proven integration surface** in Unsloth.
- Unsloth itself uses it in Studio and tests.
- We can add our own `DSMCallback(TrainerCallback)` without patching Unsloth.
- Available hooks: `on_train_begin`, `on_train_end`, `on_epoch_begin`, `on_epoch_end`, `on_log`, `on_save`, `on_evaluate`.

---

### H2: Wrapper Non-Invasif — ✅ VALIDATED (as fallback)

**Verdict: CONFIRMED — Secondary path if H1 needs augmentation.**

**Evidence:**

1. **`unsloth_train(trainer, *args, **kwargs)`** is a thin wrapper (trainer.py:108-120)
   - For `transformers > 4.45.2`: delegates directly to `trainer.train()`
   - For older versions: uses `_unsloth_train` from `unsloth_zoo`

2. **`_patch_trl_trainer()`** monkey-patches TRL trainers (trainer.py:593-621)
   - Patches `__init__` of all TRL trainers for backwards compatibility
   - Patches `SFTTrainer.__init__` for auto-packing/padding-free
   - Called at import time via `_patch_trl_trainer()` in `__init__.py`

3. **`PatchFastRL`** wraps RL trainers (models/rl.py:1981-1988)
   - Patches `prepare_for_training_mode`, `unwrap_model`, `prediction_step`

**Conclusion for H2:**
- A thin wrapper around `trainer.train()` is viable.
- We can intercept before/after training without patching Unsloth internals.
- Recommended pattern:
  ```python
  # User code — no Unsloth modification needed
  from dsm_unsloth.integrations import DSMCallback
  from unsloth import FastLanguageModel

  trainer = SFTTrainer(
      model=model,
      args=training_args,
      callbacks=[DSMCallback(backend=my_dsm_backend)],  # ← inject here
      ...
  )
  trainer.train()
  ```

---

### H3: Artifact-Only Tracking — ✅ VALIDATED (always available)

**Verdict: CONFIRMED — Lowest-effort baseline.**

**Evidence:**

1. **`unsloth_save_model()`** — main save function (save.py:245)
   - Signature: `unsloth_save_model(model, tokenizer, save_directory, save_method="lora", ...)`
   - `save_method`: `"lora"`, `"merged_16bit"`, `"merged_4bit"`

2. **`save_to_gguf()`** — GGUF export (save.py:1085)
   - Converts to GGUF format for llama.cpp deployment

3. **`unsloth_save_pretrained_merged()`** — merged save (save.py:1371)
4. **`unsloth_save_pretrained_gguf()`** — GGUF pretrained (save.py:1849)
5. **`unsloth_push_to_hub_merged()`** — push merged to HF Hub (save.py:1413)
6. **`push_to_ollama()`** — push to Ollama (save.py:1828)

7. **`patch_saving_functions(model, vision=False)`** — patches model save (save.py:3178)
   - Replaces `save_pretrained` with Unsloth-optimized version
   - This is the hook point for artifact tracking

**Conclusion for H3:**
- All save/export functions are public Python functions.
- We can wrap them at the user-code level (no Unsloth modification needed).
- Pattern:
  ```python
  from dsm_unsloth.integrations import track_save

  # Wrap Unsloth's save — track artifact metadata in DSM
  track_save(
      unsloth_save_model,
      model=model,
      tokenizer=tokenizer,
      save_directory="./output",
      run_id=my_run_id,
      backend=my_dsm_backend,
  )
  ```

---

### Bonus: Data Recipes

**Evidence from `unsloth/dataprep/`:**

1. **`RawTextDataLoader`** (dataprep/raw_text.py:37) — loads and chunks raw text
   - `load_from_file()`, `load_from_files()`, `chunk_text()`, `smart_chunk_text()`
   - `create_causal_dataset()` — converts chunks to causal LM format

2. **`TextPreprocessor`** (dataprep/raw_text.py:244) — text cleaning utilities

3. **`SyntheticDataKit`** (dataprep/synthetic.py:158) — synthetic data generation
   - `from_pretrained()`, `chunk_data()`, `prepare_qa_generation()`
   - Uses vLLM for generation

**Conclusion:**
- Data preparation is a standalone concern (no callbacks needed).
- We can track dataset preparation as a `DatasetRecipe` event in DSM.
- Simple: wrap the data prep call and log the result.

---

## Decision

### Primary Strategy: H1 — TrainerCallback

The `TrainerCallback` interface from `transformers` is the **primary, recommended integration path** for dsm-unsloth.

**Reasons:**
1. Unsloth's `UnslothTrainer(SFTTrainer)` inherits it natively.
2. Unsloth's own Studio and tests use it extensively.
3. Zero modification of Unsloth code required.
4. Stable HF API — unlikely to break.
5. Rich hook surface: `on_train_begin/end`, `on_epoch_begin/end`, `on_log`, `on_save`, `on_evaluate`.

### Secondary Strategy: H2 — Thin Wrapper

For cases where TrainerCallback is insufficient (e.g., custom training loops), a thin wrapper around `trainer.train()` is viable as a fallback.

### Tertiary Strategy: H3 — Artifact Tracking

Always available as a baseline — wrap save/export functions at the user-code level.

---

## Implementation Plan (V0.2)

```
dsm_unsloth/integrations/
├── __init__.py
├── dsm_callback.py          # DSMCallback(TrainerCallback) — PRIMARY
├── save_tracker.py           # track_save() wrapper — TERTIARY
└── data_recipe_tracker.py    # wrap data prep — BONUS
```

### DSMCallback (H1) — Proposed Interface

```python
from transformers import TrainerCallback, TrainerState, TrainerControl, TrainingArguments

class DSMCallback(TrainerCallback):
    """HF TrainerCallback that logs training events to DSM.

    Usage:
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            callbacks=[DSMCallback(backend=my_backend, config=my_config)],
        )
        trainer.train()
    """

    def __init__(self, backend: DSMBackendProtocol, config: UnslothDSMConfig):
        self._bridge = UnslothDSMBridge(backend=backend, config=config)
        self._tracker = TrainingTracker(backend=backend, config=config)
        self._run_id: Optional[str] = None

    def on_train_begin(self, args, state, control, **kwargs):
        self._bridge.start()
        run = self._tracker.create_run(
            model_name=getattr(args, "_frozen_or_model_name", "unknown"),
            task_type="sft",
            config_hash=...,  # from args serialization
            dataset_hash=...,  # from train_dataset if available
        )
        self._run_id = run.run_id

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and self._run_id:
            epoch = getattr(state, "epoch", None)
            self._tracker.record_epoch(self._run_id, epoch=int(epoch or 0), metrics=logs)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics and self._run_id:
            self._tracker.record_eval(self._run_id, eval_name="evaluation", metrics=metrics)

    def on_save(self, args, state, control, **kwargs):
        # Track checkpoint saves as artifacts
        ...

    def on_train_end(self, args, state, control, **kwargs):
        if self._run_id:
            self._tracker.complete_run(self._run_id)
        self._bridge.stop()
```

---

## Risks and Mitigations

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| HF changes TrainerCallback API | Low (stable since 2020) | Pin `transformers` version in deps |
| Unsloth patches override callbacks | Very Low (only patches `__init__`, not callbacks) | Test with each Unsloth version |
| `on_log` not called for all metrics | Medium (depends on logging_steps) | Set `logging_steps=1` in docs |
| RL trainers (GRPO, DPO) have different flow | Medium | Audit RL-specific hooks separately |

---

## Validation Criteria (all met)

- [x] H1 confirmed: `UnslothTrainer(SFTTrainer)` + `TrainerCallback` used by Unsloth itself
- [x] H2 confirmed: `unsloth_train()` is a thin wrappable function
- [x] H3 confirmed: save/export functions are public Python callables
- [x] No Unsloth modification needed for any strategy
- [x] Studio (AGPL) and core (Apache 2.0) separation confirmed — our integration touches only Apache 2.0 core

---

## Conclusion

**ADR-003 hypotheses are all validated.**

The recommended integration path is **H1 (TrainerCallback)** with H3 (save wrapping) as the artifact tracking complement. This means dsm-unsloth can integrate with Unsloth **entirely at the user-code level**, without any patches, forks, or modifications to either Unsloth or DSM.

The next step is V0.2 implementation of `DSMCallback(TrainerCallback)` + `DarylAgentAdapter` + end-to-end tests with real Unsloth training.
