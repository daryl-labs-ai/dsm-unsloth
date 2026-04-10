# dsm-unsloth

**Provable experiment memory for Unsloth and HF training pipelines.**

Track training runs, metrics, evals, and artifact lineage in a hash-chained append-only memory — without patching Unsloth, without modifying DSM core, and with negligible overhead.

## 10-Second Usage

```python
from dsm_unsloth.integrations import DSMCallback
from trl import SFTTrainer, SFTConfig

trainer = SFTTrainer(
    model=model,
    args=SFTConfig(output_dir="./output", num_train_epochs=1, max_length=512),
    train_dataset=dataset,
    callbacks=[DSMCallback.from_config(model_name="llama-3.1-8b", task_type="sft")],
)

trainer.train()
# → Training provenance automatically recorded in DSM
```

That's it. One line of code. No patch, no fork, no config file.

## Why

| Problem | Solution |
|---------|----------|
| Training runs are forgotten after completion | Every run, metric, eval, and export is recorded with hash-chained provenance |
| "Did I already train this model with these params?" | Anti-recompute: `query.find_equivalent_runs(config_hash=...)` |
| Artifacts end up in unnamed checkpoints | Artifact registry tracks lineage: which run produced which file |
| Experiment tracking tools add heavy dependencies | Zero required dependencies — works without DSM or Unsloth installed |

## What It Does

- **Track runs** — model name, task type, config hash, dataset hash, status
- **Record metrics** — loss, learning rate, custom metrics per epoch/step
- **Record evals** — eval results with named benchmarks
- **Register artifacts** — exported models, LoRA adapters, GGUF files (metadata + hash only — never stores binary weights)
- **Query history** — find equivalent runs, trace artifact lineage, get best run
- **Verify integrity** — hash-chain verification across all recorded events

## What It Does NOT Do

- ❌ Does not accelerate training
- ❌ Does not replace experiment tracking tools (W&B, MLflow)
- ❌ Does not store model weights or large binaries
- ❌ Does not patch Unsloth internals
- ❌ Does not modify DSM core

## Architecture

```
Trainer Events (HF / TRL / Unsloth)
         │
    DSMCallback          ← 1 line of user code
         │
    TrainingTracker      ← run lifecycle + event recording
         │
    UnslothDSMBridge     ← session management
         │
    DSMBackendProtocol   ← pluggable backend
         │
    ┌────┴─────┐
 StubDSM     DarylAgent    ← your choice
 (testing)   Adapter       ← real DSM
```

## Installation

```bash
pip install dsm-unsloth
```

No required dependencies. Optional:

```bash
# For real DSM integration
pip install "dsm-unsloth[dsm]"

# For Unsloth runtime
pip install "dsm-unsloth[unsloth]"

# For development
pip install "dsm-unsloth[all]"
```

## Compatibility

| Component | Tested Versions |
|-----------|----------------|
| Python | 3.10+ |
| transformers | 4.50 – 5.5 |
| trl | 0.12 – 1.0 |
| Unsloth | Via TrainerCallback (no direct dependency) |
| DSM (daryl-dsm) | 0.9.0+ (optional) |

## Overhead

Measured on CPU with tiny models (32–64 steps):

| Setup | Overhead |
|-------|----------|
| HF Trainer | **~1.7%** |
| TRL SFTTrainer | **~0%** (within noise) |

DSMCallback adds zero measurable overhead to GPU training workloads.

## Quickstart

See [`examples/quickstart.py`](examples/quickstart.py) for a minimal working example.

## Design Principles

1. **DSM core is immutable** — never patch, never fork
2. **Unsloth hot path is untouchable** — integrate via public APIs only
3. **All integration is external** — separate package, zero coupling
4. **Logging is non-blocking** — DSM failures never crash training
5. **Artifacts are referenced, not stored** — metadata + hash, not binary
6. **Lineage is first-class** — every artifact knows its parent run

## Project Structure

```
src/dsm_unsloth/
├── schemas.py       # ML domain contracts (TrainingRun, MetricEvent, etc.)
├── config.py        # Immutable configuration
├── backend.py       # DSMBackendProtocol + StubDSMBackend
├── tracker.py       # Training run lifecycle
├── bridge.py        # DSM session management
├── adapter.py       # DarylAgentAdapter (real DSM)
├── artifacts.py     # Artifact registry + lineage
├── query.py         # History queries + anti-recompute
├── exceptions.py    # Domain errors
└── integrations/
    └── dsm_callback.py  # HF/TRL TrainerCallback
```

## Roadmap

- [x] **v0.1** — Architecture, schemas, tracker, bridge, artifact registry, query layer
- [x] **v0.2** — DSMCallback, DarylAgentAdapter, end-to-end integration
- [x] **v0.3** — Runtime validation (HF + TRL), pre-release checks
- [ ] **v0.4** — MCP tools, async logging, suggest_next_run
- [ ] **v0.5** — DatasetRecipe lineage, multi-run comparison dashboard

## Disclaimer

`dsm-unsloth` is an independent integration package published by
daryl-labs-ai. It is part of the DSM / Daryl ecosystem.

This project is **not affiliated with, endorsed by, or sponsored by
Unsloth AI, Hugging Face, or the `transformers` / `trl` projects**.

"Unsloth", "Hugging Face", and related marks are the property of their
respective owners. Their use in this project is strictly nominative —
to describe the systems this library interoperates with — and does not
imply any partnership or endorsement.

This software is provided "as is", without warranty of any kind. See
the LICENSE file for full terms.

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.
