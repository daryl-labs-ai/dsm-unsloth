"""Basic usage example — dsm-unsloth V0.1

Demonstrates a typical fine-tuning tracking workflow:
    1. Create a backend and tracker
    2. Start a training run
    3. Record epochs, evaluations, and exports
    4. Query for equivalent runs (anti-recompute)
    5. Trace artifact lineage

This example uses the in-memory StubDSMBackend.
In production, replace with a DarylAgentAdapter (planned V0.2).
"""

from __future__ import annotations

from dsm_unsloth.backend import StubDSMBackend
from dsm_unsloth.artifacts import ArtifactRegistry
from dsm_unsloth.config import UnslothDSMConfig
from dsm_unsloth.query import TrainingQuery
from dsm_unsloth.tracker import TrainingTracker


def main() -> None:
    # --- Setup ---
    config = UnslothDSMConfig()
    backend = StubDSMBackend()
    backend.start_session(agent_id=config.dsm_agent_id, label="basic-example")

    tracker = TrainingTracker(backend=backend, config=config)
    registry = ArtifactRegistry(backend=backend)
    query = TrainingQuery(tracker=tracker, registry=registry)

    # --- 1. Check for equivalent runs (anti-recompute) ---
    print("Checking for equivalent runs...")
    existing = query.find_equivalent_runs(
        model_name="unsloth/llama-3.1-8b",
        task_type="sft",
        config_hash="sha256:my-config-hash",
        dataset_hash="sha256:my-dataset-hash",
    )

    if existing:
        print(f"  ⚠️  Found {len(existing)} equivalent run(s) — skipping!")
        for r in existing:
            print(f"      - {r.run_id}: {r.status} (started {r.started_at})")
        return

    print("  ✅ No equivalent runs found — proceeding with training.")

    # --- 2. Create a new training run ---
    run = tracker.create_run(
        model_name="unsloth/llama-3.1-8b",
        task_type="sft",
        config_hash="sha256:my-config-hash",
        dataset_hash="sha256:my-dataset-hash",
        tags=("baseline", "production"),
    )
    print(f"\n  Training run: {run.run_id}")
    print(f"  Model: {run.model_name}")
    print(f"  Task:  {run.task_type}")

    # --- 3. Simulate training loop ---
    print("\n  Training...")
    for epoch in range(3):
        loss = 0.8 - (epoch * 0.15)  # simulated decreasing loss
        event = tracker.record_epoch(
            run_id=run.run_id,
            epoch=epoch,
            metrics={"loss": round(loss, 4), "lr": 2e-5},
        )
        print(f"    Epoch {epoch}: loss={loss:.4f}")

    # --- 4. Evaluation ---
    print("\n  Evaluating...")
    eval_result = tracker.record_eval(
        run_id=run.run_id,
        eval_name="eval_mmlu",
        metrics={"accuracy": 0.72, "mmlu_5shot": 0.68},
    )
    print(f"    MMLU accuracy: {eval_result.metrics['accuracy']}")

    # --- 5. Export artifacts ---
    print("\n  Exporting...")
    base_artifact = registry.register(
        run_id=run.run_id,
        kind="model_weights",
        name="llama-3.1-8b-sft-full",
        file_path="/models/llama-3.1-8b-sft/full/model.safetensors",
        file_hash="sha256:full-model-hash",
        file_size_bytes=16_000_000_000,
    )

    lora_artifact = registry.register(
        run_id=run.run_id,
        kind="lora_adapter",
        name="llama-3.1-8b-sft-lora-r16",
        file_path="/models/llama-3.1-8b-sft/lora/adapter.safetensors",
        file_hash="sha256:lora-adapter-hash",
        file_size_bytes=128_000_000,
        parent_artifact_id=base_artifact.artifact_id,
        metadata={"r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]},
    )
    print(f"    Base model:  {base_artifact.name}")
    print(f"    LoRA adapter: {lora_artifact.name}")

    # --- 6. Complete run ---
    completed = tracker.complete_run(run.run_id)
    print(f"\n  Run {completed.run_id}: {completed.status}")

    # --- 7. Trace lineage ---
    print("\n  Artifact lineage:")
    lineage = registry.trace_lineage(lora_artifact.artifact_id)
    for i, art in enumerate(lineage):
        prefix = "  └─" if i == len(lineage) - 1 else "  ├─"
        print(f"{prefix} {art.name} ({art.kind})")

    # --- 8. Verify integrity ---
    integrity = registry.verify_integrity(base_artifact.artifact_id)
    print(f"\n  Integrity check: match={integrity['match']}, file_exists={integrity['file_exists']}")

    # --- 9. Query history ---
    print("\n  Run history:")
    for h in tracker.get_run_history():
        print(f"    {h.run_id}: {h.model_name} ({h.task_type}) → {h.status}")

    # --- 10. Backend stats ---
    print(f"\n  Backend entries logged: {len(backend.entries)}")
    print(f"  Session active: {backend.is_session_active()}")


if __name__ == "__main__":
    main()
