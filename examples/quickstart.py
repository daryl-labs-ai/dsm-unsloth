"""
dsm-unsloth Quickstart
======================
Minimal example: track a fine-tuning run in DSM via TrainerCallback.

Requirements:
    pip install dsm-unsloth transformers trl torch datasets

Usage:
    python quickstart.py
"""

from transformers import AutoConfig, AutoModelForCausalLM
from trl import SFTTrainer, SFTConfig
from datasets import Dataset as HFDataset
from dsm_unsloth.integrations import DSMCallback

# 1. Prepare a tiny dataset
dataset = HFDataset.from_list([
    {"text": f"This is training sample {i}. " * 5}
    for i in range(32)
])

# 2. Create a tiny model (CPU-friendly)
config = AutoConfig.from_pretrained(
    "gpt2",
    vocab_size=50257,
    n_positions=64,
    n_embd=64,
    n_layer=1,
    n_head=2,
)
model = AutoModelForCausalLM.from_config(config)

# 3. Create SFTTrainer with DSMCallback
trainer = SFTTrainer(
    model=model,
    args=SFTConfig(
        output_dir="./quickstart_output",
        num_train_epochs=1,
        per_device_train_batch_size=4,
        logging_steps=4,
        max_steps=16,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        use_cpu=True,
        max_length=64,
    ),
    train_dataset=dataset,
    callbacks=[DSMCallback.from_config(
        model_name="gpt2-tiny",
        task_type="sft",
    )],
)

# 4. Train — metrics are automatically recorded in DSM
trainer.train()

# 5. Done. Check your DSM data directory for the training provenance.
print("Training complete. Provenance recorded in DSM.")
