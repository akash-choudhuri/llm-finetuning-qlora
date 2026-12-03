"""QLoRA supervised fine-tuning for Gemma 3 and Llama 3.1 chat models.

Usage:
    python -m src.train --config configs/gemma3-4b-qlora.json
"""

import argparse
import shutil
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

from src.common import load_config
from src.model_utils import load_base_model, load_tokenizer


def to_prompt_completion(example: dict) -> dict:
    # Loss is computed only on the final assistant turn (completion), not on the system/user prompt.
    messages = example["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a causal LM with QLoRA.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--train-file", default="data/train.jsonl")
    parser.add_argument("--val-file", default="data/val.jsonl")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out_dir / "train_config.json")

    tokenizer = load_tokenizer(cfg.model_id)
    model = load_base_model(cfg)
    if cfg.load_in_4bit and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    dataset = load_dataset("json", data_files={"train": args.train_file, "validation": args.val_file})
    dataset = dataset.map(to_prompt_completion, remove_columns=["messages"])

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    sft_args = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=cfg.warmup_ratio,
        logging_steps=cfg.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        max_length=cfg.max_seq_length,
        completion_only_loss=True,
        packing=False,
        seed=cfg.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    trainer.train()

    adapter_dir = out_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(adapter_dir)
    metrics = trainer.evaluate()
    print(f"Saved LoRA adapter to {adapter_dir} | final eval_loss={metrics['eval_loss']:.4f}")


if __name__ == "__main__":
    main()
