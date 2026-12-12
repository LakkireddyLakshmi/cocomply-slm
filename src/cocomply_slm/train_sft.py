"""LoRA supervised fine-tuning for Qwen2.5-0.5B-Instruct."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from cocomply_slm.constants import MODEL_ID
from cocomply_slm.telemetry import PeakRss


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    rows = [row for row in rows if row["kind"] in {"factual", "refusal"}]
    if not rows:
        raise ValueError(f"No SFT examples in {path}")
    return [
        {"prompt": row["prompt"], "completion": row["completion"], "kind": row["kind"]}
        for row in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--output", type=Path, default=Path("outputs/sft"))
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--max-examples", type=int, default=0, help="0 trains on all examples")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument(
        "--no-gradient-checkpointing", action="store_true",
        help="Disable checkpointing to trade more RAM for faster training",
    )
    args = parser.parse_args()
    if args.max_examples < 0 or args.max_length < 128:
        parser.error("--max-examples must be nonnegative and --max-length at least 128")
    if not torch.cuda.is_available():
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True)
    model.config.use_cache = False
    examples = load_jsonl(args.train)
    if args.max_examples:
        refusal = [row for row in examples if row["kind"] == "refusal"]
        factual = [row for row in examples if row["kind"] == "factual"]
        examples = (factual[:max(0, args.max_examples - len(refusal))] + refusal)[:args.max_examples]
    examples = [{key: row[key] for key in ("prompt", "completion")} for row in examples]

    training_args = SFTConfig(
        output_dir=str(args.output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        weight_decay=0.01,
        warmup_ratio=0.05,
        max_length=args.max_length,
        completion_only_loss=True,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        gradient_checkpointing_kwargs=(
            None if args.no_gradient_checkpointing else {"use_reentrant": False}
        ),
        logging_steps=5,
        save_strategy="epoch",
        report_to="none",
        dataloader_num_workers=0,
        fp16=False,
        bf16=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=Dataset.from_list(examples),
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with PeakRss() as memory:
        result = trainer.train()
    elapsed = time.perf_counter() - started
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    metrics = {
        "stage": "sft",
        "model_id": args.model,
        "examples": len(trainer.train_dataset),
        "epochs": args.epochs,
        "max_length": args.max_length,
        "lora_rank": 8,
        "lora_alpha": 16,
        "learning_rate": 1e-4,
        "batch_size": 1,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": training_args.gradient_checkpointing,
        "elapsed_seconds": elapsed,
        "train_loss": result.training_loss,
        "peak_process_rss_mb": round(memory.peak / (1024 * 1024), 1),
        "cuda": torch.cuda.is_available(),
        "peak_cuda_memory_mb": (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            if torch.cuda.is_available() else None
        ),
    }
    (args.output / "run_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
