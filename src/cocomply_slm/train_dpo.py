"""DPO preference optimization using deterministic pairs from public content."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from cocomply_slm.constants import MODEL_ID
from cocomply_slm.telemetry import PeakRss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=Path("data/processed/preferences.jsonl"))
    parser.add_argument("--base-model", default=MODEL_ID)
    parser.add_argument("--sft-adapter", type=Path, default=Path("outputs/sft"))
    parser.add_argument("--output", type=Path, default=Path("outputs/dpo"))
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-examples", type=int, default=0, help="0 trains on all pairs")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument(
        "--no-gradient-checkpointing", action="store_true",
        help="Disable checkpointing to trade more RAM for faster training",
    )
    args = parser.parse_args()
    if args.max_examples < 0 or args.max_length < 128:
        parser.error("--max-examples must be nonnegative and --max-length at least 128")
    with args.pairs.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    if args.max_examples:
        refusals = [row for row in rows if row["kind"] == "refusal"]
        factual = [row for row in rows if row["kind"] == "factual"]
        rows = (factual[:max(0, args.max_examples - len(refusals))] + refusals)[:args.max_examples]
    rows = [{key: row[key] for key in ("prompt", "chosen", "rejected")} for row in rows]
    if not rows:
        raise ValueError(f"No preference pairs in {args.pairs}")
    if not torch.cuda.is_available():
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    tokenizer = AutoTokenizer.from_pretrained(args.sft_adapter, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.base_model, local_files_only=True)
    model = PeftModel.from_pretrained(base, str(args.sft_adapter), is_trainable=True)
    model.config.use_cache = False
    training_args = DPOConfig(
        output_dir=str(args.output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=5e-6,
        beta=0.1,
        max_length=args.max_length,
        max_prompt_length=min(768, args.max_length // 2),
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
    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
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
        "stage": "dpo",
        "base_model": args.base_model,
        "initialized_from_sft_adapter": str(args.sft_adapter),
        "preference_pairs": len(rows),
        "epochs": args.epochs,
        "max_length": args.max_length,
        "learning_rate": 5e-6,
        "beta": 0.1,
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
