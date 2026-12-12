"""Merge a trained PEFT adapter into its open-weight base model."""

from __future__ import annotations

import argparse
from pathlib import Path

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from cocomply_slm.constants import MODEL_ID


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=Path("outputs/dpo"))
    parser.add_argument("--base-model", default=MODEL_ID)
    parser.add_argument("--output", type=Path, default=Path("outputs/merged"))
    args = parser.parse_args()
    base = AutoModelForCausalLM.from_pretrained(args.base_model, local_files_only=True)
    model = PeftModel.from_pretrained(base, str(args.adapter))
    model = model.merge_and_unload()
    model.save_pretrained(args.output, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.adapter, local_files_only=True).save_pretrained(args.output)
    print(f"Merged model saved to {args.output}")


if __name__ == "__main__":
    main()
