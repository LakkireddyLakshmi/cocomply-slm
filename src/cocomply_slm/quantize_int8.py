"""Create a locally loadable dynamic INT8 CPU checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


CHECKPOINT_NAME = "model.int8.pt"


def quantize_model(model):
    return torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    ).eval()


def load_quantized_model(path: Path):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_config(config).eval()
    model = quantize_model(model)
    state = torch.load(
        path / CHECKPOINT_NAME, map_location="cpu", weights_only=True
    )
    model.load_state_dict(state)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("outputs/merged-dpo-full"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/quantized-dynamic-int8")
    )
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error(f"Merged model directory not found: {args.model}")
    if args.output.resolve() == args.model.resolve():
        parser.error("Output directory must differ from the source model directory")

    args.output.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    quantized = quantize_model(model)

    checkpoint = args.output / CHECKPOINT_NAME
    temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
    try:
        torch.save(quantized.state_dict(), temporary)
        temporary.replace(checkpoint)
    finally:
        if temporary.exists():
            temporary.unlink()
    quantized.config.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    if quantized.generation_config is not None:
        quantized.generation_config.save_pretrained(args.output)

    metadata = {
        "format": "PyTorch dynamic INT8",
        "method": "torch.ao.quantization.quantize_dynamic",
        "source_model": str(args.model),
        "checkpoint": CHECKPOINT_NAME,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "quantized_linear_modules": sum(
            isinstance(module, torch.ao.nn.quantized.dynamic.Linear)
            for module in quantized.modules()
        ),
    }
    (args.output / "quantization.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
