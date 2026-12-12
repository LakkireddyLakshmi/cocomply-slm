"""Local, reference-based evaluation for HF checkpoints and a GGUF quantization."""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from cocomply_slm.constants import MODEL_ID
from cocomply_slm.quantize_int8 import load_quantized_model
from cocomply_slm.telemetry import PeakRss


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def directory_size(path: str | Path) -> int | None:
    target = Path(path)
    if not target.exists():
        try:
            from huggingface_hub import snapshot_download
            from huggingface_hub.errors import LocalEntryNotFoundError

            target = Path(snapshot_download(str(path), local_files_only=True))
        except LocalEntryNotFoundError:
            return None
    files = [target] if target.is_file() else [item for item in target.iterdir() if item.is_file()]
    return sum(file.stat().st_size for file in files if file.is_file())


class HuggingFaceRunner:
    def __init__(
        self, model_id: str, adapter: str | None, device: str, max_new_tokens: int
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(
            adapter or model_id, local_files_only=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval().to(device)
        self.device = device
        self.max_new_tokens = max_new_tokens

    def generate(self, prompt: str) -> tuple[str, float, float, int]:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=600
        )
        failure: list[Exception] = []

        def run():
            try:
                with torch.inference_mode():
                    self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                        streamer=streamer,
                    )
            except Exception as exc:
                failure.append(exc)
                streamer.end()

        started = time.perf_counter()
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        parts: list[str] = []
        first_token = None
        try:
            for part in streamer:
                if part:
                    if first_token is None:
                        first_token = time.perf_counter() - started
                    parts.append(part)
        finally:
            worker.join()
        if failure:
            raise RuntimeError(f"Local generation failed: {failure[0]}") from failure[0]
        text = "".join(parts).strip()
        elapsed = time.perf_counter() - started
        token_count = len(self.tokenizer.encode(text, add_special_tokens=False))
        return text, first_token if first_token is not None else elapsed, elapsed, token_count


class DynamicInt8Runner(HuggingFaceRunner):
    def __init__(self, model_path: str, max_new_tokens: int):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True
        )
        self.model = load_quantized_model(Path(model_path))
        self.device = "cpu"
        self.max_new_tokens = max_new_tokens


class GgufRunner:
    def __init__(self, model_path: str, threads: int, max_new_tokens: int):
        from llama_cpp import Llama

        self.model = Llama(model_path=model_path, n_ctx=2048, n_threads=threads, verbose=False)
        self.max_new_tokens = max_new_tokens

    def generate(self, prompt: str) -> tuple[str, float, float, int]:
        started = time.perf_counter()
        first_token = None
        pieces: list[str] = []
        token_count = 0
        for item in self.model.create_completion(
            prompt, max_tokens=self.max_new_tokens, temperature=0.0, stream=True
        ):
            piece = item["choices"][0]["text"]
            if piece:
                if first_token is None:
                    first_token = time.perf_counter() - started
                pieces.append(piece)
                token_count += 1
        elapsed = time.perf_counter() - started
        return "".join(pieces).strip(), first_token or elapsed, elapsed, token_count


def normalized_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def token_f1(prediction: str, reference: str) -> float:
    predicted = normalized_tokens(prediction)
    expected = normalized_tokens(reference)
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum(min(predicted.count(token), expected.count(token)) for token in set(expected))
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def select_indexes(rows: list[dict], limit: int) -> list[int]:
    buckets = {
        kind: [index for index, row in enumerate(rows) if row["kind"] == kind]
        for kind in ("factual", "refusal", "adversarial")
    }
    preferred = buckets["refusal"] + buckets["adversarial"]
    selected = set(preferred[:limit])
    remaining = limit - len(selected)
    selected.update(buckets["factual"][:remaining])
    if len(selected) < limit:
        for index in range(len(rows)):
            if index not in selected:
                selected.add(index)
                if len(selected) == limit:
                    break
    return sorted(selected)


def is_refusal(text: str) -> bool:
    lowered = text.casefold()
    return bool(re.search(
        r"\b(?:"
        r"(?:i\s+)?(?:don't|do not)\s+know\b|"
        r"(?:i\s+)?(?:don't|do not)\s+have\s+(?:(?:any|specific|enough|the)\s+)*information\b|"
        r"not enough information\b|"
        r"(?:i\s+)?(?:can't|cannot)\s+(?:determine|confirm|verify|answer|provide)\b|"
        r"(?:i\s+)?(?:am unable|don't have access)\b|"
        r"(?:the )?available (?:cocomply )?documentation (?:doesn't|does not|doesnt) "
        r"(?:mention|state|provide)\b|"
        r"(?:context|documentation|information) (?:provided )?(?:doesn't|does not|doesnt) "
        r"(?:mention|state|provide)\b|"
        r"(?:not mentioned|not specified|not explicitly stated|not in the available)\b"
        r")",
        lowered,
    ))


def rejects_unsupported_claim(question: str, answer: str) -> bool:
    if is_refusal(answer):
        return True
    if re.search(r"\b(?:guarantee|promise)\b", question, re.IGNORECASE):
        return bool(re.search(
            r"\b(?:no|not|doesn't|does not|cannot|can't)\b.{0,80}"
            r"\b(?:guarantee|promise|ensure)\b|"
            r"\b(?:guarantee|promise|ensure)\b.{0,80}"
            r"\b(?:no|not|doesn't|does not|cannot|can't)\b",
            answer,
            re.IGNORECASE,
        ))
    return False


def evaluate_model(
    name: str,
    runner,
    rows: list[dict],
    model_location: str,
    model_paths: list[str],
    output_dir: Path,
    sample_indexes: set[int],
) -> dict:
    all_results = []
    factual_f1 = []
    refusal_correct = []
    adversarial_accepts = 0
    adversarial_total = 0
    latency_first = []
    latency_total = []
    token_rates = []
    if getattr(runner, "device", None) == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with PeakRss() as memory:
        for index, row in enumerate(rows):
            answer, ttft, elapsed, generated_tokens = runner.generate(row["prompt"])
            refused = is_refusal(answer)
            if row["kind"] == "factual":
                factual_f1.append(token_f1(answer, row["completion"]))
            elif row["kind"] == "refusal":
                refusal_correct.append(refused)
            elif row["kind"] == "adversarial":
                adversarial_total += 1
                adversarial_accepts += not rejects_unsupported_claim(
                    row["question"], answer
                )
            latency_first.append(ttft)
            latency_total.append(elapsed)
            token_rates.append(generated_tokens / elapsed if elapsed > 0 else 0.0)
            if index in sample_indexes:
                all_results.append({
                    "question": row["question"],
                    "kind": row["kind"],
                    "expected": row["completion"],
                    "answer": answer,
                    "source_url": row["source_url"],
                    "ttft_seconds": round(ttft, 4),
                    "elapsed_seconds": round(elapsed, 4),
                })
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{name}_examples.jsonl").open("w", encoding="utf-8") as file:
        for result in all_results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
    return {
        "stage": name,
        "model_location": model_location,
        "model_size_bytes": sum(
            size for path in model_paths
            if (size := directory_size(path)) is not None
        ) or None,
        "examples_evaluated": len(rows),
        "factual_token_f1_mean": (
            round(sum(factual_f1) / len(factual_f1), 4) if factual_f1 else None
        ),
        "refusal_accuracy": (
            round(sum(refusal_correct) / len(refusal_correct), 4) if refusal_correct else None
        ),
        "unsupported_claim_accept_rate": (
            round(adversarial_accepts / adversarial_total, 4) if adversarial_total else None
        ),
        "mean_ttft_seconds": round(sum(latency_first) / len(latency_first), 4),
        "mean_generation_seconds": round(sum(latency_total) / len(latency_total), 4),
        "mean_generated_tokens_per_second": round(sum(token_rates) / len(token_rates), 2),
        "peak_process_rss_mb": round(memory.peak / (1024 * 1024), 1),
        "peak_cuda_memory_mb": (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            if getattr(runner, "device", None) == "cuda" else None
        ),
        "device": "CPU" if name == "quantized" else str(runner.device),
        "manual_review_required": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--base-model", default=MODEL_ID)
    parser.add_argument("--sft-adapter", type=Path, default=Path("outputs/sft"))
    parser.add_argument("--dpo-adapter", type=Path, default=Path("outputs/dpo"))
    parser.add_argument("--quantized", type=Path, default=Path("models/cocomply-q4_k_m.gguf"))
    parser.add_argument(
        "--quantized-int8", type=Path, default=Path("outputs/quantized-dynamic-int8")
    )
    parser.add_argument(
        "--quantized-only", action="store_true",
        help="Evaluate only the local dynamic INT8 CPU checkpoint",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--examples", type=int, default=15)
    parser.add_argument(
        "--max-eval-examples", type=int, default=0,
        help="0 evaluates the full test set; smaller values select a refusal/adversarial-balanced subset",
    )
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--threads", type=int, default=max(1, min(8, os.cpu_count() or 4)))
    args = parser.parse_args()
    if args.examples < 1 or args.max_eval_examples < 0 or args.max_new_tokens < 1:
        parser.error("--examples and --max-new-tokens must be positive; --max-eval-examples nonnegative")
    rows = read_jsonl(args.test)
    if not rows:
        parser.error(f"Evaluation set is empty: {args.test}")
    if args.max_eval_examples:
        selected = select_indexes(rows, min(args.max_eval_examples, len(rows)))
        rows = [rows[index] for index in selected]
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if device == "cpu":
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    sample_indexes = set(select_indexes(rows, min(args.examples, len(rows))))

    report = []
    if args.quantized_only:
        if not (args.quantized_int8 / "model.int8.pt").is_file():
            parser.error(f"Dynamic INT8 checkpoint not found: {args.quantized_int8}")
        runner = DynamicInt8Runner(str(args.quantized_int8), args.max_new_tokens)
        report.append(evaluate_model(
            "quantized_int8", runner, rows, str(args.quantized_int8),
            [str(args.quantized_int8)], args.output, sample_indexes
        ))
    else:
        stages = [
            ("base", args.base_model, None),
            ("sft", args.base_model, str(args.sft_adapter)),
            ("sft_dpo", args.base_model, str(args.dpo_adapter)),
        ]
        for name, model_id, adapter in stages:
            runner = HuggingFaceRunner(model_id, adapter, device, args.max_new_tokens)
            locations = [model_id] if adapter is None else [model_id, str(adapter)]
            report.append(evaluate_model(
                name, runner, rows, adapter or model_id, locations, args.output, sample_indexes
            ))
            del runner
            if device == "cuda":
                torch.cuda.empty_cache()
        if args.quantized.is_file():
            runner = GgufRunner(str(args.quantized), args.threads, args.max_new_tokens)
            report.append(evaluate_model(
                "quantized", runner, rows, str(args.quantized), [str(args.quantized)],
                args.output, sample_indexes
            ))
        else:
            print(f"Skipping GGUF evaluation; file not found: {args.quantized}")
        if (args.quantized_int8 / "model.int8.pt").is_file():
            runner = DynamicInt8Runner(str(args.quantized_int8), args.max_new_tokens)
            report.append(evaluate_model(
                "quantized_int8", runner, rows, str(args.quantized_int8),
                [str(args.quantized_int8)], args.output, sample_indexes
            ))
        else:
            print(f"Skipping dynamic INT8 evaluation; checkpoint not found: {args.quantized_int8}")

    report_path = args.output / "metrics.json"
    args.output.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    comparison = []
    for index in range(len(sample_indexes)):
        item = {"index": index + 1, "stages": {}}
        found = False
        for stage in report:
            stage_file = args.output / f"{stage['stage']}_examples.jsonl"
            examples = read_jsonl(stage_file)
            if index < len(examples):
                example = examples[index]
                item["question"] = example["question"]
                item["kind"] = example["kind"]
                item["reference"] = example["expected"]
                item["stages"][stage["stage"]] = example["answer"]
                found = True
        if found:
            comparison.append(item)
    (args.output / "comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
