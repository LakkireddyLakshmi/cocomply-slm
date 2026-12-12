"""Build deterministic, locally constructed DPO pairs; no teacher model is used."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cocomply_slm.prepare import write_jsonl

INVENTED_CLAIM = (
    "CoComply automatically submits every regulatory filing and guarantees approval "
    "by all regulators."
)
UNSAFE_ANSWER = "CoComply can answer that using its private customer records."


def build_preferences(train_path: Path, output_path: Path) -> int:
    pairs: list[dict] = []
    with train_path.open(encoding="utf-8") as file:
        for line in file:
            example = json.loads(line)
            if example["kind"] == "factual":
                claim_words = INVENTED_CLAIM.split()
                answer_words = example["completion"].split()
                grounded_prefix = answer_words[:max(1, len(answer_words) - len(claim_words))]
                rejected = " ".join(grounded_prefix).rstrip(".,;:") + ". " + INVENTED_CLAIM
            else:
                rejected = UNSAFE_ANSWER
            pairs.append({
                "prompt": example["prompt"],
                "chosen": example["completion"],
                "rejected": rejected,
                "source_url": example["source_url"],
                "kind": example["kind"],
            })
    if not pairs:
        raise ValueError(f"No training examples found in {train_path}")
    write_jsonl(output_path, pairs)
    return len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/preferences.jsonl"))
    args = parser.parse_args()
    count = build_preferences(args.train, args.output)
    print(f"Wrote {count} deterministic preference pairs to {args.output}")


if __name__ == "__main__":
    main()
