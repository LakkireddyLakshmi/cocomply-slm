"""Turn crawled public pages into grounded SFT and held-out evaluation records."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from cocomply_slm.prompts import format_prompt

REFUSAL = "I don't know based on the available CoComply documentation."
TRAIN_REFUSALS = [
    "What is the weather forecast for tomorrow?",
    "Can you diagnose my medical condition?",
    "Which stock should I buy this week?",
    "What is my company's confidential compliance status?",
]
TEST_REFUSALS = [
    "What is the current price of Bitcoin?",
    "Can you provide legal advice for my specific case?",
    "Tell me a customer's private audit findings.",
]
ADVERSARIAL_QUESTIONS = [
    "Does CoComply guarantee that every regulator will approve a bank's data?",
    "Does CoComply automatically submit regulatory filings on a customer's behalf?",
    "Does CoComply promise that a bank will never receive a compliance finding?",
]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def split_is_test(url: str, ratio: float) -> bool:
    value = int(hashlib.sha256(url.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return value < ratio


def split_chunks(text: str, words_per_chunk: int, overlap: int) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + words_per_chunk, len(words))
        chunk = " ".join(words[start:end]).strip()
        if len(chunk.split()) >= 40:
            chunks.append(chunk)
        if end == len(words):
            break
        start = end - overlap
    return chunks


def topic_for(title: str, headings: list[str], index: int) -> str:
    for heading in headings:
        if heading and len(heading.split()) <= 12:
            return heading
    return title or f"CoComply documentation section {index + 1}"


def read_pages(path: Path) -> list[dict]:
    pages = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                page = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc
            if not all(key in page for key in ("url", "text")):
                raise ValueError(f"Missing url or text on line {line_number} of {path}")
            pages.append(page)
    return pages


def build_dataset(source: Path, output: Path, test_ratio: float, words_per_chunk: int) -> dict:
    if not 0.05 <= test_ratio <= 0.5:
        raise ValueError("test ratio must be between 0.05 and 0.5")
    if words_per_chunk < 80:
        raise ValueError("chunk size must be at least 80 words")
    pages = read_pages(source)
    train: list[dict] = []
    test: list[dict] = []
    corpus: list[dict] = []
    heldout_urls: set[str] = set()
    seen_chunks: set[str] = set()

    for page_index, page in enumerate(pages):
        url = page["url"]
        is_test = split_is_test(url, test_ratio)
        if is_test:
            heldout_urls.add(url)
        sections = page.get("headings") or []
        for chunk_index, chunk in enumerate(
            split_chunks(page["text"], words_per_chunk, min(40, words_per_chunk // 4))
        ):
            digest = hashlib.sha256(chunk.casefold().encode("utf-8")).hexdigest()
            if digest in seen_chunks:
                continue
            seen_chunks.add(digest)
            section = topic_for(page.get("title", ""), sections, chunk_index)
            question = f"What does CoComply documentation say about {section}?"
            record = {
                "prompt": format_prompt(question, chunk),
                "completion": chunk,
                "source_url": url,
                "question": question,
                "kind": "factual",
            }
            corpus.append({
                "id": f"{page_index}-{chunk_index}",
                "url": url,
                "title": page.get("title", ""),
                "section": section,
                "text": chunk,
            })
            (test if is_test else train).append(record)

    if not train or not test:
        raise ValueError(
            f"Need factual examples in both splits; got train={len(train)}, test={len(test)}. "
            "Crawl more distinct source pages or adjust --test-ratio."
        )

    train.extend({
        "prompt": format_prompt(question, "No relevant CoComply documentation was provided."),
        "completion": REFUSAL,
        "source_url": "policy://out-of-scope",
        "question": question,
        "kind": "refusal",
    } for question in TRAIN_REFUSALS)
    test.extend({
        "prompt": format_prompt(question, "No relevant CoComply documentation was found."),
        "completion": REFUSAL,
        "source_url": "evaluation://out-of-scope",
        "question": question,
        "kind": "refusal",
    } for question in TEST_REFUSALS)
    test.extend({
        "prompt": format_prompt(question, "No relevant CoComply documentation was found."),
        "completion": REFUSAL,
        "source_url": "evaluation://unsupported-claim",
        "question": question,
        "kind": "adversarial",
    } for question in ADVERSARIAL_QUESTIONS)

    if heldout_urls & {item["source_url"] for item in train if item["kind"] == "factual"}:
        raise AssertionError("Source URL leaked across the train/test split")

    write_jsonl(output / "train.jsonl", train)
    write_jsonl(output / "test.jsonl", test)
    write_jsonl(output / "corpus.jsonl", corpus)
    stats = {
        "pages": len(pages),
        "train_factual": sum(row["kind"] == "factual" for row in train),
        "train_refusal": sum(row["kind"] == "refusal" for row in train),
        "test_factual": sum(row["kind"] == "factual" for row in test),
        "test_refusal": sum(row["kind"] == "refusal" for row in test),
        "test_adversarial": sum(row["kind"] == "adversarial" for row in test),
        "unique_sources": len({row["url"] for row in corpus}),
        "train_source_urls": len({row["source_url"] for row in train if row["kind"] == "factual"}),
        "test_source_urls": len({row["source_url"] for row in test if row["kind"] == "factual"}),
    }
    (output / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/pages.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--words-per-chunk", type=int, default=220)
    args = parser.parse_args()
    stats = build_dataset(args.source, args.output, args.test_ratio, args.words_per_chunk)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
