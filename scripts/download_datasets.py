"""Download public datasets (KNU Korean Sentiment Lexicon & NSMC) into data/."""

from __future__ import annotations

import csv
import json
import random
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

KNU_URL = (
    "https://raw.githubusercontent.com/park1200656/KnuSentiLex/master/data/SentiWord_info.json"
)
NSMC_TEST_URL = (
    "https://raw.githubusercontent.com/e9t/nsmc/master/ratings_test.txt"
)


def download_knu_lexicon(target_path: Path) -> int:
    """Download KNU Korean Sentiment Lexicon JSON file."""
    with urllib.request.urlopen(KNU_URL, timeout=30) as response:
        raw_bytes = response.read()
    target_path.write_bytes(raw_bytes)
    entries = json.loads(raw_bytes.decode("utf-8"))
    return len(entries)


def download_nsmc_balanced_sample(
    target_path: Path, sample_size: int = 500, seed: int = 42
) -> dict[str, int]:
    """Download NSMC test split and create a balanced evaluation TSV sample."""
    with urllib.request.urlopen(NSMC_TEST_URL, timeout=30) as response:
        text = response.read().decode("utf-8")

    positives: list[tuple[str, str, str]] = []
    negatives: list[tuple[str, str, str]] = []

    reader = csv.DictReader(text.splitlines(), delimiter="\t")
    for row in reader:
        doc = (row.get("document") or "").strip()
        label = (row.get("label") or "").strip()
        doc_id = (row.get("id") or "").strip()
        if len(doc) < 10 or len(doc) > 120:
            continue
        if label == "1":
            positives.append((doc_id, doc, label))
        elif label == "0":
            negatives.append((doc_id, doc, label))

    rng = random.Random(seed)
    half = sample_size // 2
    sampled = rng.sample(positives, half) + rng.sample(negatives, half)
    rng.shuffle(sampled)

    with target_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["id", "document", "label"])
        writer.writerows(sampled)

    return {"total": len(sampled), "positive": half, "negative": half}


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    knu_path = DATA_DIR / "SentiWord_info.json"
    nsmc_path = DATA_DIR / "nsmc_eval_500.tsv"

    knu_count = download_knu_lexicon(knu_path)
    nsmc_stats = download_nsmc_balanced_sample(nsmc_path, sample_size=500, seed=42)

    print(f"Downloaded KNU Lexicon: {knu_count} entries -> {knu_path}")
    print(f"Created NSMC Eval Sample: {nsmc_stats} -> {nsmc_path}")


if __name__ == "__main__":
    main()
