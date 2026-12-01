"""Consolidate pure production source files (src/*.py) into NOTEBOOKLM_FULL_SOURCE.txt."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
OUTPUT_FILE = ROOT_DIR / "NOTEBOOKLM_FULL_SOURCE.txt"

# Explicit deterministic order for clean NotebookLM reading
PRODUCTION_FILES = [
    "src/__init__.py",
    "src/models.py",
    "src/info_extractor.py",
    "src/sentiment_lexicon.py",
    "src/sentiment_analyzer.py",
    "src/pipeline.py",
    "src/evaluator.py",
    "src/cli.py",
]


def build_source_bundle() -> tuple[Path, int, int]:
    """Bundle all pure production Python files into a single UTF-8 text file."""
    sections: list[str] = [
        "================================================================================",
        "PROJECT: NLP Mission 2 — Rule-Based Information Extraction & Sentiment Analysis",
        "NOTE: Pure production source code only (with 2-tier comments). No tests included.",
        "================================================================================\n",
    ]

    total_lines = 0
    file_count = 0

    for rel_path in PRODUCTION_FILES:
        file_path = ROOT_DIR / rel_path
        if not file_path.exists():
            continue
        content = file_path.read_text(encoding="utf-8")
        line_count = len(content.splitlines())
        total_lines += line_count
        file_count += 1
        sections.append(
            f"\n{'#' * 80}\n"
            f"# FILE: {rel_path} ({line_count} lines)\n"
            f"{'#' * 80}\n\n"
            f"{content.rstrip()}\n"
        )

    OUTPUT_FILE.write_text("\n".join(sections), encoding="utf-8")
    return OUTPUT_FILE, file_count, total_lines


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out_path, file_count, total_lines = build_source_bundle()
    print(f"Built {out_path} ({file_count} production files, {total_lines} lines)")


if __name__ == "__main__":
    main()
