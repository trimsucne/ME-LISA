#!/usr/bin/env python3
"""
Process counts per-model count output files to get the models probabilites
It applies an smoothing or backoff technique for OOV words (TODO).
"""

import json
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

def get_probabilities(n, count_output_dir, output_dir=OUTPUT_DIR):
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")

    count_output_dir = Path(count_output_dir)
    corpus_dirs = sorted((path for path in count_output_dir.iterdir() if path.is_dir()),
                         key=lambda path: path.name.lower())
    if not corpus_dirs:
        raise FileNotFoundError(f"No corpus count directories found in {count_output_dir}")

    counts = {}
    for corpus_dir in corpus_dirs:
        count_file = corpus_dir / f"{n}-gram.json"
        if not count_file.is_file():
            raise FileNotFoundError(f"Missing {n}-gram counts for {corpus_dir.name}")

        with open(count_file, "r", encoding="utf-8") as file:
            corpus_counts = json.load(file)
        for ngram_key, count in corpus_counts.items():
            counts[ngram_key] = counts.get(ngram_key, 0) + count


    output_file = None
    return output_file

