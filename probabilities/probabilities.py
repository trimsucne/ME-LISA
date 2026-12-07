#!/usr/bin/env python3
"""
Process counts per-model count output files to get the models probabilites
"""

import json
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

def get_total_counts(n, count_output_dir, output_dir=OUTPUT_DIR, corpus_names=None):
    count_output_dir = Path(count_output_dir)
    corpus_dirs = sorted((path for path in count_output_dir.iterdir() if path.is_dir()),
                         key=lambda path: path.name.lower())
    if corpus_names is not None:
        requested_names = set(corpus_names)
        corpus_dirs = [path for path in corpus_dirs if path.name in requested_names]
        found_names = {path.name for path in corpus_dirs}
        missing_names = requested_names - found_names
        if missing_names:
            missing = ", ".join(sorted(missing_names))
            raise FileNotFoundError(f"Missing corpus counts for: {missing}")
    if not corpus_dirs:
        raise FileNotFoundError(f"No corpus count directories found in {count_output_dir}")

    counts = {}
    for corpus_dir in corpus_dirs:
        count_file = corpus_dir / f"{n}-gram.json"
        if not count_file.is_file():
            raise FileNotFoundError(f"Missing {n}-gram counts for {corpus_dir.name}")

        with open(count_file, "r", encoding="utf-8") as file:
            corpus_counts = json.load(file)
        if n == 1:
            counts["tokens"] = counts.get("tokens", {})
            for ngram_key, count in corpus_counts["tokens"].items():
                counts["tokens"][ngram_key] = counts["tokens"].get(ngram_key, 0) + count
            counts["count"] = counts.get("count", 0) + corpus_counts["count"]
        else:
            # counts = {ngram: {tokens: {word: count}, count: num}}
            for ngram_key, sub_dict in corpus_counts.items():
                counts[ngram_key] = counts.get(ngram_key, {"tokens": {}, "count": 0})
                for word, count in sub_dict["tokens"].items():
                    counts[ngram_key]["tokens"][word] = counts[ngram_key]["tokens"].get(word, 0) + count
                counts[ngram_key]["count"] += sub_dict["count"]

    # Write JSON
    output_sub_dir = (output_dir / "counts")
    output_sub_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_sub_dir / f"{n}-gram.json"
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(counts, file, ensure_ascii=False, indent=2)
    return counts


    
def get_probabilities(n, count_output_dir, output_dir=OUTPUT_DIR, corpus_names=None):
    if not isinstance(n, int) or n == 0:
            raise ValueError("n must be a positive integer")
    probabilities = get_total_counts(
        n,
        count_output_dir,
        output_dir,
        corpus_names,
    )

    if n == 1:
        probabilities["tokens"] = {ngram: obs / probabilities["count"]
                                   for ngram, obs in probabilities["tokens"].items()}
        del probabilities["count"]
    else:
        probabilities = {ngram: {"tokens": {word: obs / sub_dict["count"]
                                 for word, obs in sub_dict["tokens"].items()}}
                                 for ngram, sub_dict in probabilities.items()}

    # Write JSON
    output_sub_dir = (output_dir / "probs")
    output_sub_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_sub_dir / f"{n}-gram.json"
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(probabilities, file, ensure_ascii=False, indent=2)
    return probabilities


if __name__ == "__main__":
    get_total_counts(-2, r"C:\Users\santi\NoOneDrive\college\stocastic_modeling\Melisa\count\output")
