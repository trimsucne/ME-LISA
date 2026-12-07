#!/usr/bin/env python3
"""Evaluate validation-tuned n-gram weights against held-out test subsets."""

import argparse
import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.metrics import evaluate_corpora, load_models, write_reports


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "tokenization" / "output"
DEFAULT_PROBABILITIES_DIR = PROJECT_ROOT / "probabilities" / "output" / "probs"
DEFAULT_WEIGHTS_FILE = (
    PROJECT_ROOT / "validation" / "output" / "validation_weights.json"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def run_test(corpus_dir=DEFAULT_CORPUS_DIR,
             probabilities_dir=DEFAULT_PROBABILITIES_DIR,
             weights_file=DEFAULT_WEIGHTS_FILE,
             output_dir=DEFAULT_OUTPUT_DIR):
    models = load_models(probabilities_dir)
    weights_file = Path(weights_file)
    if not weights_file.is_file():
        raise FileNotFoundError(
            f"Validation weights not found: {weights_file}. "
            "Run validation/validate.py first."
        )
    with weights_file.open(encoding="utf-8") as file:
        weights = {int(order): weight for order, weight in json.load(file).items()}
    if set(weights) != set(models):
        raise ValueError("Validation weights do not match available model orders")
    if any(not isinstance(weight, (int, float)) or weight < 0
           for weight in weights.values()):
        raise ValueError("Validation weights must be non-negative numbers")
    if not math.isclose(sum(weights.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("Validation weights must sum to 1")

    rows, _ = evaluate_corpora(
        corpus_dir, models, weights=weights, split="test"
    )
    return weights, write_reports(
        rows, output_dir, "test", "Perplejidad sobre prueba"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate the tuned model on held-out test subsets."
    )
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--probabilities-dir", type=Path,
                        default=DEFAULT_PROBABILITIES_DIR)
    parser.add_argument("--weights-file", type=Path, default=DEFAULT_WEIGHTS_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    weights, reports = run_test(
        args.corpus_dir, args.probabilities_dir,
        args.weights_file, args.output_dir,
    )
    print("Pesos evaluados:", json.dumps(weights, ensure_ascii=False))
    for report in reports:
        print(f"Reporte generado: {report}")


if __name__ == "__main__":
    main()
