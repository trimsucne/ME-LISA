#!/usr/bin/env python3
"""Tune n-gram interpolation weights on validation subsets and report metrics."""

import argparse
import json
import sys
from array import array
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.metrics import (
    append_interpolated_metrics,
    evaluate_corpora,
    fit_weights,
    load_models,
    write_reports,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "tokenization" / "output"
DEFAULT_PROBABILITIES_DIR = PROJECT_ROOT / "probabilities" / "output" / "probs"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def run_validation(corpus_dir=DEFAULT_CORPUS_DIR,
                   probabilities_dir=DEFAULT_PROBABILITIES_DIR,
                   output_dir=DEFAULT_OUTPUT_DIR):
    models = load_models(probabilities_dir)
    rows, columns_by_corpus = evaluate_corpora(corpus_dir, models, split="val")

    combined = {order: array("d") for order in models}
    for columns in columns_by_corpus.values():
        for order in models:
            combined[order].extend(columns[order])
    weights = fit_weights(combined)
    append_interpolated_metrics(rows, columns_by_corpus, weights)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = output_dir / "validation_weights.json"
    with weights_path.open("w", encoding="utf-8") as file:
        json.dump({str(order): weight for order, weight in weights.items()},
                  file, ensure_ascii=False, indent=2)
    report_paths = write_reports(
        rows, output_dir, "validation", "Perplejidad sobre validación"
    )
    return weights, report_paths


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Tune n-gram weights using validation corpus subsets."
    )
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--probabilities-dir", type=Path,
                        default=DEFAULT_PROBABILITIES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    weights, reports = run_validation(
        args.corpus_dir, args.probabilities_dir, args.output_dir
    )
    print("Pesos optimizados:", json.dumps(weights, ensure_ascii=False))
    for report in reports:
        print(f"Reporte generado: {report}")


if __name__ == "__main__":
    main()
