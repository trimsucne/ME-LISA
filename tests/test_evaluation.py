import csv
import json
import tempfile
import unittest
from array import array
from pathlib import Path

from evaluation.metrics import (
    append_interpolated_metrics,
    collect_probabilities,
    evaluate_corpora,
    fit_weights,
    write_reports,
)
from generation.generate import get_options


class EvaluationTests(unittest.TestCase):
    def test_collect_probabilities_uses_context_and_unigram_backoff(self):
        models = {
            1: {"tokens": {"a": 0.6, "b": 0.4}},
            2: {
                "('S',)": {"tokens": {"a": 1.0}},
                "('a',)": {"tokens": {"b": 1.0}},
            },
        }

        columns = collect_probabilities(["a", "b"], models)

        self.assertEqual(list(columns[1]), [0.6, 0.4])
        self.assertEqual(list(columns[2]), [1.0, 1.0])

    def test_fit_weights_prefers_order_with_higher_likelihood(self):
        columns = {
            1: array("d", [0.2] * 20),
            2: array("d", [0.8] * 20),
        }

        weights = fit_weights(columns)

        self.assertGreater(weights[2], 0.999)
        self.assertAlmostEqual(sum(weights.values()), 1.0)

    def test_unigram_backoff_preserves_plain_token_keys(self):
        distribution = {"tokens": {"word": 0.6, "other": 0.4}}

        options = get_options(1, distribution, ["S"], "unused")

        self.assertEqual(options, {"word": 0.6, "other": 0.4})

    def test_validation_scoring_and_reports_include_interpolation(self):
        models = {
            1: {"tokens": {"a": 1.0}},
            2: {"('S',)": {"tokens": {"a": 1.0}}},
        }
        with tempfile.TemporaryDirectory() as temporary:
            corpus_dir = Path(temporary) / "corpora"
            corpus_path = corpus_dir / "sample"
            corpus_path.mkdir(parents=True)
            (corpus_path / "val.txt").write_text("<s> a </s>\n", encoding="utf-8")

            rows, columns = evaluate_corpora(corpus_dir, models)
            append_interpolated_metrics(rows, columns, {1: 0.5, 2: 0.5})
            reports = write_reports(
                rows, Path(temporary) / "reports", "validation", "Validation"
            )

            with reports[0].open(encoding="utf-8-sig", newline="") as file:
                csv_rows = list(csv.DictReader(file))
            with reports[1].open(encoding="utf-8") as file:
                json_rows = json.load(file)
            svg = reports[2].read_text(encoding="utf-8")

            self.assertEqual(len(csv_rows), 3)
            self.assertEqual(json_rows[-1]["model"], "interpolated")
            self.assertIn("<svg", svg)
            self.assertIn("Perplejidad", svg)


if __name__ == "__main__":
    unittest.main()
