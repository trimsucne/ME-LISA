import csv
import json
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest.mock import patch

from evaluation.metrics import (
    append_interpolated_metrics,
    collect_probabilities,
    evaluate_corpora,
    fit_weights,
    load_models,
    write_reports,
)
from generation.generate import (
    get_interpolated_options,
    get_options,
    get_sampling_distribution,
    get_word_sample,
)
from count.count import count_ngram
from main import (
    evaluate_trained_model,
    generate_text_with_details,
    train_and_evaluate,
    train_models,
)


class EvaluationTests(unittest.TestCase):
    def test_collect_probabilities_uses_context_and_unigram_backoff(self):
        models = {
            1: {"tokens": {"a": 0.6, "b": 0.4}},
            2: {
                "('<S>',)": {"tokens": {"a": 1.0}},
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

        options = get_options(1, distribution, ["<S>"], "unused")

        self.assertEqual(options, {"word": 0.6, "other": 0.4})

    def test_skipgram_count_and_generation_use_configured_skip_distance(self):
        with tempfile.TemporaryDirectory() as temporary:
            corpus = Path(temporary) / "train.txt"
            corpus.write_text("a b c d\n", encoding="utf-8")
            counts = count_ngram(-1, corpus)

            self.assertEqual(counts[("<S>",)]["tokens"], {"b": 1})
            self.assertEqual(counts[("a",)]["tokens"], {"c": 1})
            self.assertEqual(counts[("b",)]["tokens"], {"d": 1})

            probabilities_dir = Path(temporary) / "probs"
            probabilities_dir.mkdir()
            (probabilities_dir / "-1-gram.json").write_text(
                json.dumps({
                    "('<S>',)": {"tokens": {"b": 1.0}},
                    "('a',)": {"tokens": {"c": 1.0}},
                }),
                encoding="utf-8",
            )
            options = get_interpolated_options(
                {-1: 1.0},
                ["<S>", "a"],
                probabilities_dir,
            )
            self.assertEqual(options, {"b": 1.0})

    def test_skipgram_validation_scores_context_at_configured_distance(self):
        models = {
            -1: {
                "('<S>',)": {"tokens": {"b": 1.0}},
                "('a',)": {"tokens": {"c": 1.0}},
            },
        }

        columns = collect_probabilities(["a", "b", "c"], models)

        self.assertEqual(list(columns[-1]), [0.0, 1.0, 1.0])

    def test_skipgram_two_intervening_tokens_aligns_in_count_and_generation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            corpus = root / "train.txt"
            corpus.write_text("a b c d\n", encoding="utf-8")
            counts = count_ngram(-2, corpus)
            self.assertEqual(counts[("a",)]["tokens"], {"d": 1})

            probabilities_dir = root / "probs"
            probabilities_dir.mkdir()
            (probabilities_dir / "-2-gram.json").write_text(
                json.dumps({"('a',)": {"tokens": {"d": 1.0}}}),
                encoding="utf-8",
            )
            options = get_interpolated_options(
                {-2: 1.0},
                ["<S>", "a", "b", "c"],
                probabilities_dir,
            )
            validation = collect_probabilities(
                ["a", "b", "c", "d"],
                {
                    -2: {
                        "('<S>',)": {"tokens": {"c": 1.0}},
                        "('a',)": {"tokens": {"d": 1.0}},
                    },
                },
            )

        self.assertEqual(options, {"d": 1.0})
        self.assertEqual(list(validation[-2]), [0.0, 0.0, 1.0, 1.0])

    def test_top_k_distribution_is_normalized_and_sampling_uses_it(self):
        options = {"low": 0.1, "mid": 0.3, "high": 0.6}
        distribution = get_sampling_distribution(options, top_k=2)

        self.assertEqual(set(distribution), {"high", "mid"})
        self.assertAlmostEqual(sum(distribution.values()), 1.0)
        self.assertAlmostEqual(distribution["high"], 0.6 / 0.9)
        with patch("generation.generate.random", return_value=0.8):
            word, sample = get_word_sample(options, top_k=2)
        self.assertEqual(word, "mid")
        self.assertEqual(sample, 0.8)
        with patch("generation.generate.random", return_value=0.5):
            word, _ = get_word_sample(options, top_k=2)
        self.assertEqual(word, "high")

    def test_full_generation_returns_rng_draw_for_last_word(self):
        with tempfile.TemporaryDirectory() as temporary:
            probabilities_dir = Path(temporary)
            (probabilities_dir / "1-gram.json").write_text(
                json.dumps({"tokens": {"a": 0.6, "b": 0.3, "c": 0.1}}),
                encoding="utf-8",
            )
            with patch(
                "generation.generate.random",
                side_effect=[0.1, 0.9],
            ):
                text, sample, distribution, last_word = generate_text_with_details(
                    {1: 1.0},
                    probabilities_dir,
                    word_count=2,
                    top_k=2,
                )

        self.assertEqual(text, "a b")
        self.assertEqual(last_word, "b")
        self.assertEqual(sample, 0.9)
        self.assertAlmostEqual(sum(distribution.values()), 1.0)

    def test_skipgram_uses_selected_ngram_fallback_when_context_is_missing(self):
        models = {
            -1: {},
            1: {"tokens": {"a": 0.25, "b": 0.75}},
        }

        columns = collect_probabilities(["a", "b"], models)

        self.assertEqual(list(columns[-1]), [0.25, 0.75])

        with tempfile.TemporaryDirectory() as temporary:
            probabilities_dir = Path(temporary)
            (probabilities_dir / "-1-gram.json").write_text("{}", encoding="utf-8")
            (probabilities_dir / "1-gram.json").write_text(
                json.dumps({"tokens": {"a": 0.25, "b": 0.75}}),
                encoding="utf-8",
            )
            options = get_interpolated_options(
                {-1: 0.5, 1: 0.5},
                ["<S>"],
                probabilities_dir,
            )

        self.assertEqual(options, {"a": 0.25, "b": 0.75})

    def test_generation_does_not_backoff_through_unselected_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            probabilities_dir = Path(temporary)
            (probabilities_dir / "1-gram.json").write_text(
                json.dumps({"tokens": {"unselected": 1.0}}),
                encoding="utf-8",
            )
            (probabilities_dir / "2-gram.json").write_text(
                json.dumps({"('different',)": {"tokens": {"word": 1.0}}}),
                encoding="utf-8",
            )

            options = get_interpolated_options(
                {2: 1.0},
                ["<S>"],
                probabilities_dir,
            )

            self.assertEqual(options, {})

    def test_load_models_accepts_sparse_ngram_and_skipgram_orders(self):
        with tempfile.TemporaryDirectory() as temporary:
            probabilities_dir = Path(temporary)
            (probabilities_dir / "2-gram.json").write_text(
                json.dumps({"('a',)": {"tokens": {"b": 1.0}}}),
                encoding="utf-8",
            )
            (probabilities_dir / "-1-gram.json").write_text(
                json.dumps({"('a',)": {"tokens": {"b": 1.0}}}),
                encoding="utf-8",
            )

            models = load_models(probabilities_dir, model_orders=(-1, 2))

            self.assertEqual(set(models), {-1, 2})

    def test_training_and_evaluation_run_as_separate_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            corpus = root / "sample.txt"
            corpus.write_text(
                "\n\n".join(
                    f"this is sentence number {index} for training."
                    for index in range(30)
                ),
                encoding="utf-8",
            )
            output_dir = root / "model"
            stale_corpus = output_dir / "tokenization" / "old-corpus"
            stale_corpus.mkdir(parents=True)
            for split in ("train", "val", "test"):
                (stale_corpus / f"{split}.txt").write_text(
                    "stale corpus data\n",
                    encoding="utf-8",
                )

            training_result = train_models(
                [corpus],
                output_dir,
                model_orders=(-1, 2),
                max_workers=2,
            )

            self.assertFalse((output_dir / "evaluation").exists())
            self.assertEqual(training_result["weights"], {-1: 0.5, 2: 0.5})
            self.assertNotIn("metrics", training_result)
            result = evaluate_trained_model(training_result)

            for rows in result["metrics"].values():
                self.assertEqual(
                    {row["corpus"] for row in rows},
                    {"sample"},
                )
            self.assertEqual(set(result["weights"]), {-1, 2})
            self.assertTrue(
                (output_dir / "count" / "sample" / "-1-gram.json").is_file()
            )
            self.assertTrue(
                (output_dir / "count" / "sample" / "2-gram.json").is_file()
            )
            self.assertFalse(
                (output_dir / "count" / "sample" / "1-gram.json").exists()
            )
            self.assertEqual(
                set(result["metrics"]),
                {"train", "validation", "test"},
            )
            for split in ("train", "validation", "test"):
                self.assertTrue(result["reports"][split][1].is_file())
                self.assertIn(
                    "interpolated",
                    {row["model"] for row in result["metrics"][split]},
                )

    def test_training_uses_uniform_weights_when_validation_is_empty(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            corpus = root / "short.txt"
            corpus.write_text(
                "This is the first sentence.\nThis is the second sentence.\n",
                encoding="utf-8",
            )

            result = train_and_evaluate(
                [corpus],
                root / "model",
                model_orders=(1,),
                max_workers=1,
            )

            self.assertEqual(result["weights"], {1: 1.0})
            self.assertEqual(result["weights_source"], "uniform")
            self.assertTrue(result["metrics"]["train"])
            self.assertEqual(result["metrics"]["validation"], [])
            validation_chart = result["reports"]["validation"][2]
            self.assertTrue(validation_chart.is_file())
            self.assertIn(
                "No evaluation data available",
                validation_chart.read_text(encoding="utf-8"),
            )

    def test_validation_scoring_and_reports_include_interpolation(self):
        models = {
            1: {"tokens": {"a": 1.0}},
            2: {"('<S>',)": {"tokens": {"a": 1.0}}},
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
