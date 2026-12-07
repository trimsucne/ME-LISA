import json
import tempfile
import unittest
from pathlib import Path

import svg2png_py

from generation.generate import adapt_base, get_interpolated_options, get_word
from gui.TrainingInterface import processFiles
from main import evaluate_trained_model


class GuiBackendTests(unittest.TestCase):
    def test_unigram_generation_uses_correct_tokens_and_model_cache(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            first_model = Path(temporary_directory) / "first"
            second_model = Path(temporary_directory) / "second"
            first_model.mkdir()
            second_model.mkdir()
            (first_model / "1-gram.json").write_text(
                json.dumps({"tokens": {"apple": 1.0}}), encoding="utf-8"
            )
            (second_model / "1-gram.json").write_text(
                json.dumps({"tokens": {"pear": 1.0}}), encoding="utf-8"
            )

            first = get_interpolated_options({1: 1.0}, adapt_base(""), first_model)
            second = get_interpolated_options({1: 1.0}, adapt_base(""), second_model)

            self.assertEqual(first, {"apple": 1.0})
            self.assertEqual(second, {"pear": 1.0})
            self.assertEqual(get_word(first), "apple")

            (first_model / "1-gram.json").write_text(
                json.dumps({"tokens": {"grapefruit": 1.0}}), encoding="utf-8"
            )
            updated = get_interpolated_options(
                {1: 1.0}, adapt_base(""), first_model
            )
            self.assertEqual(updated, {"grapefruit": 1.0})

    def test_training_interface_builds_probability_files_for_generation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            corpora = {
                root / "first-corpus.txt",
                root / "second-corpus.txt",
            }
            for corpus in corpora:
                corpus.write_text(
                    "\n\n".join(
                        f"This is training sentence number {index}."
                        for index in range(10)
                    ),
                    encoding="utf-8",
                )
            model_dir = root / "trained-model"
            stale_counts = model_dir / "count" / "old-corpus"
            stale_counts.mkdir(parents=True)
            (stale_counts / "1-gram.json").write_text(
                json.dumps({"tokens": {"stale": 100}, "count": 100}),
                encoding="utf-8",
            )

            training_result = processFiles(corpora, model_dir, model_orders=(2, 4))
            probs_dir = training_result["probabilities_dir"]

            self.assertFalse((model_dir / "evaluation").exists())
            self.assertNotIn("metrics", training_result)
            self.assertEqual(training_result["weights"], {2: 0.5, 4: 0.5})
            for order in (2, 4):
                self.assertTrue((probs_dir / f"{order}-gram.json").is_file())
            for order in (1, 3, 5):
                self.assertFalse((probs_dir / f"{order}-gram.json").exists())
            for corpus in corpora:
                self.assertTrue(
                    (model_dir / "tokenization" / corpus.stem / "train.txt").is_file()
                )
                for order in (2, 4):
                    self.assertTrue(
                        (model_dir / "count" / corpus.stem / f"{order}-gram.json").is_file()
                    )
            probabilities = get_interpolated_options(
                {4: 1.0},
                adapt_base("This is training"),
                probs_dir,
            )
            self.assertIn("sentence", probabilities)
            bigram_probabilities = get_interpolated_options(
                {2: 1.0},
                adapt_base("This"),
                probs_dir,
            )
            self.assertIn("is", bigram_probabilities)
            evaluation_result = evaluate_trained_model(training_result)
            self.assertTrue(evaluation_result["metrics"]["train"])
            svg = evaluation_result["reports"]["train"][2].read_text(
                encoding="utf-8"
            )
            png = svg2png_py.svg_to_png(
                svg,
                svg2png_py.FontDatabase.system(),
            )
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
