import json
import tempfile
import unittest
from pathlib import Path

from generation.generate import adapt_base, get_interpolated_options, get_word
from gui.TrainingInterface import processFiles


class GuiBackendTests(unittest.TestCase):
    def test_unigram_generation_uses_correct_tokens_and_model_cache(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            first_model = Path(temporary_directory) / "first"
            second_model = Path(temporary_directory) / "second"
            first_model.mkdir()
            second_model.mkdir()
            (first_model / "1-gram.json").write_text(
                json.dumps({"tokens": {"('apple',)": 1.0}}), encoding="utf-8"
            )
            (second_model / "1-gram.json").write_text(
                json.dumps({"tokens": {"('pear',)": 1.0}}), encoding="utf-8"
            )

            first = get_interpolated_options({1: 1.0}, adapt_base(""), first_model)
            second = get_interpolated_options({1: 1.0}, adapt_base(""), second_model)

            self.assertEqual(first, {"apple": 1.0})
            self.assertEqual(second, {"pear": 1.0})
            self.assertEqual(get_word(first), "apple")

            (first_model / "1-gram.json").write_text(
                json.dumps({"tokens": {"('grapefruit',)": 1.0}}), encoding="utf-8"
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

            probs_dir = processFiles(corpora, model_dir, max_ngram=2)

            self.assertTrue((probs_dir / "1-gram.json").is_file())
            self.assertTrue((probs_dir / "2-gram.json").is_file())
            for corpus in corpora:
                self.assertTrue(
                    (model_dir / "tokenization" / corpus.stem / "train.txt").is_file()
                )
                self.assertTrue(
                    (model_dir / "count" / corpus.stem / "2-gram.json").is_file()
                )
            probabilities = get_interpolated_options(
                {1: 1.0},
                adapt_base(""),
                probs_dir,
            )
            self.assertIn("this", probabilities)


if __name__ == "__main__":
    unittest.main()
