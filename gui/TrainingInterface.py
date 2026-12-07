from pathlib import Path

from main import run_pipeline

DEFAULT_OUT_DIR = Path(__file__).parent.parent / "output"
DEFAULT_INP_DIR = Path(__file__).parent.parent / "default_input"


def processFiles(files: set[Path], saveFile: Path, ngram_orders):
    saveFile = Path(saveFile)
    return run_pipeline(
        corpus_paths=files,
        ngram_orders=ngram_orders,
        token_output_dir=saveFile / "tokenization",
        count_output_dir=saveFile / "count",
        probability_output_dir=saveFile / "probabilities",
    )
    