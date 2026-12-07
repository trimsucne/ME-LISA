from pathlib import Path

from main import train_models

DEFAULT_OUT_DIR = Path(__file__).parent.parent / "output"
DEFAULT_INP_DIR = Path(__file__).parent.parent / "default_input"


def processFiles(files: set[Path], saveFile: Path, model_orders):
    saveFile = Path(saveFile)
    return train_models(files, saveFile, model_orders)
    