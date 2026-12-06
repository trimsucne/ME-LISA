from tokenization.tokenizator import procesar_combinado
from pathlib import Path

DEFAULT_OUT_DIR = Path(__file__).parent.parent / "output"
DEFAULT_INP_DIR = Path(__file__).parent.parent / "default_input"

def processFiles(files: set[Path], saveFile: Path):
    procesar_combinado(files, saveFile.parent, saveFile.name)
    