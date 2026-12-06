#!/usr/bin/env python3
"""
Generates the next word according to the context using linear interpolation smoothing.
It applies an smoothing or backoff technique for OOV words (TODO).
"""
from random import random
import json
from pathlib import Path
from datetime import datetime

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
CACHED_PROBS: dict = {}

def generate(
    wts: dict[int, float],
    probs_output_dir,
    base: str = "",
    lenght: int = 10,
    output_dir=OUTPUT_DIR,
    filename: str | None = None,
):
    """Generate a .txt containing the brand new text

    Args:
        wts : Weight for each n-gram about to be used in format dict[int, float].
              For example {1:0.2, 2:0.8}.
        probs_output_dir : Path leading to the probability files.
        base : Base text to lengthen.
        lenght: Number of words about to generate.
        output_dir: Where to leave the generated .txt.
        filename: Optional custom filename for the .txt file.
    """
    new_base = adapt_base(base)

    for _ in range(lenght):
        n = choose_gram(wts)

        base_size = len(new_base)
        # Debemos asegurarnos de que hay suficiente contexto para usar n
        while base_size < n - 1:
            n -= 1
        prob_dict: dict = get_probs(n, probs_output_dir)

        options = get_options(n, prob_dict, new_base, probs_output_dir)

        new_word = get_word(options)

        new_base.append(new_word)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"generated_{timestamp}.txt"
    elif not filename.endswith(".txt"):
        filename += ".txt"

    file_path = out_path / filename

    text_to_write = " ".join(word for word in new_base if word != "S")

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(text_to_write)

    print(f"Texto guardado exitosamente en: {file_path}")
    return new_base


def get_word(options):
    u = random()
    acum = 0
    for word, prob in options.items():
        acum += prob
        if acum >= u:
            return word


def get_options(n, prob_dict: dict, new_base, probs_output_dir):
    context = repr(tuple(new_base[len(new_base) - (n - 1) :]))
    options = prob_dict.get(context, None)

    while options is None:
        if n == 1:
            return prob_dict["tokens"]
        n -= 1
        prob_dict = get_probs(n, probs_output_dir)
        context = repr(tuple(new_base[len(new_base) - (n - 1) :]))
        options = prob_dict.get(context, None)

    return options["tokens"]


def get_probs(n, probs_output_dir):
    if n in CACHED_PROBS.keys():
        return CACHED_PROBS[n]

    probs_output_dir = Path(probs_output_dir)

    ngram_file = probs_output_dir / f"{n}-gram.json"
    if not ngram_file.is_file():
        raise FileNotFoundError(
            f"Missing {n}-gram file for {probs_output_dir.name} output dir."
        )

    with open(ngram_file, "r", encoding="utf-8") as file:
        result = json.load(file)
        CACHED_PROBS[n] = result
        return result


def choose_gram(wts):
    u = random()
    acum = 0
    for ngram, prob in wts.items():
        acum += prob
        if acum >= u:
            return ngram


def adapt_base(base):
    if base == "":
        return ["S"]
    return ["S"] + base.split()


if __name__ == "__main__":
    result = generate(
        {3: 1},
        r"C:\Users\santi\NoOneDrive\college\stocastic_modeling\Melisa\probabilities\output\probs",
        lenght=1000
    )
