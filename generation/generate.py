#!/usr/bin/env python3
"""
Generates the next word according to the context using linear interpolation smoothing.
It applies an smoothing or backoff technique for OOV words.
"""
from math import isclose
from random import random
import json
from pathlib import Path
from datetime import datetime

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
CACHED_PROBS: dict[tuple[Path, int, int, int], dict] = {}


# Model
def generate(
    wts: dict[int, float],
    probs_output_dir,
    base: str = "",
    lenght: int = 10,
    output_dir=OUTPUT_DIR,
    filename: str | None = None,
    top_k: int | None = 10,
):
    """Generate a .txt containing the brand new text

    Args:
        wts: Interpolation weights keyed by n-gram order, e.g. {1: 0.2, 2: 0.8}.
        probs_output_dir: Directory containing the n-gram probability JSON files.
        base: Text to continue.
        lenght: Number of words to generate.
        output_dir: Directory for the generated text file.
        filename: Optional custom filename for the text file.
        top_k: Sample only among the top k interpolated candidates; None uses all.
    """
    new_base = adapt_base(base)

    for _ in range(lenght):
        options = get_interpolated_options(wts, new_base, probs_output_dir)
        new_base.append(get_word(options, top_k))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"generated_{timestamp}.txt"
    elif not filename.endswith(".txt"):
        filename += ".txt"

    file_path = out_path / filename
    text_to_write = " ".join(word for word in new_base if word != "<S>")

    with open(file_path, "w", encoding="utf-8") as file:
        file.write(text_to_write)

    print(f"Successfully saved text in: {file_path}")
    return new_base


def get_interpolated_options(wts, new_base, probs_output_dir):
    if not wts:
        raise ValueError("At least one n-gram weight is required")

    validated_weights = {}
    for n, weight in wts.items():
        if not isinstance(n, int) or n == 0:
            raise ValueError("N-gram orders must be positive integers")
        if not isinstance(weight, (int, float))  or weight < 0:
            raise ValueError("N-gram weights must be non-negative numbers")
        if weight:
            validated_weights[n] = float(weight)

    weight_total = sum(validated_weights.values())
    if not isclose(weight_total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("N-gram weights must sum to 1")

    options = {}
    for n, weight in validated_weights.items():
        # Cannot use more history than is currently available.
        usable_order = min(n, len(new_base) + 1)
        distribution = get_options(usable_order, get_probs(usable_order,
                                                           probs_output_dir),
                                   new_base, probs_output_dir)
        for word, probability in distribution.items():
            options[word] = options.get(word, 0.0) + weight * probability

    return options


def get_word(options, top_k: int | None = 10):
    """Sample proportionally to probabilities."""
    if top_k is not None and (not isinstance(top_k, int) or top_k < 1):
        raise ValueError("top_k must be a positive integer or None")
    if not options:
        raise ValueError("Cannot sample from an empty probability distribution")

    ranked_options = sorted(options.items(), key=lambda item: (-item[1], item[0]))
    if top_k is not None:
        ranked_options = ranked_options[:top_k]

    total = sum(probability for _, probability in ranked_options)
    if total <= 0:
        raise ValueError("Probability distribution must have positive finite mass")

    threshold = random() * total
    cumulative = 0.0
    for word, probability in ranked_options:
        cumulative += probability
        if threshold < cumulative:
            return word
    return ranked_options[-1][0]


def get_options(n, prob_dict: dict, new_base, probs_output_dir):
    """Get distribution for order n, backing off on unseen contexts."""
    if n < 1:
        while n < 0:
                context = repr(tuple(new_base[-(n - 1):]))
                context_options = prob_dict.get(context)
                if context_options is not None:
                    return context_options["tokens"]
                n += 1
                if n == 0:
                    prob_dict = get_probs(1, probs_output_dir)
                else:
                    prob_dict = get_probs(n, probs_output_dir)
    else:
        while n > 1:
            context = repr(tuple(new_base[-(n - 1):]))
            context_options = prob_dict.get(context)
            if context_options is not None:
                return context_options["tokens"]
            n -= 1
            prob_dict = get_probs(n, probs_output_dir)

    unigram_options = {}
    for token, probability in prob_dict["tokens"].items():
        unigram_options[token] = unigram_options.get(token, 0.0) + probability
    return unigram_options


def get_probs(n, probs_output_dir):
    probs_output_dir = Path(probs_output_dir).resolve()
    ngram_file = probs_output_dir / f"{n}-gram.json"
    if not ngram_file.is_file():
        raise FileNotFoundError(
            f"Missing {n}-gram file for {probs_output_dir.name} output dir."
        )
    file_stats = ngram_file.stat()
    cache_key = (
        probs_output_dir,
        n,
        file_stats.st_mtime_ns,
        file_stats.st_size,
    )
    if cache_key in CACHED_PROBS:
        return CACHED_PROBS[cache_key]

    with open(ngram_file, "r", encoding="utf-8") as file:
        result = json.load(file)
    CACHED_PROBS[cache_key] = result
    return result


def adapt_base(base):
    if base == "":
        return ["<S>"]
    return ["<S>"] + base.split()


if __name__ == "__main__":
    result = generate(
        {-1: 0.1, 2: 0.1, 3: 0.1, 4: 0.2, 5: 0.4, -2:0.1},
        r"C:\Users\santi\NoOneDrive\college\stocastic_modeling\Melisa\probabilities\output\probs",
        lenght=50,
        top_k=30
    )
    print(' '.join(result))
