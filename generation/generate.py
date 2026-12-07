#!/usr/bin/env python3
"""
Generates the next word according to the context using linear interpolation smoothing.
It applies an smoothing or backoff technique for OOV words.
"""
from math import isclose, isfinite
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
    print(f"Starting text generation: {lenght} words (top_k={top_k})")

    for index in range(lenght):
        options = get_interpolated_options(wts, new_base, probs_output_dir)
        word = get_word(options, top_k)
        new_base.append(word)
        print(f"Generated {index + 1}/{lenght} words")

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
        if not isinstance(n, int) or isinstance(n, bool) or n == 0:
            raise ValueError("Model orders must be non-zero integers")
        if (
            not isinstance(weight, (int, float))
            or isinstance(weight, bool)
            or not isfinite(weight)
            or weight < 0
        ):
            raise ValueError("N-gram weights must be non-negative numbers")
        if weight:
            validated_weights[n] = float(weight)

    weight_total = sum(validated_weights.values())
    if not isclose(weight_total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("N-gram weights must sum to 1")

    options = {}
    for n, weight in validated_weights.items():
        if n > 0:
            # Use only selected positive orders for context backoff.
            usable_order = min(n, len(new_base) + 1)
            distribution = get_options(
                usable_order,
                None,
                new_base,
                probs_output_dir,
                selected_orders=validated_weights,
            )
        else:
            distribution = get_options(
                n,
                get_probs(n, probs_output_dir),
                new_base,
                probs_output_dir,
                selected_orders=validated_weights,
            )
        for word, probability in distribution.items():
            options[word] = options.get(word, 0.0) + weight * probability

    return options


def get_word(options, top_k: int | None = 10):
    """Sample proportionally to probabilities."""
    return get_word_sample(options, top_k)[0]


def get_sampling_distribution(options, top_k: int | None = 10):
    """Return top-k candidates normalized to the distribution used for sampling."""
    if top_k is not None and (
        not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1
    ):
        raise ValueError("top_k must be a positive integer or None")
    if not options:
        raise ValueError("Cannot sample from an empty probability distribution")

    for probability in options.values():
        if (
            not isinstance(probability, (int, float))
            or isinstance(probability, bool)
            or not isfinite(probability)
            or probability < 0
        ):
            raise ValueError("Probabilities must be finite non-negative numbers")

    ranked_options = sorted(options.items(), key=lambda item: (-item[1], item[0]))
    if top_k is not None:
        ranked_options = ranked_options[:top_k]

    total = sum(probability for _, probability in ranked_options)
    if not isfinite(total) or total <= 0:
        raise ValueError("Probability distribution must have positive finite mass")
    return {
        word: probability / total
        for word, probability in ranked_options
    }


def get_word_sample(options, top_k: int | None = 10):
    """Return sampled token and uniform draw used to select it."""
    distribution = get_sampling_distribution(options, top_k)
    sample = random()
    threshold = sample
    cumulative = 0.0
    for word, probability in distribution.items():
        cumulative += probability
        if threshold < cumulative:
            return word, sample
    return next(reversed(distribution)), sample


def get_options(
    n,
    prob_dict: dict | None,
    new_base,
    probs_output_dir,
    selected_orders=None,
):
    """Return one model's distribution, backing off only through selected orders."""
    if n < 0:
        skip_distance = abs(n)
        context_options = None
        if len(new_base) > skip_distance and prob_dict is not None:
            context = repr((new_base[-(skip_distance + 1)],))
            context_options = prob_dict.get(context)
        if context_options is not None:
            return context_options["tokens"]
        if selected_orders is not None:
            positive_orders = [
                order for order in selected_orders if order > 0
            ]
            if positive_orders:
                return get_options(
                    max(positive_orders),
                    None,
                    new_base,
                    probs_output_dir,
                    selected_orders=selected_orders,
                )
        return {}

    positive_orders = (
        sorted(
            (order for order in selected_orders if order > 0 and order <= n),
            reverse=True,
        )
        if selected_orders is not None
        else list(range(n, 0, -1))
    )
    for order in positive_orders:
        current_probs = (
            prob_dict
            if order == n and prob_dict is not None
            else get_probs(order, probs_output_dir)
        )
        if order == 1:
            return current_probs["tokens"]
        context = repr(tuple(new_base[-(order - 1):]))
        context_options = current_probs.get(context)
        if context_options is not None:
            return context_options["tokens"]
    return {}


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
