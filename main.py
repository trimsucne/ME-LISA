#!/usr/bin/env python3
"""Orchestrate corpus tokenization and parallel n-gram counting."""

import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from tokenization.tokenizator import procesar_archivo
from count.count import run_count
from probabilities.probabilities import OUTPUT_DIR as PROBABILITY_OUTPUT_DIR
from probabilities.probabilities import get_probabilities
from generation.generate import (
    adapt_base,
    get_interpolated_options,
    get_word,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "default_input"
TOKEN_OUTPUT_DIR = PROJECT_ROOT / "tokenization" / "output"
COUNT_OUTPUT_DIR = PROJECT_ROOT / "count" / "output"
MAX_NGRAM = 5


def get_next_word_probabilities(weights, probs_output_dir, base=""):
    """Return interpolated next-word probabilities for the supplied context."""
    return get_interpolated_options(
        weights,
        adapt_base(base),
        probs_output_dir,
    )


def generate_next_word(weights, probs_output_dir, base=""):
    """Sample and return one next word plus its interpolated distribution."""
    probabilities = get_next_word_probabilities(weights, probs_output_dir, base)
    return get_word(probabilities), probabilities


def generate_text(
    weights,
    probs_output_dir,
    base="",
    word_count=10,
    top_k=10,
):
    """Generate text in memory without running corpus training."""
    if not isinstance(word_count, int) or isinstance(word_count, bool) or word_count < 0:
        raise ValueError("word_count must be a non-negative integer")

    generated = adapt_base(base)
    for _ in range(word_count):
        probabilities = get_interpolated_options(
            weights,
            generated,
            probs_output_dir,
        )
        generated.append(get_word(probabilities, top_k))
    return " ".join(word for word in generated if word != "S")


def run_pipeline(
    corpus_paths=None,
    max_ngram=MAX_NGRAM,
    max_workers=None,
    token_output_dir=TOKEN_OUTPUT_DIR,
    count_output_dir=COUNT_OUTPUT_DIR,
    probability_output_dir=PROBABILITY_OUTPUT_DIR,
    ngram_orders=None,
):
    if ngram_orders is None:
        if not isinstance(max_ngram, int) or isinstance(max_ngram, bool) or max_ngram < 1:
            raise ValueError("max_ngram must be a positive integer")
        selected_orders = tuple(range(1, max_ngram + 1))
    else:
        selected_orders = tuple(ngram_orders)
        if not selected_orders:
            raise ValueError("At least one n-gram order must be selected")
        if any(
            not isinstance(order, int) or isinstance(order, bool) or order < 1
            for order in selected_orders
        ):
            raise ValueError("N-gram orders must be positive integers")
        if len(set(selected_orders)) != len(selected_orders):
            raise ValueError("N-gram orders must not contain duplicates")
        max_ngram = max(selected_orders)

    if corpus_paths is None:
        corpus_paths = sorted(
            DEFAULT_INPUT_DIR.glob("*.txt"),
            key=lambda path: path.name.lower(),
        )
    else:
        corpus_paths = [Path(path) for path in corpus_paths]
    if not corpus_paths:
        raise ValueError("No input .txt files found")

    token_output_dir = Path(token_output_dir)
    count_output_dir = Path(count_output_dir)
    probability_output_dir = Path(probability_output_dir)

    names = [path.stem for path in corpus_paths]
    if len(names) != len(set(names)):
        raise ValueError("Input files must have unique names without extensions")

    orders = [n for n in range(-max_ngram, max_ngram + 1) if n != 0]

    worker_count = max_workers or min(
        os.cpu_count() or 1,
        max(len(corpus_paths), len(orders)),
    )
    pending = {}
    completed_counts = {order: 0 for order in orders}

    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        for corpus_path in corpus_paths:
            future = executor.submit(
                procesar_archivo,
                corpus_path,
                token_output_dir,
            )
            pending[future] = ("tokenize", corpus_path, None)

        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                task_type, corpus_path, ngram_order = pending.pop(future)
                future.result()

                if task_type == "tokenize":
                    train_file = token_output_dir / corpus_path.stem / "train.txt"
                    print(f"Tokenized {corpus_path.name}")
                    for order in orders:
                        count_future = executor.submit(
                            run_count,
                            order,
                            train_file,
                            count_output_dir,
                        )
                        pending[count_future] = ("count", corpus_path, order)
                elif task_type == "count":
                    print(f"Counted {ngram_order}-gram for {corpus_path.name}")
                    completed_counts[ngram_order] += 1
                    if completed_counts[ngram_order] == len(corpus_paths):
                        probabilities_future = executor.submit(get_probabilities,
                                                               ngram_order,
                                                               count_output_dir,
                                                               probability_output_dir)
                        pending[probabilities_future] = ("probabilities", None,
                                                         ngram_order)
                else:
                    print(f"Obtained probabilities for {ngram_order}-gram")

    return probability_output_dir / "probs"

if __name__ == "__main__":
    run_pipeline()
