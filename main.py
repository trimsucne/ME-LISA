#!/usr/bin/env python3
"""Orchestrate corpus tokenization and parallel n-gram counting."""

import json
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
    get_sampling_distribution,
    get_word_sample,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "default_input"
TOKEN_OUTPUT_DIR = PROJECT_ROOT / "tokenization" / "output"
COUNT_OUTPUT_DIR = PROJECT_ROOT / "count" / "output"
MAX_NGRAM = 5


def get_next_word_probabilities(weights, probs_output_dir, base=""):
    """Return interpolated next-word probabilities for the supplied context."""
    probabilities = get_interpolated_options(
        weights,
        adapt_base(base),
        probs_output_dir,
    )
    if not probabilities:
        raise ValueError(
            "Selected models cannot predict from this context. "
            "Select a unigram model or provide more seed text."
        )
    return probabilities


def generate_next_word(weights, probs_output_dir, base="", top_k=10):
    """Sample and return one next word plus its interpolated distribution."""
    print(f"Generating one next word (top_k={top_k})")
    probabilities = get_next_word_probabilities(weights, probs_output_dir, base)
    sampling_distribution = get_sampling_distribution(probabilities, top_k)
    word, sample = get_word_sample(probabilities, top_k)
    print(f"Generated one word (random draw={sample:.6f})")
    return word, sampling_distribution, sample


def generate_text_with_details(
    weights,
    probs_output_dir,
    base="",
    word_count=10,
    top_k=10,
):
    """Generate text and return final draw, candidate distribution, and word."""
    if not isinstance(word_count, int) or isinstance(word_count, bool) or word_count < 0:
        raise ValueError("word_count must be a non-negative integer")

    print(f"Generating {word_count} words (top_k={top_k})")
    generated = adapt_base(base)
    last_sample = None
    last_distribution = {}
    last_word = None
    for word_index in range(word_count):
        base_text = " ".join(word for word in generated if word != "<S>")
        probabilities = get_next_word_probabilities(
            weights,
            probs_output_dir,
            base_text,
        )
        last_distribution = get_sampling_distribution(probabilities, top_k)
        last_word, last_sample = get_word_sample(probabilities, top_k)
        generated.append(last_word)
        print(
            f"Generated {word_index + 1}/{word_count} "
            f"(random draw={last_sample:.6f})"
        )
    text = " ".join(word for word in generated if word != "<S>")
    if last_word is not None and last_sample is not None:
        print(
            f"Generation complete (last random draw={last_sample:.6f})"
        )
    else:
        print("Generation complete: no words requested")
    return text, last_sample, last_distribution, last_word


def generate_text(
    weights,
    probs_output_dir,
    base="",
    word_count=10,
    top_k=10,
):
    """Generate text in memory without running corpus training."""
    return generate_text_with_details(
        weights,
        probs_output_dir,
        base,
        word_count,
        top_k,
    )[0]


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
            raise ValueError("At least one model order must be selected")
        if any(
            not isinstance(order, int) or isinstance(order, bool) or order == 0
            for order in selected_orders
        ):
            raise ValueError("Model orders must be non-zero integers")
        if len(set(selected_orders)) != len(selected_orders):
            raise ValueError("Model orders must not contain duplicates")
        max_ngram = max(abs(order) for order in selected_orders)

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

    orders = sorted(selected_orders)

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
                                                               probability_output_dir,
                                                               names)
                        pending[probabilities_future] = ("probabilities", None,
                                                         ngram_order)
                else:
                    print(f"Obtained probabilities for {ngram_order}-gram")

    return probability_output_dir / "probs"


def train_models(
    corpus_paths,
    output_dir,
    model_orders,
    max_workers=None,
):
    """Train selected model probabilities without running any evaluation."""
    if corpus_paths is None:
        corpus_paths = tuple(
            sorted(DEFAULT_INPUT_DIR.glob("*.txt"), key=lambda path: path.name.lower())
        )
    else:
        corpus_paths = tuple(Path(path) for path in corpus_paths)
    corpus_names = tuple(path.stem for path in corpus_paths)

    output_dir = Path(output_dir)
    token_output_dir = output_dir / "tokenization"
    count_output_dir = output_dir / "count"
    probability_output_dir = output_dir / "probabilities"
    model_orders = tuple(model_orders)
    if not model_orders:
        raise ValueError("At least one model order must be selected")
    if len(set(model_orders)) != len(model_orders):
        raise ValueError("Model orders must not contain duplicates")
    model_orders = tuple(sorted(model_orders))

    probs_dir = run_pipeline(
        corpus_paths=corpus_paths,
        max_workers=max_workers,
        token_output_dir=token_output_dir,
        count_output_dir=count_output_dir,
        probability_output_dir=probability_output_dir,
        ngram_orders=model_orders,
    )
    return {
        "output_dir": output_dir,
        "token_output_dir": token_output_dir,
        "probabilities_dir": probs_dir,
        "corpus_names": corpus_names,
        "model_orders": model_orders,
        "weights": {order: 1.0 / len(model_orders) for order in model_orders},
        "weights_source": "uniform",
    }


def evaluate_trained_model(training_result):
    """Fit validation weights and score an already-trained model on each split."""
    from array import array

    from evaluation.metrics import (
        append_interpolated_metrics,
        evaluate_corpora,
        fit_weights,
        load_models,
        write_reports,
    )

    output_dir = Path(training_result["output_dir"])
    token_output_dir = Path(training_result["token_output_dir"])
    probs_dir = Path(training_result["probabilities_dir"])
    model_orders = tuple(training_result["model_orders"])
    corpus_names = training_result["corpus_names"]
    evaluation_output_dir = output_dir / "evaluation"
    print(
        "Starting evaluation for corpora: "
        + ", ".join(corpus_names)
    )
    models = load_models(probs_dir, model_orders)

    print("Fitting interpolation weights on validation data")
    _, validation_columns = evaluate_corpora(
        token_output_dir,
        models,
        split="val",
        allow_empty=True,
        corpus_names=corpus_names,
    )
    if validation_columns:
        combined_columns = {order: array("d") for order in model_orders}
        for columns in validation_columns.values():
            for order in model_orders:
                combined_columns[order].extend(columns[order])
        weights = fit_weights(combined_columns)
        weights_source = "validation"
    else:
        weights = {order: 1.0 / len(model_orders) for order in model_orders}
        weights_source = "uniform"
    print(f"Fitted weights ({weights_source}): {weights}")

    print("Scoring training split")
    train_rows, _ = evaluate_corpora(
        token_output_dir,
        models,
        weights=weights,
        split="train",
        allow_empty=True,
        corpus_names=corpus_names,
    )
    print("Scoring validation split")
    validation_rows, validation_columns = evaluate_corpora(
        token_output_dir,
        models,
        split="val",
        allow_empty=True,
        corpus_names=corpus_names,
    )
    if validation_columns:
        append_interpolated_metrics(validation_rows, validation_columns, weights)
    print("Scoring test split")
    test_rows, _ = evaluate_corpora(
        token_output_dir,
        models,
        weights=weights,
        split="test",
        allow_empty=True,
        corpus_names=corpus_names,
    )

    evaluation_output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = evaluation_output_dir / "validation_weights.json"
    with weights_path.open("w", encoding="utf-8") as file:
        json.dump({str(order): weight for order, weight in weights.items()},
                  file, ensure_ascii=False, indent=2)

    metrics = {
        "train": train_rows,
        "validation": validation_rows,
        "test": test_rows,
    }
    reports = {
        split: write_reports(
            rows,
            evaluation_output_dir,
            split,
            f"Perplejidad sobre {split}",
        )
        for split, rows in metrics.items()
    }
    print(f"Evaluation complete. Reports saved to {evaluation_output_dir}")
    result = dict(training_result)
    result.update({
        "probabilities_dir": probs_dir,
        "model_orders": model_orders,
        "weights": weights,
        "weights_source": weights_source,
        "metrics": metrics,
        "reports": reports,
        "evaluation_dir": evaluation_output_dir,
    })
    return result


def train_and_evaluate(
    corpus_paths,
    output_dir,
    model_orders,
    max_workers=None,
):
    """Train selected models, then evaluate them using validation-fitted weights."""
    training_result = train_models(
        corpus_paths,
        output_dir,
        model_orders,
        max_workers,
    )
    return evaluate_trained_model(training_result)


if __name__ == "__main__":
    run_pipeline()
