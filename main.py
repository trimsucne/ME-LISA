#!/usr/bin/env python3
"""Orchestrate corpus tokenization and parallel n-gram counting."""

import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from tokenization.tokenizator import procesar_archivo
from count.count import run_count
from probabilities.probabilities import get_probabilities


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "default_input"
TOKEN_OUTPUT_DIR = PROJECT_ROOT / "tokenization" / "output"
COUNT_OUTPUT_DIR = PROJECT_ROOT / "count" / "output"
MAX_NGRAM = 5


def run_pipeline(corpus_paths=None, max_ngram=MAX_NGRAM, max_workers=None):
    if max_ngram < 1:
        raise ValueError("max_ngram must be a positive integer")

    if corpus_paths is None:
        corpus_paths = sorted(DEFAULT_INPUT_DIR.glob("*.txt"), 
                              key=lambda path: path.name.lower())
    else:
        corpus_paths = [Path(path) for path in corpus_paths]
    if not corpus_paths:
        raise ValueError("No input .txt files found")

    names = [path.stem for path in corpus_paths]
    if len(names) != len(set(names)):
        raise ValueError("Input files must have unique names without extensions")

    worker_count = max_workers or min(os.cpu_count() or 1, 
                                      max(len(corpus_paths), max_ngram))
    pending = {}
    completed_counts = {order: 0 for order in range(1, max_ngram + 1)}
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        for corpus_path in corpus_paths:
            future = executor.submit(procesar_archivo, corpus_path,
                                     TOKEN_OUTPUT_DIR)
            pending[future] = ("tokenize", corpus_path, None)

        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                task_type, corpus_path, ngram_order = pending.pop(future)
                future.result()

                if task_type == "tokenize":
                    train_file = (TOKEN_OUTPUT_DIR / corpus_path.stem / "train.txt")
                    print(f"Tokenized {corpus_path.name}")
                    for order in range(max_ngram, 0, -1):
                        count_future = executor.submit(run_count, order, train_file,
                                                       COUNT_OUTPUT_DIR)
                        pending[count_future] = ("count", corpus_path, order)
                elif task_type == "count":
                    print(f"Counted {ngram_order}-gram for {corpus_path.name}")
                    completed_counts[ngram_order] += 1
                    if completed_counts[ngram_order] == len(corpus_paths):
                        probabilities_future = executor.submit(get_probabilities,
                                                               ngram_order,
                                                               COUNT_OUTPUT_DIR)
                        pending[probabilities_future] = ("probabilities", None,
                                                         ngram_order)
                else:
                    print(f"Obtained probabilities for {ngram_order}-gram")



if __name__ == "__main__":
    run_pipeline()
