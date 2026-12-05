#!/usr/bin/env python3
"""Count repetitions or the n-grams in the tokens train.txt files"""

import json
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

def gen_tokens(path: str):
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            for token in line.strip().removeprefix("<s>").removesuffix("</s>").split():
                yield token

def count_ngram(n, file_path):
    if n < 1:
        raise ValueError("n must be a positive integer")

    gen = gen_tokens(file_path)
    counter = {}

    if n == 1:
        for token in gen:
            ngram = (token,)
            counter[ngram] = counter.get(ngram, 0) + 1
        return counter

    key = ['S']

    for _ in range(n-2):
        token = next(gen, None)
        if token is None:
            key = None
        else:
            key.append(token)

    key = tuple(key)

    for token in gen:

        sub_dict = counter.setdefault(key, {})

        sub_dict[token] = sub_dict.get(token, 0) + 1

        key = key[1::] + (token, )

    return counter


def run_count(n, file_path, output_dir=OUTPUT_DIR):
    counts = count_ngram(n, file_path)
    # JSON object keys must be strings, so keep tuple notation with repr.
    json_counts = {repr(ngram): frequency
                   for ngram, frequency in counts.items()}
    corpus_output = Path(output_dir) / Path(file_path).parent.name
    corpus_output.mkdir(parents=True, exist_ok=True)
    output_file = corpus_output / f"{n}-gram.json"
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(json_counts, file, ensure_ascii=False, indent=2)
    return output_file

