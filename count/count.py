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

def count_nskip(n, gen):
    counter = {}
    key = ['<S>']
    
    memory = []

    key = tuple(key)

    memory.append(key)
    '''
     a b c d e f g h i
     a b
     a
    '''
    back = 0
    for token in gen:
        if len(memory) > n*-1:
            sub_dict = counter.setdefault(memory[back], {})
            sub_dict["tokens"] = sub_dict.get("tokens", {})
            sub_dict["tokens"][token] = sub_dict["tokens"].get(token, 0) + 1
            sub_dict["count"] = sub_dict.get("count", 0) + 1
            back += 1
        key = key[1::] + (token, )
        memory.append(key)

    return counter


def count_ngram(n, file_path):
    if n < 1 and n > -1:
        raise ValueError("n must be >= 1 or <=-1")

    gen = gen_tokens(file_path)

    if n < 0:
        return count_nskip(n, gen)

    counter = {}
    if n == 1:
        counter["tokens"] = {}
        counter["count"] = 0
        for token in gen:
            ngram = (token,)
            counter["tokens"][ngram] = counter["tokens"].get(ngram, 0) + 1
            counter["count"] += 1
        return counter

    key = ['<S>']

    for _ in range(n-2):
        token = next(gen, None)
        if token is None:
            key = None
        else:
            key.append(token)

    key = tuple(key)

    for token in gen:
        sub_dict = counter.setdefault(key, {})
        sub_dict["tokens"] = sub_dict.get("tokens", {})
        sub_dict["tokens"][token] = sub_dict["tokens"].get(token, 0) + 1
        sub_dict["count"] = sub_dict.get("count", 0) + 1
        key = key[1::] + (token, )

    return counter


def run_count(n, file_path, output_dir=OUTPUT_DIR):
    counts = count_ngram(n, file_path)
    # JSON object keys must be strings, so keep tuple notation with repr.
    json_counts = {}
    if n == 1:
        json_counts["tokens"] = {ngram[0]: frequency
                                    for ngram, frequency in counts["tokens"].items()}
        json_counts["count"] = counts["count"]
    else:
        json_counts = {repr(ngram): sub_dict
                       for ngram, sub_dict in counts.items()}
    corpus_output = Path(output_dir) / Path(file_path).parent.name
    corpus_output.mkdir(parents=True, exist_ok=True)
    output_file = corpus_output / f"{n}-gram.json"
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(json_counts, file, ensure_ascii=False, indent=2)
    return output_file


if __name__ == "__main__":
    run_count(-2, r"C:\Users\santi\NoOneDrive\college\stocastic_modeling\Melisa\tokenization\output\Crimen y Castigo\train.txt")
