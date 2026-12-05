import json
from pathlib import Path

'''
Buscamos el directorio con los textos y tomamos
el arcihvo train.txt de cada uno.
'''
MELISA_DIR = Path.cwd()
TOKEN_OUT_DIR = (MELISA_DIR / "tokenization/output").resolve()
TEXTS_DIR = [text for text in TOKEN_OUT_DIR.iterdir()]
TOKEN_FILE = "train.txt"
TOKEN_FILES = [list(text.rglob(TOKEN_FILE))[0] for text in TEXTS_DIR]
OUTPUT_DIR = MELISA_DIR / "count" / "output"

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
            return counter
        key.append(token)

    key = tuple(key)

    for token in gen:
        ngram = key + (token,)
        counter[ngram] = counter.get(ngram, 0) + 1
        key = ngram[1:]

    return counter


def run_count(n=5):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for token_file in TOKEN_FILES:
        counts = count_ngram(n, token_file)
        # El formato JSON solo permite las llaves como strings, así que se usa repr
        json_counts = {repr(ngram): frequency
                       for ngram, frequency in counts.items()}
        output_file = OUTPUT_DIR / "{}.json".format(token_file.parent.name)
        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(json_counts, file, ensure_ascii=False, indent=2)
        print("Saved {}".format(output_file))

