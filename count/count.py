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

def gen_tokens(path: str):
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            for token in line.strip().removeprefix("<s>").removesuffix("</s>").split():
                yield token

def count_ngram(n, file_path):
    gen = gen_tokens(file_path)
    counter = {}
    key = ['S']

    for _ in range(n-1):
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


def run_count():
    count = count_ngram(5, TOKEN_FILES[0])
    print(count)
    
    # Recorrer todos los archivos y subcarpetas
    # for elemento in carpeta.rglob("*"):
    #     print(elemento)


