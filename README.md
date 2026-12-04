# ME-LISA
## (ME01) - Linear Interpolation Smoothing Application
An application that, given several training corpora, enables text generation using linear interpolation smoothing (as mentioned in the chapter on audiovisual production) across a set of N-gram models—including Skip-gram models (naturally, this also encompasses all unigram, bigram, trigram, …, N-gram models).

## Tokenization

Run `python tokenization/tokenizator.py` to process the default books in
`default_input/`. Outputs are written to `tokenization/output/`; document
tokenization runs in parallel, and each corpus contains `train.txt`, `val.txt`,
`test.txt`, `vocabulario.json`, and `estadisticas.json`.

Pass one or more `.txt` paths to process a custom corpus:

```python
from tokenization import procesar_corpus

stats = procesar_corpus(
    ["path/to/book.txt"],
    salida="path/to/output",
    nombre="my_corpus",
)
```

Run `python tokenization/tokenizator.py --test` for tokenizer tests.
