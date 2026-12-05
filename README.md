# ME-LISA
## (ME01) - Linear Interpolation Smoothing Application
An application that, given several training corpora, enables text generation using linear interpolation smoothing (as mentioned in the chapter on audiovisual production) across a set of N-gram models—including Skip-gram models (naturally, this also encompasses all unigram, bigram, trigram, …, N-gram models).

## Tokenization

Run `python main.py` to process default books in `default_input/`. Corpus
tokenization runs in parallel; as each corpus finishes, its n-gram counts
(orders 5 through 1) are queued in parallel without waiting for other corpora.
Tokenized files are written to `tokenization/output/<corpus>/`, with
`train.txt`, `val.txt`, `test.txt`, and `estadisticas.json`. Counts are written
to `count/output/<corpus>/<order>-gram.json`.

Run `python tokenization/tokenizator.py` to tokenize corpora without counting.
This command processes corpora sequentially. Tokenizer does not build
vocabularies or replace out-of-vocabulary words; model code owns that policy.

Pass one or more `.txt` paths to process a custom corpus:

```python
from tokenization import procesar_corpus

stats = procesar_corpus(
    ["path/to/book.txt"],
    salida="path/to/output",
)
```

For deliberate multi-document grouping, call `procesar_combinado(...)` or run
`python tokenization/tokenizator.py --combinar my_corpus book1.txt book2.txt`.

Run `python tokenization/tokenizator.py --test` for tokenizer tests.
