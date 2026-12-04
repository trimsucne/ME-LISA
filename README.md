# ME-LISA
## (ME01) - Linear Interpolation Smoothing Application
An application that, given several training corpora, enables text generation using linear interpolation smoothing (as mentioned in the chapter on audiovisual production) across a set of N-gram models—including Skip-gram models (naturally, this also encompasses all unigram, bigram, trigram, …, N-gram models).

## Tokenization

Run `python tokenization/tokenizator.py` to process the default books in
`default_input/` independently. Outputs are written to `tokenization/output/`,
one folder per input document; document tokenization runs in parallel. Each
folder contains raw `train.txt`, `val.txt`, `test.txt` sentence tokens and
`estadisticas.json` with sentence/token counts. Tokenizer does not build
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
