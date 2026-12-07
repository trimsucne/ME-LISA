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

## Probabilities

Call `get_probabilities(n, count_output_dir)` to combine each corpus's counts
from `count/output/<corpus>/<n>-gram.json` into one model file,
`probabilities/output/<n>-gram.json`:

```python
from probabilities.probabilities import get_probabilities

files = get_probabilities(3, "count/output")
```

Each file maps a complete n-gram tuple to its conditional probability.
Unigrams are normalized by total token count; higher orders divide each
n-gram count by the summed counts sharing its prefix across all corpora.

## Generation

`generation.generate.generate(...)` combines the next-word distributions from
all configured n-gram orders: each candidate receives the sum of its
conditional probability at each order multiplied by that order's weight.
Weights must be non-negative and sum to 1; invalid weights raise an error.
Candidates absent from an order contribute zero there; unseen contexts
back off to the next lower order. The generator samples from this interpolated
distribution rather than randomly choosing a single n-gram order.

By default, sampling is restricted to the 10 highest-probability candidates
(`top_k=10`), with their probabilities renormalized over that shortlist. Set
`top_k=3` for a smaller shortlist or `top_k=None` to sample over the full
distribution. For example:

```python
from generation.generate import generate

generate(
    {1: 0.1, 2: 0.2, 3: 0.7},
    "probabilities/output/probs",
    base="we",
    top_k=10,
)
```

## GUI

Run the GUI from the project root with `python run_gui.py`. The training tab
lets you add any positive n-gram orders to train. After training, generation
shows weight controls only for those selected orders. Weights must be
non-negative and sum to 1. Lower orders up to the highest selected order are
also trained to support backoff, but are not included in interpolation unless
selected. Generate one word or a requested number of words; generated text
stays in the GUI until saved with **Guardar**. Training calls the root
`main.py` parallel `run_pipeline()` with GUI-specific output directories; each
selected corpus is processed separately, not merged. Skip-gram remains
unavailable because its training and probability model are not implemented.
