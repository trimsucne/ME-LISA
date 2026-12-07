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

Each file contains conditional probabilities. Unigrams map tokens to their
probabilities and are normalized by total token count; higher orders map
contexts to next-token distributions, normalized by the summed counts for
that context across all corpora.

## Validation and testing

After training the probability models with `python main.py`, tune the
interpolation weights using each corpus's validation split:

```powershell
python validation\validate.py
```

The script fits one set of weights by maximizing validation likelihood and
writes `validation/output/validation_weights.json`,
`validation/output/validation_metrics.csv`,
`validation/output/validation_metrics.json`, and
`validation/output/validation_perplexity.svg`. The report compares each
n-gram order with the interpolated model, by corpus.

Evaluate the tuned weights once on the held-out test splits:

```powershell
python testing\test.py
```

Test results are written under `testing/output/` in CSV, JSON, and SVG
formats. Both scripts accept `--corpus-dir`, `--probabilities-dir`, and
`--output-dir`; the test script also accepts `--weights-file`.

The evaluation treats all sentence lines as the same flattened token stream
used by the training counter. Tokens with zero probability under every
available order use a fixed `1e-12` floor so perplexity remains finite and
reports remain comparable.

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

Install GUI dependencies with `python -m pip install -r gui\requirements.txt`,
then run GUI from project root with `python run_gui.py`. In training tab,
add/select exact n-gram orders and skip distances. Only selected orders are
counted and converted to probabilities. Training finishes with a confirmation;
it does not run evaluation. Skip model `Skip-k` represents a context token with
`k` intervening tokens. Generation is available immediately with uniform
weights and requires weights to sum to 1. Training, evaluation, and generation
run in a background worker; UI stays responsive and disables conflicting
actions until each task finishes.

Model probabilities are learned from training split only. Validation split fits
the interpolation weights when `Evaluar modelo` is pressed; validation data is
not added to model training. The evaluation tab starts empty. It shows
per-model and interpolated perplexity for train, validation, and test data,
plus the SVG reports rendered in the GUI. Empty validation/test splits appear
as unavailable. Reports (CSV, JSON, SVG) and fitted weights are saved under
the selected output directory's `evaluation/` folder. Each selected corpus
remains separate for evaluation; training probabilities combine counts from
all selected corpora.

The GUI's `Evaluación` tab shows the result table and per-split perplexity
charts. Generation's `Top-k` setting restricts sampling to the highest-ranked
next-word candidates; displayed candidate probabilities are normalized over
that shortlist, and the sampled word is highlighted. The shown random number
is the RNG draw used for the last generated word. Training, evaluation, and
generation progress also prints to the console.
