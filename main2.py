def run_pipeline(
    corpus_paths=None,
    max_ngram=MAX_NGRAM,
    max_workers=None,
    token_output_dir=TOKEN_OUTPUT_DIR,
    count_output_dir=COUNT_OUTPUT_DIR,
    probability_output_dir=PROBABILITY_OUTPUT_DIR,
):
    if max_ngram < 1:
        raise ValueError("max_ngram must be a positive integer")

    if corpus_paths is None:
        corpus_paths = sorted(
            DEFAULT_INPUT_DIR.glob("*.txt"),
            key=lambda path: path.name.lower(),
        )
    else:
        corpus_paths = [Path(path) for path in corpus_paths]
    if not corpus_paths:
        raise ValueError("No input .txt files found")

    token_output_dir = Path(token_output_dir)
    count_output_dir = Path(count_output_dir)
    probability_output_dir = Path(probability_output_dir)

    names = [path.stem for path in corpus_paths]
    if len(names) != len(set(names)):
        raise ValueError("Input files must have unique names without extensions")

    orders = [n for n in range(-max_ngram, max_ngram + 1) if n != 0]

    worker_count = max_workers or min(
        os.cpu_count() or 1,
        max(len(corpus_paths), len(orders)),
    )
    pending = {}
    completed_counts = {order: 0 for order in orders}

    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        for corpus_path in corpus_paths:
            future = executor.submit(
                procesar_archivo,
                corpus_path,
                token_output_dir,
            )
            pending[future] = ("tokenize", corpus_path, None)

        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                task_type, corpus_path, ngram_order = pending.pop(future)
                future.result()

                if task_type == "tokenize":
                    train_file = token_output_dir / corpus_path.stem / "train.txt"
                    print(f"Tokenized {corpus_path.name}")
                    for order in orders:
                        count_future = executor.submit(
                            run_count,
                            order,
                            train_file,
                            count_output_dir,
                        )
                        pending[count_future] = ("count", corpus_path, order)
                elif task_type == "count":
                    print(f"Counted {ngram_order}-gram for {corpus_path.name}")
                    completed_counts[ngram_order] += 1
                    if completed_counts[ngram_order] == len(corpus_paths):
                        probabilities_future = executor.submit(
                            get_probabilities,
                            ngram_order,
                            count_output_dir,
                            probability_output_dir,
                        )
                        pending[probabilities_future] = (
                            "probabilities",
                            None,
                            ngram_order,
                        )
                else:
                    print(f"Obtained probabilities for {ngram_order}-gram")

    return probability_output_dir / "probs"