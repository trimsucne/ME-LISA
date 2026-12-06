#!/usr/bin/env python3
"""Shared metrics, weight fitting, and report generation for n-gram models."""

import csv
import html
import json
import math
from array import array
from pathlib import Path

EPSILON = 1e-12


def load_models(probabilities_dir):
    """Load every n-gram probability file in a directory."""
    probabilities_dir = Path(probabilities_dir)
    if not probabilities_dir.is_dir():
        raise FileNotFoundError(
            f"Probability directory does not exist: {probabilities_dir}"
        )

    models = {}
    for path in probabilities_dir.glob("*-gram.json"):
        try:
            order = int(path.name.split("-", 1)[0])
        except ValueError:
            continue
        with path.open(encoding="utf-8") as file:
            models[order] = json.load(file)
    if not models:
        raise FileNotFoundError(
            f"No n-gram probability files found in {probabilities_dir}"
        )
    if sorted(models) != list(range(1, max(models) + 1)):
        raise ValueError("Probability files must contain consecutive orders from 1")
    if not isinstance(models[1].get("tokens"), dict):
        raise ValueError("The unigram probability file has an invalid format")
    return models


def read_tokens(path):
    """Read the same flattened token stream used when counting training n-grams."""
    tokens = []
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            tokens.extend(
                line.strip().removeprefix("<s>").removesuffix("</s>").split()
            )
    return tokens


def _conditional_probability(order, history, target, models):
    current_order = min(order, len(history) + 1)
    while current_order > 1:
        context = repr(tuple(history[-(current_order - 1):]))
        distribution = models[current_order].get(context)
        if distribution is not None:
            return distribution["tokens"].get(target, 0.0)
        current_order -= 1
    return models[1]["tokens"].get(target, 0.0)


def collect_probabilities(tokens, models):
    """Return one probability column per model order for the observed tokens."""
    orders = sorted(models)
    columns = {order: array("d") for order in orders}
    history = ["S"]
    max_history = max(orders) - 1

    for target in tokens:
        for order in orders:
            columns[order].append(
                _conditional_probability(order, history, target, models)
            )
        history.append(target)
        if len(history) > max_history:
            history = history[-max_history:] if max_history else []
    return columns


def fit_weights(columns, max_iterations=500, tolerance=1e-9):
    """Fit interpolation weights by EM to maximize validation likelihood."""
    orders = sorted(columns)
    if not orders or any(len(columns[order]) != len(columns[orders[0]])
                         for order in orders):
        raise ValueError("Probability columns must have equal, non-zero lengths")
    token_count = len(columns[orders[0]])
    if token_count == 0:
        raise ValueError("Cannot fit model weights on an empty validation corpus")

    weights = [1.0 / len(orders)] * len(orders)
    for _ in range(max_iterations):
        responsibilities = [0.0] * len(orders)
        informative_tokens = 0
        for probabilities in zip(*(columns[order] for order in orders)):
            likelihood = sum(
                weight * probability
                for weight, probability in zip(weights, probabilities)
            )
            if likelihood <= 0:
                continue
            informative_tokens += 1
            for index, probability in enumerate(probabilities):
                responsibilities[index] += (
                    weights[index] * probability / likelihood
                )

        if informative_tokens == 0:
            break
        updated = [
            responsibility / informative_tokens
            for responsibility in responsibilities
        ]
        if max(abs(a - b) for a, b in zip(weights, updated)) < tolerance:
            weights = updated
            break
        weights = updated

    total = sum(weights)
    return {order: weight / total for order, weight in zip(orders, weights)}


def _metrics_for_columns(columns, weights=None):
    token_count = len(columns[next(iter(columns))])
    log_probability = 0.0
    for index in range(token_count):
        probability = sum(
            weights[order] * columns[order][index]
            for order in columns
        ) if weights is not None else columns[next(iter(columns))][index]
        log_probability += math.log(max(probability, EPSILON))
    log_loss = -log_probability / token_count
    return log_loss, math.exp(log_loss)


def evaluate_corpora(corpus_dir, models, weights=None, split="val"):
    """Compute per-corpus perplexity for each order and optionally an ensemble."""
    corpus_dir = Path(corpus_dir)
    corpus_paths = sorted(
        (path for path in corpus_dir.iterdir()
         if path.is_dir() and (path / f"{split}.txt").is_file()),
        key=lambda path: path.name.lower(),
    )
    if not corpus_paths:
        raise FileNotFoundError(
            f"No corpus {split}.txt files found in {corpus_dir}"
        )

    rows = []
    columns_by_corpus = {}
    for corpus_path in corpus_paths:
        tokens = read_tokens(corpus_path / f"{split}.txt")
        if not tokens:
            raise ValueError(f"{split.title()} corpus is empty: {corpus_path / f'{split}.txt'}")
        columns = collect_probabilities(tokens, models)
        columns_by_corpus[corpus_path.name] = columns
        for order in sorted(models):
            loss, perplexity = _metrics_for_columns(
                {order: columns[order]}
            )
            rows.append({
                "corpus": corpus_path.name,
                "model": f"{order}-gram",
                "tokens": len(tokens),
                "log_loss": loss,
                "perplexity": perplexity,
            })
        if weights is not None:
            loss, perplexity = _metrics_for_columns(columns, weights)
            rows.append({
                "corpus": corpus_path.name,
                "model": "interpolated",
                "tokens": len(tokens),
                "log_loss": loss,
                "perplexity": perplexity,
            })
    return rows, columns_by_corpus


def append_interpolated_metrics(rows, columns_by_corpus, weights):
    """Append ensemble scores without rereading the corpus files."""
    for corpus, columns in columns_by_corpus.items():
        loss, perplexity = _metrics_for_columns(columns, weights)
        rows.append({
            "corpus": corpus,
            "model": "interpolated",
            "tokens": len(columns[next(iter(columns))]),
            "log_loss": loss,
            "perplexity": perplexity,
        })


def write_reports(rows, output_dir, report_name, title):
    """Write CSV, JSON, and a dependency-free SVG perplexity chart."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{report_name}_metrics.csv"
    json_path = output_dir / f"{report_name}_metrics.json"
    chart_path = output_dir / f"{report_name}_perplexity.svg"
    fields = ("corpus", "model", "tokens", "log_loss", "perplexity")

    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)
    write_perplexity_svg(rows, chart_path, title)
    return csv_path, json_path, chart_path


def write_perplexity_svg(rows, path, title):
    """Plot corpus perplexity by model on a log-scaled SVG chart."""
    corpora = list(dict.fromkeys(row["corpus"] for row in rows))
    models = list(dict.fromkeys(row["model"] for row in rows))
    if not corpora or not models:
        raise ValueError("Cannot create a chart without evaluation results")

    values = {
        (row["corpus"], row["model"]): max(EPSILON, row["perplexity"])
        for row in rows
    }
    logged = [math.log10(value) for value in values.values()]
    low = math.floor(min(logged))
    high = math.ceil(max(logged))
    if low == high:
        low -= 1
        high += 1

    width = max(760, 150 + 110 * len(corpora))
    height = 480
    left, right, top, bottom = 82, width - 190, 64, height - 90
    plot_width, plot_height = right - left, bottom - top
    palette = ("#2563eb", "#dc2626", "#059669", "#9333ea",
               "#ea580c", "#0891b2", "#4b5563")
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" '
        f'font-family="sans-serif" font-size="18">{html.escape(title)}</text>',
    ]

    for tick in range(low, high + 1):
        y = bottom - (tick - low) / (high - low) * plot_height
        elements.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" '
            'stroke="#e5e7eb"/>'
        )
        elements.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="11">10^{tick}</text>'
        )
    elements.extend((
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" '
        'stroke="#374151"/>',
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" '
        'stroke="#374151"/>',
        f'<text x="20" y="{(top + bottom) / 2}" transform="rotate(-90 20 '
        f'{(top + bottom) / 2})" text-anchor="middle" font-family="sans-serif" '
        'font-size="12">Perplejidad (escala logarítmica)</text>',
    ))

    x_positions = {}
    for index, corpus in enumerate(corpora):
        x = left + (index + 0.5) * plot_width / len(corpora)
        x_positions[corpus] = x
        elements.append(
            f'<text x="{x:.1f}" y="{bottom + 22}" text-anchor="end" '
            f'transform="rotate(-30 {x:.1f} {bottom + 22})" '
            f'font-family="sans-serif" font-size="10">{html.escape(corpus)}</text>'
        )

    for model_index, model in enumerate(models):
        color = palette[model_index % len(palette)]
        points = []
        for corpus in corpora:
            value = values.get((corpus, model))
            if value is None:
                continue
            log_value = math.log10(value)
            x = x_positions[corpus]
            y = bottom - (log_value - low) / (high - low) * plot_height
            points.append((x, y))
        if points:
            point_list = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            elements.append(
                f'<polyline points="{point_list}" fill="none" stroke="{color}" '
                'stroke-width="2"/>'
            )
            for x, y in points:
                elements.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>'
                )
        legend_y = top + model_index * 22
        elements.extend((
            f'<line x1="{right + 18}" y1="{legend_y}" x2="{right + 40}" '
            f'y2="{legend_y}" stroke="{color}" stroke-width="3"/>',
            f'<text x="{right + 46}" y="{legend_y + 4}" font-family="sans-serif" '
            f'font-size="11">{html.escape(model)}</text>',
        ))

    elements.append("</svg>")
    Path(path).write_text("\n".join(elements), encoding="utf-8")
