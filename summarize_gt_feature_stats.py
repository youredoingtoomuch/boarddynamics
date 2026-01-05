#!/usr/bin/env python3
"""Summarize feature distributions by ground-truth label.

This script scans transcript JSONs in the root of
``generated_transcripts_with_predictions`` and groups entries by each
annotation target (``redundancy``, ``focus``, etc.). For every label value
present in the data, it computes the mean, 25th percentile, and 75th
percentile for the feature columns used to predict that target in
``minimal_inference.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from minimal_inference import FEATURE_COLUMNS, PREDICTED_TRANSCRIPTS_DIR, load_transcripts


def compute_feature_stats(rows: list[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Dict[str, float]]]]:
    """Aggregate feature stats keyed by construct and label.

    Args:
        rows: Flattened transcript rows returned by ``load_transcripts``.

    Returns:
        Nested dictionaries of the form ``{construct: {label: {feature: {"mean":,
        "p25":, "p75":}}}}``. Constructs or labels without numeric feature values
        are omitted.
    """

    if not rows:
        return {}

    df = pd.DataFrame(rows)
    results: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}

    for construct, features in FEATURE_COLUMNS.items():
        label_col = f"{construct}_gt_label"
        if label_col not in df.columns:
            continue

        labels = [value for value in df[label_col].dropna().unique()]
        if not labels:
            continue

        construct_stats: Dict[str, Dict[str, Dict[str, float]]] = {}

        for label in sorted(labels):
            label_mask = df[label_col] == label
            subset = df.loc[label_mask, features]
            feature_stats: Dict[str, Dict[str, float]] = {}

            for feature in features:
                if feature not in subset.columns:
                    continue

                series = pd.to_numeric(subset[feature], errors="coerce").dropna()
                if series.empty:
                    continue

                feature_stats[feature] = {
                    "mean": float(series.mean()),
                    "p25": float(series.quantile(0.25)),
                    "p75": float(series.quantile(0.75)),
                }

            if feature_stats:
                construct_stats[str(label)] = feature_stats

        if construct_stats:
            results[construct] = construct_stats

    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute per-label feature statistics from generated_transcripts_with_predictions"
        )
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(PREDICTED_TRANSCRIPTS_DIR),
        help=(
            "Directory containing transcript JSONs (defaults to generated_transcripts_with_predictions)"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write the aggregated JSON instead of printing to stdout.",
    )
    args = parser.parse_args(argv)

    source_dir = Path(args.path)
    rows, _paths = load_transcripts(source_dir)
    stats = compute_feature_stats(rows)

    output = json.dumps(stats, indent=2)
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
