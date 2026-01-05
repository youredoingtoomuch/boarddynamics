#!/usr/bin/env python3
"""Compare feature statistics across two generated summaries.

This script reads the first two JSON files in the repository root that match
``feature_stat*.json`` (outputs of ``summarize_gt_feature_stats.py``) and
compares the per-annotation, per-label feature distributions. For each
combination, it flags cases where one file's mean falls outside the other file's
interquartile range.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

AnnotationStats = Dict[str, Dict[str, Dict[str, Dict[str, float]]]]


REQUIRED_KEYS = {"mean", "p25", "p75"}


def load_feature_stats(path: Path) -> AnnotationStats:
    """Load feature statistics from a JSON file."""

    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)

    return data


def find_feature_stat_files(root: Path) -> List[Path]:
    """Return the first two feature stat JSONs in sorted order."""

    return sorted(root.glob("feature_stat*.json"))


def feature_keys(data: Dict[str, float]) -> bool:
    """Return True if the required keys are present in a stats mapping."""

    return REQUIRED_KEYS.issubset(data)


def iter_comparable_entries(
    left: AnnotationStats, right: AnnotationStats
) -> Iterable[Tuple[str, str, str, Dict[str, float], Dict[str, float]]]:
    """Yield comparable (annotation, label, feature) entries.

    Only yields combinations that exist in both mappings and have complete
    statistics.
    """

    annotations = set(left) | set(right)

    for annotation in sorted(annotations):
        left_labels = left.get(annotation, {})
        right_labels = right.get(annotation, {})
        labels = set(left_labels) | set(right_labels)

        for label in sorted(labels):
            left_features = left_labels.get(label, {})
            right_features = right_labels.get(label, {})
            features = set(left_features) | set(right_features)

            for feature in sorted(features):
                left_stats = left_features.get(feature)
                right_stats = right_features.get(feature)
                if not left_stats or not right_stats:
                    continue
                if not (feature_keys(left_stats) and feature_keys(right_stats)):
                    continue

                yield annotation, label, feature, left_stats, right_stats


def mean_outside_iqr(candidate_mean: float, p25: float, p75: float) -> bool:
    """Return True if ``candidate_mean`` lies outside ``[p25, p75]``."""

    return candidate_mean < p25 or candidate_mean > p75


def detect_outliers(
    left: AnnotationStats, right: AnnotationStats
) -> List[Tuple[str, str, str, Dict[str, float], Dict[str, float]]]:
    """Identify feature distributions whose means fall outside the other's IQR."""

    flagged: List[Tuple[str, str, str, Dict[str, float], Dict[str, float]]] = []

    for annotation, label, feature, left_stats, right_stats in iter_comparable_entries(
        left, right
    ):
        left_mean = left_stats["mean"]
        right_mean = right_stats["mean"]

        if mean_outside_iqr(left_mean, right_stats["p25"], right_stats["p75"]):
            flagged.append((annotation, label, feature, left_stats, right_stats))
            continue

        if mean_outside_iqr(right_mean, left_stats["p25"], left_stats["p75"]):
            flagged.append((annotation, label, feature, left_stats, right_stats))

    return flagged


def format_stats(name: str, stats: Dict[str, float]) -> str:
    """Format statistics for display."""

    return (
        f"{name}: mean={stats['mean']:.4f}, p25={stats['p25']:.4f}, "
        f"p75={stats['p75']:.4f}"
    )


def main() -> None:
    root = Path(".")
    files = find_feature_stat_files(root)

    if len(files) < 2:
        raise SystemExit(
            "Expected at least two files matching 'feature_stat*.json' in the repository root."
        )

    first, second = files[:2]
    left_stats = load_feature_stats(first)
    right_stats = load_feature_stats(second)

    outliers = detect_outliers(left_stats, right_stats)

    if not outliers:
        print(
            "No distributions where one mean falls outside the other's interquartile range."
        )
        return

    print(f"Comparing {first.name} (A) vs {second.name} (B)\n")
    for annotation, label, feature, left, right in outliers:
        print(f"Annotation: {annotation} | GT value: {label} | Feature: {feature}")
        print(f"  {format_stats('A', left)}")
        print(f"  {format_stats('B', right)}\n")


if __name__ == "__main__":
    main()
