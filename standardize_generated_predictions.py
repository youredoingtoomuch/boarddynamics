#!/usr/bin/env python3
"""
Standardize prediction fields in generated transcript JSON files.

This helper scans the top-level JSON files inside
``generated_transcripts_with_predictions`` and z-score normalizes any of the
fields that embed_merged2.py supports standardizing:
``length_score``, ``speaker_words``, ``dbpedia_coverage_strict``,
``weighted_future_sentiment``, and ``influence``. Values are normalized per
file and written back to the same document unless ``--dry-run`` is provided.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

DEFAULT_FIELDS = [
    "length_score",
    "speaker_words",
    "dbpedia_coverage_strict",
    "weighted_future_sentiment",
    "influence",
]
DEFAULT_INPUT_DIR = Path("generated_transcripts_with_predictions")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Standardize embed_merged2-compatible metrics in prediction JSON files."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=(
            "Directory containing prediction JSON files to normalize. "
            "Defaults to generated_transcripts_with_predictions."
        ),
    )
    parser.add_argument(
        "--fields",
        nargs="*",
        default=DEFAULT_FIELDS,
        help=(
            "Subset of fields to standardize. "
            "Defaults to all embed_merged2-compatible metrics."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute standardization without writing files back to disk.",
    )
    return parser.parse_args()


def _numeric(value: object) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _find_entries(payload: Dict[str, object]) -> Optional[List[Dict[str, object]]]:
    for key in ("minutes", "minute_entries", "transcript", "entries", "targets"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            return [value]
    return None


def _standardize_field(
    entries: Iterable[Dict[str, object]], field: str
) -> Optional[Tuple[float, float]]:
    numeric_values = [_numeric(entry.get(field)) for entry in entries]
    numeric_values = [value for value in numeric_values if value is not None]

    if len(numeric_values) < 2:
        return None

    mean_value = sum(numeric_values) / len(numeric_values)
    variance = sum((value - mean_value) ** 2 for value in numeric_values) / (
        len(numeric_values) - 1
    )
    std_value = math.sqrt(variance)

    if std_value <= 0.0 or not math.isfinite(std_value):
        return None

    for entry in entries:
        value = _numeric(entry.get(field))
        if value is None:
            continue
        entry[field] = float((value - mean_value) / std_value)

    return mean_value, std_value


def _load_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: Dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def standardize_file(path: Path, fields: List[str], dry_run: bool) -> List[str]:
    payload = _load_json(path)
    entries = _find_entries(payload)

    if not entries:
        print(f"⚠️  {path.name}: no entries found; skipping")
        return []

    standardized: List[str] = []
    for field in fields:
        if _standardize_field(entries, field):
            standardized.append(field)

    if standardized and not dry_run:
        _save_json(path, payload)

    return standardized


def main() -> None:
    args = parse_args()
    json_files = sorted(
        path
        for path in args.input_dir.glob("*.json")
        if path.is_file()
    )

    if not json_files:
        print(f"No JSON files found in {args.input_dir}")
        return

    for path in json_files:
        standardized_fields = standardize_file(path, args.fields, args.dry_run)
        if standardized_fields:
            action = "would standardize" if args.dry_run else "standardized"
            print(f"{path.name}: {action} {', '.join(standardized_fields)}")


if __name__ == "__main__":
    main()
