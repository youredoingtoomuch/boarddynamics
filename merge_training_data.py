#!/usr/bin/env python3
"""Merge multiple training JSONL files into a deduplicated dataset.

The default invocation merges ``training_data.jsonl`` and
``training_datab.jsonl`` into ``training_data_merged.jsonl`` while preserving
order from the input files and removing duplicate records.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Sequence, Tuple


def load_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    """Yield JSON objects from a ``.jsonl`` file, skipping blank lines."""

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:  # pragma: no cover - defensive path
                raise ValueError(f"Failed to parse {path} line {line_no}: {exc}") from exc


def _canonical(obj: Dict[str, Any]) -> str:
    """Create a hashable, order-insensitive representation for deduplication."""

    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def merge_jsonl_files(paths: Sequence[Path]) -> Tuple[List[Dict[str, Any]], List[Tuple[Path, int, int]]]:
    """Merge JSONL files, preserving order and removing duplicate entries."""

    merged: List[Dict[str, Any]] = []
    seen: set[str] = set()
    stats: List[Tuple[Path, int, int]] = []

    for path in paths:
        total = 0
        added = 0
        for obj in load_jsonl(path):
            total += 1
            key = _canonical(obj)
            if key in seen:
                continue
            seen.add(key)
            merged.append(obj)
            added += 1
        stats.append((path, total, added))

    return merged, stats


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    """Write JSON objects to ``path`` in JSONL format."""

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        default=[Path("training_data.jsonl"), Path("training_datab.jsonl")],
        help=(
            "Input JSONL files to merge (default: training_data.jsonl "
            "and training_datab.jsonl)."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("training_data_merged.jsonl"),
        help="Path for the merged JSONL file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.inputs) < 2:
        raise SystemExit("Provide at least two JSONL files to merge.")

    missing = [path for path in args.inputs if not path.exists()]
    if missing:
        missing_list = ", ".join(str(path) for path in missing)
        raise SystemExit(f"Missing input file(s): {missing_list}")

    merged, stats = merge_jsonl_files(args.inputs)
    write_jsonl(args.output, merged)

    for path, total, added in stats:
        print(f"{path}: {added}/{total} unique rows retained")
    print(f"Merged {len(merged)} unique rows into {args.output}")


if __name__ == "__main__":
    main()
