#!/usr/bin/env python3
"""Propagate construct labels from raw transcripts into minutes transcripts.

The script pairs each minutes transcript file with its raw counterpart by removing
`_minutes` from the filename (e.g., `transcript5_minutes.json` pairs with
`transcript5.json`). For every matching file pair, constructs such as redundancy,
focus, and expertise are copied from raw transcript entries onto the corresponding
minutes entries. Entries are aligned by `index` when present, otherwise by their
position in the list.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

CONSTRUCT_FIELDS: Sequence[str] = [
    "redundancy",
    "focus",
    "importance",
    "expertise",
    "response_valence_triggered",
    "topics_discussed",
]


def _load_json(path: Path) -> MutableMapping[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_json(path: Path, data: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def _entry_key(entry: Mapping[str, object], fallback_position: int) -> object:
    index_value = entry.get("index")
    return index_value if index_value is not None else fallback_position


def _align_entries(
    raw_entries: Sequence[Mapping[str, object]],
    minutes_entries: List[MutableMapping[str, object]],
    *,
    fields: Sequence[str],
) -> Tuple[int, int]:
    raw_lookup: Dict[object, Mapping[str, object]] = {}
    for position, raw_entry in enumerate(raw_entries):
        key = _entry_key(raw_entry, position)
        raw_lookup[key] = raw_entry

    updates = 0
    unmatched = 0

    for position, minutes_entry in enumerate(minutes_entries):
        key = _entry_key(minutes_entry, position)
        raw_entry = raw_lookup.get(key)
        if raw_entry is None and position < len(raw_entries):
            raw_entry = raw_entries[position]
        if raw_entry is None:
            unmatched += 1
            continue

        for field in fields:
            if field not in raw_entry:
                continue
            raw_value = raw_entry.get(field)
            if minutes_entry.get(field) != raw_value:
                minutes_entry[field] = raw_value
                updates += 1

    return updates, unmatched


def _process_pair(
    minutes_path: Path,
    raw_path: Path,
    *,
    output_dir: Path,
    fields: Sequence[str],
    dry_run: bool,
) -> Tuple[int, int]:
    minutes_data = _load_json(minutes_path)
    raw_data = _load_json(raw_path)

    minutes_entries: List[MutableMapping[str, object]] = []
    if isinstance(minutes_data.get("minutes"), list):
        minutes_entries = minutes_data["minutes"]  # type: ignore[index]
    elif isinstance(minutes_data.get("transcript"), list):
        minutes_entries = minutes_data["transcript"]  # type: ignore[index]

    raw_entries: Sequence[Mapping[str, object]] = []
    if isinstance(raw_data.get("transcript"), list):
        raw_entries = raw_data["transcript"]  # type: ignore[index]
    elif isinstance(raw_data.get("minutes"), list):
        raw_entries = raw_data["minutes"]  # type: ignore[index]

    updates, unmatched = _align_entries(raw_entries, minutes_entries, fields=fields)

    if dry_run or updates == 0:
        print(
            f"{'DRY RUN: ' if dry_run else ''}{minutes_path.name}: "
            f"{updates} updates, {unmatched} unmatched entries"
        )
        return updates, unmatched

    output_path = output_dir / minutes_path.name
    _save_json(output_path, minutes_data)
    print(
        f"Updated {minutes_path.name}: {updates} construct changes, "
        f"{unmatched} unmatched entries"
    )
    return updates, unmatched


def _iter_minutes_files(minutes_dir: Path) -> Iterable[Path]:
    yield from sorted(minutes_dir.glob("*.json"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Copy construct labels from raw transcripts to minutes transcripts "
            "using filename and entry-order alignment."
        )
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("raw_transcripts"),
        help="Directory containing raw transcript JSON files",
    )
    parser.add_argument(
        "--minutes-dir",
        type=Path,
        default=Path("minutes_transcripts"),
        help="Directory containing minutes transcript JSON files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write patched minutes files (defaults to in-place)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview updates without writing any files",
    )
    args = parser.parse_args()

    minutes_dir = args.minutes_dir
    raw_dir = args.raw_dir
    output_dir = args.output_dir or minutes_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    total_updates = 0
    total_unmatched = 0
    processed = 0

    for minutes_path in _iter_minutes_files(minutes_dir):
        raw_stem = minutes_path.stem.removesuffix("_minutes")
        raw_path = raw_dir / f"{raw_stem}{minutes_path.suffix}"
        if not raw_path.exists():
            print(f"Skipping {minutes_path.name}: no raw transcript {raw_path.name}")
            continue

        updates, unmatched = _process_pair(
            minutes_path,
            raw_path,
            output_dir=output_dir,
            fields=CONSTRUCT_FIELDS,
            dry_run=args.dry_run,
        )
        total_updates += updates
        total_unmatched += unmatched
        processed += 1

    print(
        f"Processed {processed} files: {total_updates} updates across minutes files, "
        f"{total_unmatched} unmatched entries"
    )


if __name__ == "__main__":
    main()
