#!/usr/bin/env python3
"""
Copy construct labels from raw transcript prediction files into their minutes counterparts.

Several generated minutes files under `generated_transcripts_with_predictions` were
produced before redundancy/importance/valence/expertise/focus updates landed in the raw
transcript outputs. This utility finds each `_minutes.with_sims.json` file, locates the
matching raw transcript `.with_sims.json` (same filename without the `_minutes` suffix),
and copies the construct values over based on shared identifiers: `(base_file, entry_idx)`
for standard runs and `(source_file, segment_idx)` when `--training` segmented payloads
are provided.

Matches normalize file identifiers by stripping `_minutes` before the extension so that
segmented `--training` runs and simple transcript outputs both pair correctly. Detailed
logs are emitted for missing files and for any minutes entries that cannot be matched to
a raw entry.

Usage:
    python sync_minutes_constructs.py \
        [--minutes-dir generated_transcripts_with_predictions] \
        [--raw-dir generated_transcripts_with_predictions] \
        [--training] \
        [--output-dir generated_transcripts_with_predictions] \
        [--mismatches-path minutes_mismatches.json] \
        [--dry-run]

By default the script searches only the root of `--raw-dir` for raw `.with_sims.json`
files and the root of `--minutes-dir` for `_minutes.with_sims.json` files, overwriting
the minutes files in place. Specify `--output-dir` to write patched minutes elsewhere.
All unmatched minutes entries are written to a JSON report for follow-up review.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Tuple

CONSTRUCT_FIELDS = [
    "redundancy",
    "importance",
    "response_valence_triggered",
    "expertise",
    "focus",
]


@dataclass(frozen=True)
class EntryKey:
    file_id: Any
    position: Any

    @classmethod
    def from_entry(cls, entry: Mapping[str, Any], *, training: bool) -> "EntryKey":
        if entry.get("segment_idx") is not None:
            return cls(
                _normalize_file_id(entry.get("source_file")), entry.get("segment_idx")
            )

        file_id = _normalize_file_id(entry.get("base_file") or entry.get("source_file"))
        position = _extract_position(entry, training=training)
        return cls(file_id, position)


def _normalize_file_id(file_id: Any) -> Any:
    if not isinstance(file_id, str):
        return file_id
    return file_id.replace("_minutes.", ".")


def _extract_position(entry: Mapping[str, Any], *, training: bool) -> Any:
    if training:
        return (
            entry.get("segment_idx")
            or entry.get("entry_idx")
            or entry.get("insert_index")
            or entry.get("index")
        )
    return entry.get("entry_idx") or entry.get("insert_index") or entry.get("index")


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def _iter_raw_entries(
    path: Path, *, training: bool
) -> Iterable[Tuple[EntryKey, Mapping[str, Any]]]:
    data = _load_json(path)
    entries: List[Mapping[str, Any]] = data.get("transcript", [])
    for entry in entries:
        key = EntryKey.from_entry(entry, training=training)
        yield key, entry


def _build_raw_lookup(
    raw_files: Iterable[Path], *, training: bool
) -> Dict[EntryKey, Mapping[str, Any]]:
    lookup: Dict[EntryKey, Mapping[str, Any]] = {}
    for raw_path in raw_files:
        for key, entry in _iter_raw_entries(raw_path, training=training):
            if key in lookup:
                raise ValueError(
                    f"Duplicate raw entry key {key} within {raw_path}"
                )
            lookup[key] = entry
    return lookup


def _update_minutes_file(
    minutes_path: Path,
    raw_lookup: Mapping[EntryKey, Mapping[str, Any]],
    *,
    dry_run: bool,
    output_dir: Path,
    minutes_root: Path,
    training: bool,
) -> Tuple[int, int, List[Mapping[str, Any]]]:
    data = _load_json(minutes_path)
    annotations = data.get("annotations")
    segmented_minutes = False
    minutes_collections: List[List[MutableMapping[str, Any]]] = []

    if isinstance(annotations, list):
        for annotation in annotations:
            minute_entries = annotation.get("minute_entries")
            if isinstance(minute_entries, list):
                segmented_minutes = True
                minutes_collections.append(minute_entries)

    if not segmented_minutes:
        entries: List[MutableMapping[str, Any]] = data.get("minutes", [])
        minutes_collections = [entries]

    unmatched: List[EntryKey] = []
    unmatched_entries: List[Mapping[str, Any]] = []
    updates = 0

    for entries in minutes_collections:
        for entry in entries:
            key = EntryKey.from_entry(entry, training=training)
            raw_entry = raw_lookup.get(key)
            if raw_entry is None:
                unmatched.append(key)
                unmatched_entries.append(
                    {"minutes_file": str(minutes_path), "entry": dict(entry)}
                )
                continue
            for field in CONSTRUCT_FIELDS:
                raw_value = raw_entry.get(field)
                if entry.get(field) != raw_value:
                    entry[field] = raw_value
                    updates += 1

    if unmatched:
        print(
            f"⚠️ {minutes_path.name}: {len(unmatched)} entries missing raw match (e.g.,"
            f" {unmatched[:3]})"
        )
    if updates == 0:
        print(f"⏩ {minutes_path.name}: no construct updates needed")
        return 0, len(unmatched), unmatched_entries

    output_path = output_dir / minutes_path.relative_to(minutes_root)
    if dry_run:
        print(
            f"DRY RUN: would update {updates} construct values in {minutes_path}"
        )
        return updates, len(unmatched), unmatched_entries

    _save_json(output_path, data)
    print(
        f"✅ Updated {updates} construct values in {minutes_path.name};"
        f" wrote to {output_path}"
    )
    return updates, len(unmatched), unmatched_entries


def _find_raw_candidates(minutes_path: Path, raw_dirs: Iterable[Path]) -> List[Path]:
    target_name = minutes_path.name.replace("_minutes", "")
    candidates: List[Path] = []
    for raw_dir in raw_dirs:
        candidate = raw_dir / target_name
        if candidate.is_file():
            candidates.append(candidate)
    return sorted(candidates)


def _collect_minutes_files(minutes_dir: Path) -> List[Path]:
    return sorted(
        p
        for p in minutes_dir.glob("*_minutes.with_sims.json")
        if p.is_file()
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Backfill construct labels from raw with_sims transcripts into minutes variants."
        )
    )
    parser.add_argument(
        "--minutes-dir",
        type=Path,
        default=Path("generated_transcripts_with_predictions"),
        help="Directory containing minutes .with_sims.json files (root level only).",
    )
    parser.add_argument(
        "--raw-dir",
        action="append",
        type=Path,
        help="Directory containing raw .with_sims.json files (can be passed multiple times).",
    )
    parser.add_argument(
        "--training",
        action="store_true",
        help=(
            "Treat inputs as segmented training payloads that should match on "
            "(source_file, segment_idx)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write patched minutes files (defaults to --minutes-dir).",
    )
    parser.add_argument(
        "--mismatches-path",
        type=Path,
        default=Path("minutes_mismatches.json"),
        help=(
            "Where to write a JSON report of minutes entries missing a raw counterpart."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report planned updates without writing files.",
    )

    args = parser.parse_args()
    raw_dirs = args.raw_dir if args.raw_dir else [args.minutes_dir]
    output_dir = args.output_dir or args.minutes_dir

    minutes_files = _collect_minutes_files(args.minutes_dir)
    if not minutes_files:
        raise SystemExit("No minutes .with_sims.json files found.")

    total_updates = 0
    total_unmatched = 0
    mismatched_entries: List[Mapping[str, Any]] = []
    for minutes_path in minutes_files:
        raw_candidates = _find_raw_candidates(minutes_path, raw_dirs)
        if not raw_candidates:
            print(
                f"❌ {minutes_path.name}: no raw transcript found matching"
                f" {minutes_path.name.replace('_minutes', '')}"
            )
            file_entries = _load_json(minutes_path).get("minutes", [])
            total_unmatched += len(file_entries)
            for entry in file_entries:
                mismatched_entries.append(
                    {"minutes_file": str(minutes_path), "entry": dict(entry)}
                )
            continue
        if len(raw_candidates) > 1:
            print(
                f"⚠️ {minutes_path.name}: multiple raw transcripts found;"
                f" using {raw_candidates[0]}"
            )
        raw_lookup = _build_raw_lookup([raw_candidates[0]], training=args.training)
        updates, unmatched, new_mismatches = _update_minutes_file(
            minutes_path,
            raw_lookup,
            dry_run=args.dry_run,
            output_dir=output_dir,
            minutes_root=args.minutes_dir,
            training=args.training,
        )
        total_updates += updates
        total_unmatched += unmatched
        mismatched_entries.extend(new_mismatches)

    print(
        f"Finished. Updated {total_updates} construct values across {len(minutes_files)} minutes files."
    )
    if total_unmatched:
        print(f"Unmatched minutes entries: {total_unmatched} (see warnings above)")
    _save_json(args.mismatches_path, {"unmatched_minutes_entries": mismatched_entries})
    print(
        "Saved mismatched entries report to"
        f" {args.mismatches_path.resolve()}"
    )


if __name__ == "__main__":
    main()
