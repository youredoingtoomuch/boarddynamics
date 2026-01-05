#!/usr/bin/env python3
"""
Backfill `topics_discussed` into segmented minutes outputs using expertise annotations.

Earlier segmented minute generation omitted the `topics_discussed` values from the
expertise topic annotations. This utility copies those topic lists from the source
`generated_transcripts/expertise_topic_annotations` files into the corresponding
`generated_transcripts/segmented_minutes` outputs.

Usage:
    python fix_segmented_minutes_topics.py \
        --expertise-dir generated_transcripts/expertise_topic_annotations \
        --segmented-dir generated_transcripts/segmented_minutes \
        [--output-dir generated_transcripts/segmented_minutes]

By default the script overwrites the existing segmented minutes files in place.
Use `--output-dir` to write updated files elsewhere. Pass `--dry-run` to inspect the
changes without writing files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def _ensure_annotation_lists(
    expertise_annotations: Any, minutes_annotations: Any, *, source_file: Path
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not isinstance(expertise_annotations, list):
        raise ValueError(f"{source_file} missing 'annotations' list")
    if not isinstance(minutes_annotations, list):
        raise ValueError(
            f"Corresponding minutes for {source_file.name} missing 'annotations' list"
        )
    if len(expertise_annotations) != len(minutes_annotations):
        raise ValueError(
            "Annotation count mismatch between expertise file and segmented minutes: "
            f"{len(expertise_annotations)} vs {len(minutes_annotations)}"
        )
    return expertise_annotations, minutes_annotations


def _topics_from_annotation(annotation: Dict[str, Any]) -> tuple[List[Any] | Any, bool]:
    if "entries" in annotation and isinstance(annotation["entries"], list):
        return (
            [item.get("entry", {}).get("topics_discussed") for item in annotation["entries"]],
            True,
        )
    return annotation.get("entry", {}).get("topics_discussed"), False


def _sync_minute_entries(
    minute_entries: Iterable[Dict[str, Any]],
    topics: List[Any],
) -> int:
    updated = 0
    minute_list = list(minute_entries)
    if len(minute_list) != len(topics):
        raise ValueError(
            "Minute entry count does not match expertise entries: "
            f"{len(minute_list)} vs {len(topics)}"
        )
    for minute_entry, topic_list in zip(minute_list, topics):
        if topic_list is None:
            continue
        if minute_entry.get("topics_discussed") != topic_list:
            minute_entry["topics_discussed"] = topic_list
            updated += 1
    return updated


def _sync_annotation(
    expertise_annotation: Dict[str, Any], minutes_annotation: Dict[str, Any]
) -> int:
    if expertise_annotation.get("base_file") != minutes_annotation.get("base_file"):
        raise ValueError(
            "Base file mismatch between expertise and minutes annotations: "
            f"{expertise_annotation.get('base_file')} vs {minutes_annotation.get('base_file')}"
        )

    topics, derived_from_entries = _topics_from_annotation(expertise_annotation)

    if "minute_entries" in minutes_annotation:
        if not isinstance(topics, list):
            raise ValueError("Expected list of topics for minute_entries annotation")
        return _sync_minute_entries(minutes_annotation["minute_entries"], topics)

    if "minute_entry" in minutes_annotation:
        minute_entry = minutes_annotation["minute_entry"]
        topic_value = topics
        if derived_from_entries:
            if not isinstance(topics, list):
                raise ValueError("Expected list of topics for minute_entries annotation")
            if len(topics) != 1:
                raise ValueError("Single minute_entry cannot align with multiple expertise entries")
            topic_value = topics[0]
        if topic_value is None:
            return 0
        if minute_entry.get("topics_discussed") != topic_value:
            minute_entry["topics_discussed"] = topic_value
            return 1
        return 0

    raise ValueError("Minutes annotation missing minute_entry/minute_entries fields")


def _process_file(
    expertise_path: Path,
    segmented_dir: Path,
    output_dir: Path,
    *,
    dry_run: bool = False,
) -> int:
    segmented_path = segmented_dir / f"{expertise_path.stem}_minutes.json"
    if not segmented_path.exists():
        print(f"⚠️ No segmented minutes found for {expertise_path.name}; skipping")
        return 0

    expertise_data = _load_json(expertise_path)
    segmented_data = _load_json(segmented_path)

    expertise_annotations, minutes_annotations = _ensure_annotation_lists(
        expertise_data.get("annotations"), segmented_data.get("annotations"), source_file=expertise_path
    )

    updated_entries = 0
    for expertise_annotation, minutes_annotation in zip(
        expertise_annotations, minutes_annotations
    ):
        updated_entries += _sync_annotation(expertise_annotation, minutes_annotation)

    if updated_entries == 0:
        print(f"⏩ {segmented_path.name}: no topic fields needed updating")
        return 0

    if dry_run:
        print(
            f"DRY RUN: would update {updated_entries} minute entries in {segmented_path.name}"
        )
        return updated_entries

    output_path = output_dir / segmented_path.name
    _save_json(output_path, segmented_data)
    print(f"✅ Updated {updated_entries} minute entries in {output_path}")
    return updated_entries


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Copy topics_discussed from expertise annotations into segmented minutes outputs."
        )
    )
    parser.add_argument(
        "--expertise-dir",
        type=Path,
        default=Path("generated_transcripts") / "expertise_topic_annotations",
        help="Directory containing expertise_topic_annotations JSON files.",
    )
    parser.add_argument(
        "--segmented-dir",
        type=Path,
        default=Path("generated_transcripts") / "segmented_minutes",
        help="Directory containing segmented minutes JSON files to patch.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write patched minutes files (defaults to --segmented-dir).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report planned updates without writing files.",
    )

    args = parser.parse_args()
    output_dir = args.output_dir or args.segmented_dir

    expertise_files = sorted(p for p in args.expertise_dir.glob("*.json") if p.is_file())
    if not expertise_files:
        raise SystemExit("No expertise annotation files found.")

    total_updates = 0
    for expertise_path in expertise_files:
        total_updates += _process_file(
            expertise_path,
            args.segmented_dir,
            output_dir,
            dry_run=args.dry_run,
        )

    print(f"Finished. Updated {total_updates} minute entries across {len(expertise_files)} files.")


if __name__ == "__main__":
    main()
