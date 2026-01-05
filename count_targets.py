#!/usr/bin/env python3
"""
Count distinct target entries (excluding response/context passages) in
`generated_transcripts_with_predictions` JSON files.

Supports both transcript- and minutes-formatted annotations via the
`--minutes` flag, mirroring the CLI style in `embed.py`.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

DEFAULT_DIR = Path("generated_transcripts_with_predictions")

TARGET_KEYS: Tuple[str, ...] = (
    "insert_index",
    "index",
    "entry_idx",
    "entry_index",
    "position",
)


def list_candidate_jsons(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    return sorted([p for p in path.glob("*.json") if p.is_file()])


def _to_int(raw: Any) -> Optional[int]:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return int(raw)
    if isinstance(raw, str) and raw.strip().lstrip("-+").isdigit():
        try:
            return int(raw.strip())
        except ValueError:
            return None
    return None


def resolve_index(block: Dict[str, Any]) -> Optional[int]:
    for key in TARGET_KEYS:
        if key in block:
            resolved = _to_int(block.get(key))
            if resolved is not None:
                return resolved
    return None


def entry_text(entry: Dict[str, Any], *, minutes: bool) -> Optional[str]:
    for key in ("minute", "content", "text") if minutes else ("content", "text", "minute"):
        value = entry.get(key)
        if isinstance(value, str):
            return value
    return None


def build_entry_key(
    base_file: Optional[str],
    idx: Optional[int],
    text: Optional[str],
    fallback: str,
) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    key_base = base_file or fallback
    return (key_base, idx, text)


def target_entries_from_annotation(
    ann: Dict[str, Any],
    *,
    minutes: bool,
    fallback_base: str,
) -> Iterable[Tuple[Optional[str], Optional[int], Optional[str]]]:
    base_file = ann.get("base_file") or ann.get("source_file") or fallback_base

    if minutes:
        minute_entry = ann.get("minute_entry")
        if isinstance(minute_entry, dict):
            idx = resolve_index(minute_entry) or resolve_index(ann)  # type: ignore[arg-type]
            text = entry_text(minute_entry, minutes=True)
            yield build_entry_key(base_file, idx, text, fallback_base)
        return

    single_entry = ann.get("entry")
    if isinstance(single_entry, dict):
        idx = resolve_index(single_entry) or resolve_index(ann)  # type: ignore[arg-type]
        text = entry_text(single_entry, minutes=False)
        yield build_entry_key(base_file, idx, text, fallback_base)

    entries = ann.get("entries")
    if not isinstance(entries, list):
        return

    for item in entries:
        if not isinstance(item, dict):
            continue
        if item.get("is_response") is True:
            continue
        is_annotated = item.get("is_annotated")
        if is_annotated is False:
            continue

        entry_block = item.get("entry") if isinstance(item.get("entry"), dict) else None
        if not entry_block and "entry" not in item:
            entry_block = item

        if not isinstance(entry_block, dict):
            continue

        idx = resolve_index(entry_block) or resolve_index(item)  # type: ignore[arg-type]
        text = entry_text(entry_block, minutes=False)
        yield build_entry_key(base_file, idx, text, fallback_base)


def count_targets(path: Path, *, minutes: bool) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))

    targets: Set[Tuple[Optional[str], Optional[int], Optional[str]]] = set()

    annotations = data.get("annotations")
    if isinstance(annotations, list):
        for ann in annotations:
            if not isinstance(ann, dict):
                continue
            for key in target_entries_from_annotation(
                ann, minutes=minutes, fallback_base=path.name
            ):
                targets.add(key)
    else:
        entries_key = "minutes" if minutes else "transcript"
        entries = data.get(entries_key) or data.get("entries")
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                idx = resolve_index(entry)
                text = entry_text(entry, minutes=minutes)
                targets.add(build_entry_key(None, idx, text, path.name))

    return len(targets)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Count distinct target entries per JSON in generated_transcripts_with_predictions"
        )
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_DIR),
        help="File or directory of JSON files (defaults to generated_transcripts_with_predictions)",
    )
    parser.add_argument(
        "--minutes",
        action="store_true",
        help="Treat annotations as minutes-formatted (minute_entry/context_minutes).",
    )
    args = parser.parse_args(argv)

    source = Path(args.path)
    files = list_candidate_jsons(source)
    if not files:
        print(f"No JSON files found under {source}")
        return

    for file in files:
        try:
            count = count_targets(file, minutes=args.minutes)
        except json.JSONDecodeError:
            print(f"{file.name}: failed to parse JSON")
            continue
        except UnicodeDecodeError:
            print(f"{file.name}: failed to decode file as UTF-8")
            continue
        print(f"{file.name}: {count} distinct target entries")


if __name__ == "__main__":
    main()
