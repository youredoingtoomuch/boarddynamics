#!/usr/bin/env python3
"""Apply label revisions to merged embed outputs.

This script reads a label-revision JSON array produced by ``labelrevision.py``
and applies approved changes to the merged embed outputs written by
``embed_merged2.py``. Each revision row must contain ``file`` and
``entry_index`` fields plus a single construct key (e.g., ``focus`` or
``response_valence_triggered``). When ``change_recommended`` is truthy, the
script updates the matching entry within the target ``.with_sims.json`` file
inside the output directory.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional

OUTPUT_DIR = Path("generated_transcripts_with_predictions")

REVISION_SKIP_FIELDS = {"file", "entry_index", "change_recommended", "text"}


def normalize_index(value: Any) -> Any:
    """Return a comparable index value.

    ``entry_index`` fields are typically integers, but the revision output may
    serialise them as strings. Converting to ``int`` when possible makes lookup
    robust across both representations.
    """

    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def collect_revisions(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Dict[Any, Dict[str, Any]]]:
    """Group approved revisions by output file and entry index."""

    grouped: Dict[str, Dict[Any, Dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if not isinstance(row, Mapping):
            continue

        file_field = row.get("file")
        entry_index = normalize_index(row.get("entry_index"))
        change_recommended = row.get("change_recommended")

        if not file_field or entry_index is None or not change_recommended:
            continue

        label_updates = {
            key: value
            for key, value in row.items()
            if key not in REVISION_SKIP_FIELDS and value is not None
        }
        if not label_updates:
            continue

        file_key = Path(str(file_field)).name
        entry_updates = grouped[file_key][entry_index]
        entry_updates.update(label_updates)

    return grouped


def resolve_label_field(entry: Mapping[str, Any], label_key: str) -> Optional[str]:
    """Determine which field on the entry should be updated for ``label_key``."""

    if label_key in entry:
        return label_key

    if label_key == "response_valence_triggered" and "response_valence" in entry:
        return "response_valence"
    if label_key == "response_valence" and "response_valence_triggered" in entry:
        return "response_valence_triggered"

    return None


def apply_updates_to_file(file_path: Path, updates: Mapping[Any, Mapping[str, Any]]) -> bool:
    """Apply the provided updates to ``file_path``.

    Returns ``True`` if any changes were written.
    """

    payload = json.loads(file_path.read_text(encoding="utf-8"))
    entries: Optional[MutableMapping[str, Any]] = None
    entry_list: Optional[list] = None

    for field in ("transcript", "minutes"):
        value = payload.get(field)
        if isinstance(value, list):
            entries = payload
            entry_list = value
            break

    if entry_list is None:
        return False

    changed = False
    for entry in entry_list:
        if not isinstance(entry, dict):
            continue
        entry_idx = normalize_index(entry.get("entry_idx", entry.get("index")))
        entry_updates = updates.get(entry_idx)
        if not entry_updates:
            continue

        for label_key, new_value in entry_updates.items():
            target_field = resolve_label_field(entry, label_key)
            if not target_field:
                continue
            if entry.get(target_field) != new_value:
                entry[target_field] = new_value
                changed = True

    if changed and entries is not None:
        file_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revisions", type=Path, required=True, help="Path to label revision JSON array")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory containing embed_merged2.py outputs (default: generated_transcripts_with_predictions)",
    )
    args = parser.parse_args()

    if not args.output_dir.exists():
        raise SystemExit(f"Output directory not found: {args.output_dir}")

    try:
        revision_rows = json.loads(args.revisions.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Failed to parse revisions JSON: {exc}")

    if not isinstance(revision_rows, list):
        raise SystemExit("Revision payload must be a JSON array")

    revisions_by_file = collect_revisions(revision_rows)
    if not revisions_by_file:
        print("No applicable revisions found; nothing to update.")
        return 0

    updated_files = 0
    for file_name, entry_updates in sorted(revisions_by_file.items()):
        target_path = args.output_dir / file_name
        if not target_path.exists():
            print(f"⚠️  Skipping missing file: {file_name}")
            continue
        if apply_updates_to_file(target_path, entry_updates):
            updated_files += 1
            print(f"✅ Applied revisions to {file_name}")
        else:
            print(f"ℹ️  No matching entries found in {file_name}")

    print(f"Done. Updated {updated_files} file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
