"""Add a monotonically increasing ``segment_idx`` to each annotation payload.

This script scans known annotation folders and assigns every annotation a
sequential ``segment_idx`` based solely on its position in the annotations
array (0, 1, 2, ...). The ``base_file`` value is ignored for indexing. After
updating annotation files, it propagates the same indices into the corresponding
``generated_transcripts_with_predictions`` payloads by matching on the relevant
text field (``content`` or ``minute``).
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

ANNOTATION_DIRS = [
    Path("generated_transcripts/segmented_minutes"),
    Path("generated_transcripts/redundancy_focus_annotations"),
    Path("generated_transcripts/expertise_topic_annotations"),
    Path("generated_transcripts/importance_valence_annotations"),
]

WITH_SIMS_ROOT = Path("generated_transcripts_with_predictions")

def add_segment_idx(annotation: dict, segment_idx: int) -> bool:
    """Insert ``segment_idx`` into a single annotation if missing or incorrect.

    Args:
        annotation: Annotation dictionary to update.
        segment_idx: Sequential index to assign (0-based).

    Returns:
        True if the annotation was updated, False otherwise.
    """

    if annotation.get("segment_idx") == segment_idx:
        return False

    annotation["segment_idx"] = segment_idx
    return True


def collect_text_field_values(obj, text_field: str) -> List[str]:
    """Recursively collect string values for the given text field key."""

    values: List[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == text_field and isinstance(value, str):
                values.append(value)
            values.extend(collect_text_field_values(value, text_field))
    elif isinstance(obj, list):
        for item in obj:
            values.extend(collect_text_field_values(item, text_field))
    return values


def build_text_segment_map(annotations: Sequence[dict], text_field: str) -> Tuple[Dict[str, int], List[str]]:
    """Create a mapping from text content to ``segment_idx`` for the annotations."""

    mapping: Dict[str, int] = {}
    errors: List[str] = []

    for idx, annotation in enumerate(annotations):
        segment_idx_val = annotation.get("segment_idx")
        if segment_idx_val is None:
            errors.append(f"Annotation #{idx} missing segment_idx; skipping text mapping")
            continue

        for value in collect_text_field_values(annotation, text_field):
            if value in mapping and mapping[value] != segment_idx_val:
                errors.append(
                    f"Conflicting segment_idx for text '{value[:40]}...' in annotation #{idx}"
                )
                continue
            mapping[value] = segment_idx_val

    return mapping, errors


def find_with_sims_file(annotation_path: Path) -> Tuple[Path | None, List[str]]:
    """Locate the matching with_sims file for a given annotation file name."""

    target_name = annotation_path.name.replace(".json", ".with_sims.json")
    matches = list(WITH_SIMS_ROOT.rglob(target_name))

    if not matches:
        return None, [f"No with_sims file found for {annotation_path.name}"]
    if len(matches) > 1:
        return None, [f"Multiple with_sims files found for {annotation_path.name}: {matches}"]

    return matches[0], []


def find_records_list(payload: dict, text_field: str) -> Tuple[List[dict] | None, List[str]]:
    """Identify the list of records containing the specified text field."""

    for value in payload.values():
        if not isinstance(value, list) or not value:
            continue
        if all(isinstance(item, dict) for item in value) and any(
            text_field in item for item in value
        ):
            return value, []
    return None, [f"Could not locate records list containing text field '{text_field}'"]


def update_with_sims(
    annotation_path: Path, annotations: Sequence[dict], dry_run: bool
) -> Tuple[int, List[str]]:
    """Propagate ``segment_idx`` into the matching ``with_sims`` JSON."""

    with_sims_path, path_errors = find_with_sims_file(annotation_path)
    if with_sims_path is None:
        return 0, path_errors

    with with_sims_path.open("r", encoding="utf-8") as f:
        with_sims_payload = json.load(f)

    text_field = with_sims_payload.get("text_field")
    if not isinstance(text_field, str):
        return 0, path_errors + [f"with_sims file {with_sims_path} missing text_field"]

    records, record_errors = find_records_list(with_sims_payload, text_field)
    if records is None:
        return 0, path_errors + record_errors

    mapping, mapping_errors = build_text_segment_map(annotations, text_field)
    updated = 0

    for record in records:
        text_value = record.get(text_field)
        if text_value is None:
            continue
        mapped_value = mapping.get(text_value)
        if mapped_value is None:
            continue
        if record.get("segment_idx") != mapped_value:
            record["segment_idx"] = mapped_value
            updated += 1

    errors = path_errors + record_errors + mapping_errors

    if updated and not dry_run:
        with with_sims_path.open("w", encoding="utf-8") as f:
            json.dump(with_sims_payload, f, ensure_ascii=False, indent=2)
            f.write("\n")

    return updated, errors


def process_file(path: Path, dry_run: bool) -> Tuple[int, int, List[str]]:
    """Process an annotation file and the matching ``with_sims`` payload.

    Args:
        path: JSON file to update.
        dry_run: If True, do not write changes back to disk.

    Returns:
        A tuple of (annotation updates, with_sims updates, list of errors).
    """

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    annotations = payload.get("annotations")
    if not isinstance(annotations, list):
        return 0, 0, [f"File {path} missing 'annotations' list"]

    updated_count = 0
    errors: List[str] = []

    for idx, annotation in enumerate(annotations):
        if add_segment_idx(annotation, idx):
            updated_count += 1

    if updated_count and not dry_run:
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")

    with_sims_updated, with_sims_errors = update_with_sims(
        path, annotations, dry_run
    )

    return updated_count, with_sims_updated, errors + with_sims_errors


def iter_annotation_files() -> Iterable[Path]:
    """Yield all JSON files beneath the configured annotation directories."""

    for root in ANNOTATION_DIRS:
        if not root.exists():
            continue
        yield from root.rglob("*.json")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add sequential segment_idx values to annotation payloads.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan files and report changes without modifying any files.",
    )
    args = parser.parse_args()

    total_annotation_updates = 0
    total_with_sims_updates = 0
    all_errors: List[str] = []

    for path in iter_annotation_files():
        annotation_updates, with_sims_updates, errors = process_file(
            path, dry_run=args.dry_run
        )
        total_annotation_updates += annotation_updates
        total_with_sims_updates += with_sims_updates
        all_errors.extend(errors)
        if annotation_updates:
            action = "would update" if args.dry_run else "updated"
            print(f"{action} {annotation_updates} annotation(s) in {path}")
        if with_sims_updates:
            action = "would update" if args.dry_run else "updated"
            print(
                f"{action} {with_sims_updates} record(s) in matching with_sims file for {path.name}"
            )

    if all_errors:
        print("\nEncountered issues:")
        for err in all_errors:
            print(f"- {err}")

    print(
        f"\nSegment indexing complete. {'No changes made (dry-run).' if args.dry_run else ''}"
    )
    print(f"Annotations updated: {total_annotation_updates}")
    print(f"with_sims records updated: {total_with_sims_updates}")


if __name__ == "__main__":
    main()
