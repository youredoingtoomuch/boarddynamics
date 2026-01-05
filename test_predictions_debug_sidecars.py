#!/usr/bin/env python3
"""
Generate debug sidecars for influence and weighted future sentiment
using already-produced prediction JSON files.

The script walks ``generated_transcripts_with_predictions`` (or a custom
``--input-dir``) and emits two sidecars per source JSON:
``<stem>.influence.debug.json`` and ``<stem>.wfs.debug.json``. It relies
solely on the stored before/after passages and prediction metadata and
never re-computes embeddings. Weighting rules mirror the ones in
``embed_merged2.py`` so the resulting sidecars align with the production
pipeline while remaining lightweight for offline inspection.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import embed_merged2

DEFAULT_INPUT_DIR = Path("generated_transcripts_with_predictions")
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_DIR


NeighborBlock = Dict[str, Iterable[Dict[str, Any]]]
EntryList = List[Dict[str, Any]]


def _get_text_value(entry: Dict[str, Any], text_field: str) -> Optional[str]:
    for candidate in (text_field, "content", "minute"):
        value = embed_merged2._get_entry_text(entry, candidate)
        if isinstance(value, str):
            return value
    return None


def _neighbor_texts(neighbors: NeighborBlock) -> Dict[str, List[Dict[str, Any]]]:
    def _extract_block(block: Optional[Iterable[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        if not block:
            return []
        extracted: List[Dict[str, Any]] = []
        for item in block:
            if not isinstance(item, dict):
                continue
            extracted.append(
                {
                    "entry_idx": item.get("entry_idx"),
                    "speaker": item.get("speaker"),
                    "text": item.get("text"),
                }
            )
        return extracted

    return {
        "before": _extract_block(neighbors.get("before")),
        "after": _extract_block(neighbors.get("after")),
    }


def _resolve_entries(payload: Dict[str, Any]) -> Tuple[str, EntryList]:
    text_field = str(payload.get("text_field") or "content")
    if isinstance(payload.get("entries"), list):
        return text_field, list(payload["entries"])

    for key in ("transcript", "minutes", "records"):
        if isinstance(payload.get(key), list):
            return text_field, list(payload[key])

    return text_field, []


def _future_component_weights(
    entries: Sequence[Dict[str, Any]],
    idx: int,
    text_field: str,
) -> Tuple[List[Dict[str, Any]], float]:
    current = entries[idx]
    speaker_tokens = set(embed_merged2._tokenize_words(current.get("speaker", "")))
    max_idx = min(len(entries), idx + embed_merged2.FUTURE_SENTIMENT_WINDOW + 1)
    components: List[Dict[str, Any]] = []
    total_weight = 0.0

    for offset, future_idx in enumerate(range(idx + 1, max_idx), start=1):
        future = entries[future_idx]
        future_text = _get_text_value(future, text_field)
        if future_text is None:
            continue

        future_score = future.get("predicted_sentiment_score")
        if future_score is None:
            continue

        weight = 1.0 / float(offset)
        future_tokens = set(embed_merged2._tokenize_words(future_text))
        if speaker_tokens and future_tokens.intersection(speaker_tokens):
            if current.get("speaker") and future.get("speaker"):
                weight = embed_merged2.NAME_PRESENT_WEIGHT / float(offset)
            else:
                weight = embed_merged2.NAME_ABSENT_WEIGHT / float(offset)

        total_weight += weight
        components.append(
            {
                "future_index": future_idx,
                "entry_idx": future.get("entry_idx", future.get("index")),
                "speaker": future.get("speaker"),
                text_field: future_text,
                "predicted_sentiment_score": future_score,
                "weight": weight,
            }
        )

    return components, total_weight


def _build_wfs_debug(entries: EntryList, text_field: str) -> List[Dict[str, Any]]:
    debug_rows: List[Dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        if "weighted_future_sentiment" not in entry:
            continue

        components, total_weight = _future_component_weights(entries, idx, text_field)
        normalized_components: List[Dict[str, Any]] = []
        for comp in components:
            normalized_components.append(
                {
                    **comp,
                    "relative_weight": comp["weight"] / total_weight if total_weight else None,
                }
            )

        debug_rows.append(
            {
                "index": idx,
                "entry_idx": entry.get("entry_idx", entry.get("index")),
                "original_idx": entry.get("original_idx", entry.get("original_index")),
                text_field: _get_text_value(entry, text_field),
                "weighted_future_sentiment": entry.get("weighted_future_sentiment"),
                "components": normalized_components,
                "neighbor_passages": _neighbor_texts(entry.get("neighbor_passages") or {}),
            }
        )

    return debug_rows


def _build_influence_debug(entries: EntryList, text_field: str) -> List[Dict[str, Any]]:
    debug_rows: List[Dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        if "influence" not in entry and "neighbor_passages" not in entry:
            continue

        debug_rows.append(
            {
                "index": idx,
                "entry_idx": entry.get("entry_idx", entry.get("index")),
                "original_idx": entry.get("original_idx", entry.get("original_index")),
                text_field: _get_text_value(entry, text_field),
                "influence": entry.get("influence"),
                "max_prev_sim": entry.get("max_prev_sim"),
                "neighbor_passages": _neighbor_texts(entry.get("neighbor_passages") or {}),
            }
        )

    return debug_rows


def _list_prediction_files(paths: Sequence[Path], input_dir: Path) -> List[Path]:
    if paths:
        return [p for p in paths if p.is_file() and p.suffix == ".json"]
    return sorted(p for p in input_dir.glob("*.json") if p.is_file())


def build_sidecars_for_file(path: Path) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    text_field, entries = _resolve_entries(payload)

    wfs_rows = _build_wfs_debug(entries, text_field)
    influence_rows = _build_influence_debug(entries, text_field)

    base_name = Path(path.name).stem
    wfs_payload = {
        "source_file": path.name,
        "text_field": text_field,
        "entries": wfs_rows,
    }
    influence_payload = {
        "source_file": path.name,
        "text_field": text_field,
        "entries": influence_rows,
    }
    return base_name, wfs_payload, influence_payload


def write_sidecars(
    *,
    input_dir: Path,
    output_dir: Path,
    files: Optional[Sequence[Path]] = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_files = _list_prediction_files(files or [], input_dir)
    if not resolved_files:
        raise SystemExit(f"No prediction JSON files found in {input_dir}")

    for path in resolved_files:
        base_name, wfs_payload, influence_payload = build_sidecars_for_file(path)

        if wfs_payload["entries"]:
            wfs_out = output_dir / f"{base_name}.wfs.debug.json"
            wfs_out.write_text(
                json.dumps(wfs_payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        if influence_payload["entries"]:
            influence_out = output_dir / f"{base_name}.influence.debug.json"
            influence_out.write_text(
                json.dumps(influence_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate influence and weighted_future_sentiment debug sidecars "
            "from prediction outputs that already contain neighbor passages."
        )
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Optional specific prediction JSON files to process.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing prediction JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Where to write debug sidecars (defaults to the input directory).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    write_sidecars(input_dir=args.input_dir, output_dir=args.output_dir, files=args.paths)


if __name__ == "__main__":
    main()
