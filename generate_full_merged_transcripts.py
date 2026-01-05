"""Sample merged transcripts and write simplified standard transcripts.

When executed directly, this script selects up to ten files from
``generated_transcripts/merged_transcripts`` and converts them into the
standard transcript schema (``transcript`` list) for easy manual inspection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List, Mapping, MutableMapping

ROOT_DIR = Path(__file__).parent
MERGED_TRANSCRIPTS_DIR = ROOT_DIR / "generated_transcripts" / "merged_transcripts"

# Metadata keys that should not appear in the simplified transcript entries.
EXCLUDED_ENTRY_KEYS = {
    "base_file",
    "entry_idx",
    "original_index",
    "has_new_clusters",
    "index",
    "insert_index",
    "entries",
    "source_file",
    "type",
    "sentence_embeddings",
    "sentences",
    "sentence_clusters",
    "new_sentence_clusters",
    "cum_sentences",
    "max_prev_sim",
    "embed_sim_raw",
    "embed_sim",
}

CONTENT_FALLBACK_KEYS = ("content", "minute", "text", "utterance", "entry_text")


def _load_json(path: Path) -> MutableMapping[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_content(entry: Mapping[str, object]) -> str | None:
    for key in CONTENT_FALLBACK_KEYS:
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def simplify_entry(entry: Mapping[str, object]) -> MutableMapping[str, object]:
    simplified: MutableMapping[str, object] = {
        key: value
        for key, value in entry.items()
        if key not in EXCLUDED_ENTRY_KEYS and key not in CONTENT_FALLBACK_KEYS[1:]
    }

    content = _resolve_content(entry)
    if content is not None:
        simplified.setdefault("content", content)

    return simplified


def to_standard_transcript(payload: Mapping[str, object]) -> MutableMapping[str, object]:
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise ValueError("Merged transcript payload must include an 'entries' list.")

    agenda_items = (
        payload.get("agenda_items")
        or payload.get("agenda")
        or payload.get("agenda_topics")
        or []
    )

    topics_discussed = payload.get("topics_discussed")

    standard_payload: MutableMapping[str, object] = {
        "board": payload.get("board"),
        "agenda_index": payload.get("agenda_index", 0),
        "agenda_items": agenda_items,
        "transcript": [simplify_entry(entry) for entry in entries],
    }

    if topics_discussed is not None:
        standard_payload["topics_discussed"] = topics_discussed

    return standard_payload


def write_standard_transcript(merged_path: Path, output_dir: Path) -> Path:
    payload = _load_json(merged_path)
    standard_payload = to_standard_transcript(payload)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{merged_path.stem}_standard.json"
    output_path.write_text(
        json.dumps(standard_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path


def sample_and_write(
    *,
    input_dir: Path = MERGED_TRANSCRIPTS_DIR,
    output_dir: Path = ROOT_DIR,
    sample_size: int = 10,
) -> List[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(
            f"Merged transcript directory not found: {input_dir.resolve()}"
        )

    merged_files = sorted(input_dir.glob("*.json"))
    if not merged_files:
        raise FileNotFoundError(
            f"No merged transcript files found in {input_dir.resolve()}"
        )

    selected_files = merged_files[:sample_size]
    return [write_standard_transcript(path, output_dir) for path in selected_files]


def _parse_args(args: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate simplified transcript samples from merged transcripts.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=MERGED_TRANSCRIPTS_DIR,
        help="Directory containing merged transcript JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR,
        help="Directory where simplified transcript files will be written.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10,
        help="Number of merged transcript files to convert (default: 10).",
    )
    return parser.parse_args(args)


def main(argv: Iterable[str] | None = None) -> None:
    args = _parse_args(argv)
    outputs = sample_and_write(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        sample_size=args.sample_size,
    )

    for path in outputs:
        print(f"Wrote standard transcript: {path}")


if __name__ == "__main__":
    main()
