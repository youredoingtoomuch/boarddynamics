#!/usr/bin/env python3
"""
For every JSON in generated_transcripts:

1. Parse transcript or annotation entries into sentences.
2. Embed all sentences with the local GIST embedding model.
3. Build a Parquet file with:
   - transcript (filename)
   - base_file (source transcript for annotations)
   - insert_index (optional int for segmented annotations)
   - sentence (string)
   - entry_idx (int)
   - sent_idx (int within entry)
   - row_index (int, monotonically increasing across all rows)
   - embedding (list[float])
4. Apply PaCMAP (2D) on embeddings.
5. Run K-Means on the 2D coordinates with 50 clusters.
6. Add columns:
   - pacmap_x, pacmap_y
   - cluster (K-Means labels)
7. Compute cluster frequency summary JSON (cluster_label_frequencies.json by default).
8. Write to Parquet and print:
   - number of clusters
   - first 5 rows (without embedding).

Use --training to pull data from segmented annotation folders created by the
orchestration scripts plus the base simple runs.

Use --minutes to embed minutes JSON files in generated_transcripts/minutes_transcripts.
Combine --minutes with --training to embed synthetic minutes produced by
segmented_to_minutes.py and to_minutes.py under
boardanalysis/segmented_minutes and boardanalysis/simple_runs_minutes.

Use --all to process both raw transcripts and minutes transcripts (equivalent
to running with and without --minutes). Combine --all with --training to
process both training and minutes-training payloads.

Use --add to append embeddings for newly added transcripts to an existing
Parquet file, recomputing PaCMAP projections, clusters, and label frequencies
for the combined dataset.
"""

import argparse
import os
import re
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import pacmap
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer

# ---------------- Config ----------------
RAW_TRANSCRIPTS_DIR = Path("generated_transcripts") / "raw_transcripts"
MINUTES_TRANSCRIPTS_DIR = Path("generated_transcripts") / "minutes_transcripts"
INPUT_DIR = RAW_TRANSCRIPTS_DIR
OUTPUT_PARQUET = Path("sentence_embeddings_with_clusters.parquet")
OUTPUT_CLUSTER_FREQ = Path(os.getenv("CLUSTER_FREQUENCIES", "cluster_label_frequencies.json"))

TRAINING_DIRS: Tuple[Path, ...] = (
    Path("generated_transcripts") / "redundancy_focus_annotations",
    Path("generated_transcripts") / "importance_valence_annotations",
    Path("generated_transcripts") / "expertise_topic_annotations",
    Path("generated_transcripts") / "simple_runs",
)

MINUTES_DIRS: Tuple[Path, ...] = (
    Path("generated_transcripts") / "segmented_minutes",
    Path("generated_transcripts") / "simple_runs_minutes",
)
SEGMENTED_MINUTES_DIR = MINUTES_DIRS[0]

EMBEDDING_MODEL = "avsolatorio/GIST-Embedding-v0"
BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "64"))

# ---------------- Helpers ----------------
def list_candidate_jsons(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    return sorted([p for p in path.glob("*.json") if p.is_file()])


def _ensure_minutes_suffix(base_file: str) -> str:
    """Append the `_minutes` marker to a JSON filename when missing.

    Segmented minutes payloads should always point back to the minutes variant
    of a simple run (e.g., `*_minutes.json`). When this helper encounters a
    base or source filename without the marker, it inserts `_minutes` before
    the `.json` extension.
    """

    if "_minutes" in base_file:
        return base_file

    stem, ext = os.path.splitext(base_file)
    if ext == ".json":
        return f"{stem}_minutes{ext}"

    return f"{base_file}_minutes"


def _update_base_file_fields(payload: Any) -> bool:
    changed = False

    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in {"base_file", "source_file"} and isinstance(value, str):
                updated_value = _ensure_minutes_suffix(value)
                if updated_value != value:
                    payload[key] = updated_value
                    changed = True

            if isinstance(value, (dict, list)):
                changed = _update_base_file_fields(value) or changed

    elif isinstance(payload, list):
        for item in payload:
            if isinstance(item, (dict, list)):
                changed = _update_base_file_fields(item) or changed

    return changed


def normalize_segmented_minutes_base_files(directory: Path = SEGMENTED_MINUTES_DIR) -> None:
    if not directory.exists():
        return

    for json_file in sorted(directory.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        if _update_base_file_fields(data):
            json_file.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(f"Updated base_file/source_file entries in {json_file}")


def normalize_simple_minutes_source_files(directory: Path = MINUTES_DIRS[1]) -> None:
    if not directory.exists():
        return

    for json_file in sorted(directory.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        source_file = data.get("source_file")
        if not isinstance(source_file, str):
            continue

        updated_source = _ensure_minutes_suffix(source_file)
        if updated_source == source_file:
            continue

        data["source_file"] = updated_source
        json_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Updated source_file in {json_file}")


def gather_training_files() -> List[Path]:
    files: List[Path] = []
    for directory in TRAINING_DIRS:
        files.extend(list_candidate_jsons(directory))
    return sorted(set(files))


def gather_minutes_files() -> List[Path]:
    files: List[Path] = []
    for directory in MINUTES_DIRS:
        files.extend(list_candidate_jsons(directory))
    return sorted(set(files))


def gather_minutes_transcripts() -> List[Path]:
    return list_candidate_jsons(MINUTES_TRANSCRIPTS_DIR)


def get_entries_list(data: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    if isinstance(data.get("transcript"), list):
        return data["transcript"]
    if isinstance(data.get("entries"), list):
        return data["entries"]
    return None


def count_entries_in_payload(data: Dict[str, Any]) -> int:
    entries = get_entries_list(data)
    if isinstance(entries, list):
        return len(entries)

    annotations = data.get("annotations")
    if isinstance(annotations, list):
        count = 0
        for ann in annotations:
            if isinstance(ann, dict) and isinstance(ann.get("entries"), list):
                count += len(ann["entries"])
            else:
                count += 1
        return count

    minutes_block = data.get("minutes")
    if isinstance(minutes_block, list):
        return len(minutes_block)

    minute_entries = data.get("minute_entries")
    if isinstance(minute_entries, list):
        return len(minute_entries)

    return 0

ABBREVIATION_ENDINGS = {"dr.", "mr.", "ms.", "mrs.", "prof.", "ts."}


def _is_abbreviation(segment: str) -> bool:
    trimmed = segment.rstrip('"\'”’)]}').rstrip()
    if not trimmed:
        return False
    last_token = trimmed.split()[-1]
    return last_token.lower() in ABBREVIATION_ENDINGS


def split_into_sentences(text: str) -> List[str]:
    """
    Sentence splitter using . ? ! ; as delimiters while protecting
    common abbreviations and very short fragments.
    Keeps punctuation attached to the sentence.
    """
    text = text.replace("\n", " ").strip()
    if not text:
        return []

    sentences: List[str] = []
    start = 0
    for idx, char in enumerate(text):
        if char not in ".?!;":
            continue

        candidate = text[start : idx + 1]
        if len(candidate.strip()) < 15:
            continue
        if char == "." and _is_abbreviation(candidate):
            continue

        sentences.append(candidate.strip())
        start = idx + 1

    remainder = text[start:].strip()
    if remainder:
        sentences.append(remainder)

    return sentences

def load_embedding_model() -> SentenceTransformer:
    print(f"Loading embedding model: {EMBEDDING_MODEL} ...")
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_all(model: SentenceTransformer, texts: List[str], batch_size: int = BATCH_SIZE) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    print(f"Embedding {len(texts)} sentences with {EMBEDDING_MODEL} ...")
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True)
    return np.array(embeddings, dtype=np.float32)


def _write_cluster_frequencies(labels: np.ndarray) -> None:
    if labels.size == 0:
        return

    total_sentences = int(labels.size)
    label_counts = pd.Series(labels).value_counts().to_dict()
    total_labels = len(label_counts)
    baseline = total_sentences / total_labels if total_labels else 1

    stats = []
    for cluster, count in sorted(label_counts.items(), key=lambda kv: kv[0]):
        relative_frequency = count / baseline if baseline else 0.0
        stats.append(
            {
                "cluster": int(cluster),
                "count_sentences_with_label": int(count),
                "relative_frequency": float(relative_frequency),
            }
        )

    payload = {
        "total_sentences": total_sentences,
        "total_labels": total_labels,
        "label_statistics": stats,
    }

    OUTPUT_CLUSTER_FREQ.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote cluster frequencies to {OUTPUT_CLUSTER_FREQ}")

# ---------------- Main ----------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Embed transcript and annotation sentences.")
    parser.add_argument(
        "files",
        nargs="*",
        help="Optional specific transcript JSON files to embed (defaults to all in the input directory).",
    )
    parser.add_argument(
        "-f",
        "--files",
        dest="flag_files",
        nargs="*",
        help="Optional specific transcript JSON files to embed (defaults to all in the input directory).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=INPUT_DIR,
        help=(
            "Directory of raw transcript JSON files (default: generated_transcripts/raw_transcripts). "
            "Ignored when --training is set."
        ),
    )
    parser.add_argument(
        "--training",
        action="store_true",
        help="Include segmented annotations and simple runs for training embeddings.",
    )
    parser.add_argument(
        "--minutes",
        action="store_true",
        help=(
            "Embed minutes JSON files from generated_transcripts/minutes_transcripts. "
            "Combine with --training to embed synthetic minutes produced by "
            "segmented_to_minutes.py and to_minutes.py instead."
        ),
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help=(
            "Process both raw transcript JSONs and minutes JSONs. Equivalent to running "
            "without and with --minutes."
        ),
    )
    parser.add_argument(
        "--add",
        action="store_true",
        help=(
            "Append embeddings for new transcripts to the existing parquet and recompute "
            "clustering/labels for the combined dataset."
        ),
    )

    args = parser.parse_args(argv)

    positional_files = list(args.files or [])
    flagged_files = list(args.flag_files or [])

    merged_files: List[str] = []
    for candidate in positional_files + flagged_files:
        if candidate not in merged_files:
            merged_files.append(candidate)

    args.files = merged_files
    return args


def _parse_annotation_payload(data: Dict[str, Any], source_file: str) -> List[Dict[str, Any]]:
    annotations = data.get("annotations")
    if not isinstance(annotations, list):
        return []

    rows: List[Dict[str, Any]] = []
    entry_counter = 0

    for ann_idx, ann in enumerate(annotations):
        base_file = ann.get("base_file") or source_file
        entries_block: Sequence[Dict[str, Any]]

        if isinstance(ann.get("entries"), list):
            entries_block = ann["entries"]
        else:
            entries_block = [ann]

        for block_idx, block in enumerate(entries_block):
            entry = block.get("entry", {}) if isinstance(block, dict) else {}
            content = entry.get("content") if isinstance(entry, dict) else None
            if not isinstance(content, str) or not content.strip():
                continue

            sentences = split_into_sentences(content)
            insert_index = None
            if isinstance(block, dict):
                insert_index = block.get("insert_index") or ann.get("insert_index")
                base_file = block.get("base_file") or base_file

            for sent_idx, sent in enumerate(sentences):
                rows.append(
                    {
                        "transcript": source_file,
                        "base_file": base_file,
                        "insert_index": insert_index,
                        "entry_idx": entry_counter + block_idx,
                        "sent_idx": sent_idx,
                        "sentence": sent,
                        "original_idx": ann_idx,
                    }
                )

        entry_counter += len(entries_block)

    return rows


def _parse_minutes_payload(data: Dict[str, Any], transcript_name: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def _append_minute_rows(
        minutes: Sequence[Any],
        base_file: str,
        entry_offset: int = 0,
        original_idx: Optional[int] = None,
    ) -> None:
        for entry_idx, minute in enumerate(minutes, start=entry_offset):
            minute_text: Optional[str] = None
            insert_index: Optional[int] = None

            if isinstance(minute, dict):
                minute_text = minute.get("minute") if isinstance(minute.get("minute"), str) else None
                insert_index = minute.get("insert_index")
            elif isinstance(minute, str):
                minute_text = minute

            if not minute_text or not minute_text.strip():
                continue

            for sent_idx, sent in enumerate(split_into_sentences(minute_text)):
                rows.append(
                    {
                        "transcript": transcript_name,
                        "base_file": base_file,
                        "insert_index": insert_index,
                        "entry_idx": entry_idx,
                        "sent_idx": sent_idx,
                        "sentence": sent,
                        "original_idx": original_idx,
                    }
                )

    # Simple minutes output from to_minutes.py
    minutes_block = data.get("minutes")
    if isinstance(minutes_block, list):
        base_file = data.get("source_file") or transcript_name
        _append_minute_rows(minutes_block, str(base_file))

    # Segmented minutes output from segmented_to_minutes.py
    annotations_block = data.get("annotations")
    if isinstance(annotations_block, list):
        for ann_idx, annotation in enumerate(annotations_block):
            base_file = annotation.get("base_file") or data.get("source_file") or transcript_name

            minute_entries = annotation.get("minute_entries")
            if isinstance(minute_entries, list):
                _append_minute_rows(
                    minute_entries,
                    str(base_file),
                    entry_offset=ann_idx,
                    original_idx=ann_idx,
                )
                continue

            minute_entry = annotation.get("minute_entry")
            if isinstance(minute_entry, dict):
                _append_minute_rows(
                    [minute_entry],
                    str(base_file),
                    entry_offset=ann_idx,
                    original_idx=ann_idx,
                )

    return rows


def _parse_transcript_entries(data: Dict[str, Any], transcript_name: str) -> List[Dict[str, Any]]:
    entries = get_entries_list(data)
    if not entries:
        return []

    parsed_rows: List[Dict[str, Any]] = []

    for entry_idx, e in enumerate(entries):
        content = e.get("content") if isinstance(e, dict) else None
        if not isinstance(content, str) or not content.strip():
            continue
        sents = split_into_sentences(content)
        for sent_idx, sent in enumerate(sents):
            parsed_rows.append(
                {
                    "transcript": transcript_name,
                    "base_file": transcript_name,
                    "insert_index": None,
                    "entry_idx": entry_idx,
                    "sent_idx": sent_idx,
                    "sentence": sent,
                }
            )

    return parsed_rows


def main():
    args = parse_args()

    existing_df: Optional[pd.DataFrame] = None
    existing_embeddings: Optional[np.ndarray] = None
    existing_transcripts: Set[str] = set()

    if args.add and OUTPUT_PARQUET.exists():
        existing_df = pd.read_parquet(OUTPUT_PARQUET)
        existing_transcripts = set(existing_df.get("transcript", pd.Series(dtype=str)).dropna().unique())
        existing_embeddings = np.array(existing_df["embedding"].tolist(), dtype=np.float32)
        print(
            f"Loaded {len(existing_df)} existing rows from {OUTPUT_PARQUET}. "
            "Existing transcripts will be skipped when embedding new data."
        )
    elif args.add:
        print(f"{OUTPUT_PARQUET} not found; running in full rebuild mode despite --add flag.")

    if args.files:
        if args.training and args.all:
            base_dirs = [*TRAINING_DIRS, *MINUTES_DIRS]
        elif args.training:
            base_dirs = list(TRAINING_DIRS)
        elif args.all:
            base_dirs = [args.input_dir, MINUTES_TRANSCRIPTS_DIR]
        else:
            base_dirs = [MINUTES_TRANSCRIPTS_DIR if args.minutes else args.input_dir]
        files = []
        missing: List[str] = []
        for raw in args.files:
            candidate = Path(raw)
            if not candidate.exists():
                candidate = None
                for base_dir in base_dirs:
                    alternative = base_dir / raw
                    if alternative.exists():
                        candidate = alternative
                        break
            if candidate and candidate.exists():
                if candidate not in files:
                    files.append(candidate)
            else:
                missing.append(raw)
        if missing:
            print("⚠️  Skipping missing files: " + ", ".join(missing))
        target_dir = "selected files"
    elif args.all and args.training:
        normalize_segmented_minutes_base_files()
        normalize_simple_minutes_source_files()
        files = sorted(set(gather_training_files() + gather_minutes_files()))
        target_dir = "training directories + segmented minutes directories"
    elif args.minutes and args.training:
        normalize_segmented_minutes_base_files()
        normalize_simple_minutes_source_files()
        files = gather_minutes_files()
        target_dir = "segmented minutes directories"
    elif args.training:
        files = gather_training_files()
        target_dir = "training directories"
    elif args.all:
        files = sorted(set(list_candidate_jsons(args.input_dir) + gather_minutes_transcripts()))
        target_dir = f"{args.input_dir} + {MINUTES_TRANSCRIPTS_DIR}"
    elif args.minutes:
        files = gather_minutes_transcripts()
        target_dir = str(MINUTES_TRANSCRIPTS_DIR)
    else:
        files = list_candidate_jsons(args.input_dir)
        target_dir = str(args.input_dir)
    if not files:
        print(f"No JSON files found in {target_dir}")
        return

    rows_meta: List[Dict[str, Any]] = []
    all_sentences: List[str] = []
    file_stats: List[Dict[str, Any]] = []

    # 1) Collect all sentences across all transcripts
    for p in files:
        if args.add and p.name in existing_transcripts:
            print(f"Skipping already embedded transcript: {p.name}")
            continue

        data = json.loads(p.read_text(encoding="utf-8"))
        entry_count = count_entries_in_payload(data)

        parsed_rows: List[Dict[str, Any]] = []
        if args.minutes or args.all:
            parsed_rows.extend(_parse_minutes_payload(data, p.name))

        if args.training:
            parsed_rows.extend(_parse_annotation_payload(data, p.name))

        if not parsed_rows:
            parsed_rows.extend(_parse_transcript_entries(data, p.name))

        for row in parsed_rows:
            all_sentences.append(row["sentence"])
            rows_meta.append(row)

        file_stats.append(
            {
                "name": p.name,
                "entries": entry_count,
                "sentences": len(parsed_rows),
            }
        )

    for stat in file_stats:
        print(
            f"Parsed {stat['name']}: entries={stat['entries']}, sentences={stat['sentences']}"
        )

    if not all_sentences:
        print("No sentences found in any transcripts.")
        return

    embed_model = load_embedding_model()

    # 2) Embed all sentences
    new_emb = embed_all(embed_model, all_sentences, BATCH_SIZE)  # shape (n, d)
    if new_emb.shape[0] != len(rows_meta):
        raise RuntimeError("Embedding count does not match sentences count.")

    sentences_per_file: Dict[str, int] = {}
    for row in rows_meta:
        transcript_name = row.get("transcript")
        if transcript_name is None:
            continue
        sentences_per_file[transcript_name] = sentences_per_file.get(transcript_name, 0) + 1

    for stat in file_stats:
        stat["embedded_sentences"] = sentences_per_file.get(stat["name"], 0)
        print(
            f"Embedded {stat['name']}: sentences={stat['embedded_sentences']} (from {stat['sentences']} parsed)"
        )

    combined_meta_records: List[Dict[str, Any]] = []
    combined_embeddings: np.ndarray

    if existing_df is not None and existing_embeddings is not None:
        existing_meta_cols = [
            col
            for col in existing_df.columns
            if col
            not in {
                "pacmap_x",
                "pacmap_y",
                "cluster",
                "row_index",
            }
        ]
        combined_meta_records.extend(existing_df[existing_meta_cols].to_dict(orient="records"))
        combined_embeddings = np.vstack([existing_embeddings, new_emb])
    else:
        combined_embeddings = new_emb

    combined_meta_records.extend(rows_meta)

    # 3) Build DataFrame with embeddings
    df = pd.DataFrame(combined_meta_records)
    df["row_index"] = range(len(df))
    df["embedding"] = [vec.tolist() for vec in combined_embeddings]

    # 4) PaCMAP (2D)
    print("Running PaCMAP...")
    reducer = pacmap.PaCMAP(n_components=2, n_neighbors=10, random_state=42)
    coords = reducer.fit_transform(combined_embeddings)  # (n, 2)
    df["pacmap_x"] = coords[:, 0]
    df["pacmap_y"] = coords[:, 1]

    # 5) K-Means clustering on 2D coords
    print("Running K-Means (k=50)...")
    clusterer = KMeans(n_clusters=50, random_state=42, n_init=10)
    labels = clusterer.fit_predict(coords)
    unique_labels = set(labels)
    print(f"Identified {len(unique_labels)} clusters with K-Means.")

    df["cluster"] = labels

    # 5b) Compute and store cluster frequency statistics
    _write_cluster_frequencies(labels)

    # 6) Write to Parquet
    df.to_parquet(OUTPUT_PARQUET, index=False)
    print(f"Wrote parquet to {OUTPUT_PARQUET}")

    reloaded_df = pd.read_parquet(OUTPUT_PARQUET)
    if len(reloaded_df) != len(df):
        raise RuntimeError(
            f"Parquet row count mismatch after reload: expected {len(df)}, found {len(reloaded_df)}"
        )
    print(f"Reloaded parquet with {len(reloaded_df)} rows to verify write")

    for stat in file_stats:
        written_rows = int(reloaded_df[reloaded_df["transcript"] == stat["name"]].shape[0])
        stat["written_rows"] = written_rows
        print(
            f"Parquet rows for {stat['name']}: entries={stat['entries']}, parsed_sentences={stat['sentences']}, "
            f"embedded_sentences={stat.get('embedded_sentences', 0)}, written_rows={written_rows}"
        )

    # 7) Print number of clusters
    unique_labels = set(labels)
    n_clusters = len(unique_labels)
    print(f"Number of clusters: {n_clusters}")

    # 8) Print first 5 rows without embedding column
    print("First 5 rows (excluding embedding):")
    print(df.drop(columns=["embedding"]).head(5))

if __name__ == "__main__":
    main()

