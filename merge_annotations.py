#!/usr/bin/env python3
"""Merge base transcripts with annotation insertions.

This script builds fully merged transcripts for both meeting minutes and
standard transcript text. It reads the base simple runs (``simple_runs`` and
``simple_runs_minutes``) and the annotation outputs (``segmented_minutes`` and
all ``*_annotations`` directories), inserts the generated passages into the
correct indices, and writes consolidated files into ``merged_transcripts`` and
``merged_minutes``.

Command-line flags let you merge only the desired corpus or relax embedding
requirements:

* ``--skip-transcripts`` – Do not merge the transcript corpus.
* ``--skip-minutes`` – Do not merge the minutes corpus.
* ``--allow-missing-embeddings`` – Skip the validation that every merged entry
  carries sentence embeddings (useful when embedding parquet is absent or when
  embeddings are intentionally omitted).
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, MutableMapping, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised via missing dependency environments
    np = None

SENTENCE_EMBEDDINGS_PARQUET = Path("sentence_embeddings_with_clusters.parquet")

ROOT = Path("generated_transcripts")
BASE_TRANSCRIPTS = ROOT / "simple_runs"
BASE_MINUTES = ROOT / "simple_runs_minutes"
SEGMENTED_MINUTES = ROOT / "segmented_minutes"
ANNOTATION_DIRS = [
    ROOT / "redundancy_focus_annotations",
    ROOT / "importance_valence_annotations",
    ROOT / "expertise_topic_annotations",
]
OUTPUT_TRANSCRIPTS = ROOT / "merged_transcripts"
OUTPUT_MINUTES = ROOT / "merged_minutes"

PARSER = argparse.ArgumentParser(
    description=(__doc__ or "Merge base transcripts with annotations."),
)
PARSER.add_argument(
    "--skip-transcripts",
    action="store_true",
    help=f"Skip merging transcript corpus ({BASE_TRANSCRIPTS} -> {OUTPUT_TRANSCRIPTS}).",
)
PARSER.add_argument(
    "--skip-minutes",
    action="store_true",
    help=f"Skip merging minutes corpus ({BASE_MINUTES} -> {OUTPUT_MINUTES}).",
)
PARSER.add_argument(
    "--allow-missing-embeddings",
    action="store_true",
    help=(
        "Do not fail when sentence embeddings are absent; merge even if the "
        "embeddings parquet is missing or entries lack embeddings."
    ),
)


@dataclass
class InsertedEntry:
    base_file: str
    insert_index: int
    entry_idx: int | None
    entry: Dict[str, Any]


@dataclass
class AnnotationTarget:
    base_file: str
    insertions: List[InsertedEntry]
    source_file: str
    annotation_index: int


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _entries_key(payload: MutableMapping[str, Any]) -> str:
    if "minutes" in payload:
        return "minutes"
    if "transcript" in payload:
        return "transcript"
    if "entries" in payload:
        return "entries"
    raise ValueError("Unsupported transcript schema: expected 'minutes', 'transcript', or 'entries'.")


def _apply_requested_labels(target: Dict[str, Any], annotation: Dict[str, Any]) -> None:
    for key, value in annotation.items():
        if key.startswith("requested_"):
            target.setdefault(key[len("requested_"):], value)


def _empty_embeddings() -> Any:
    return np.empty((0, 0)) if np is not None else []


def _embedding_size(embeddings: Any) -> int:
    if np is not None:
        return int(getattr(embeddings, "size", 0))
    if not embeddings:
        return 0
    if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], list):
        return sum(len(row) for row in embeddings)
    return len(embeddings)


def _row_count(embeddings: Any) -> int:
    if np is not None:
        return int(getattr(embeddings, "shape", (0,))[0])
    if isinstance(embeddings, list):
        return len(embeddings)
    return 0


def _normalize_rows(arr: Any) -> Any:
    if _embedding_size(arr) == 0:
        return arr
    if np is None:
        normalized = []
        for row in arr:
            norm = math.sqrt(sum(float(v) ** 2 for v in row)) or 1.0
            normalized.append([float(v) / norm for v in row])
        return normalized

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


def _summarize_entry_text(entry: Dict[str, Any]) -> str | None:
    """Extract a best-effort textual summary from an entry for error messages."""

    def _stringify(value: Any) -> str | None:
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list):
            joined = " ".join(str(item) for item in value if str(item).strip())
            return joined.strip() or None
        return None

    for key in (
        "content",
        "minute_entry",
        "text",
        "sentence",
        "utterance",
        "entry_text",
    ):
        summary = _stringify(entry.get(key))
        if summary:
            return summary[:500]

    return None


def _format_entry_error_context(entry: Dict[str, Any], base_file: str | None) -> str:
    metadata = {
        "entry_idx": entry.get("entry_idx"),
        "index": entry.get("index"),
        "insert_index": entry.get("insert_index"),
        "type": entry.get("type"),
        "base_file": entry.get("base_file", base_file),
        "source_file": entry.get("source_file"),
    }
    meta_str = ", ".join(
        f"{key}={value}" for key, value in metadata.items() if value is not None
    )

    summary = _summarize_entry_text(entry)
    summary_str = f"Entry text: {summary}" if summary else "Entry text: <missing>"

    return f"Entry metadata: {meta_str}\n{summary_str}"


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _clamp_sim(values: np.ndarray) -> np.ndarray:
    if np is None:
        def _clamp(val: float) -> float:
            return max(min(val, 1.0), -1.0)

        if isinstance(values, list):
            return [[_clamp(v) for v in row] for row in values]
        return _clamp(values)

    return np.clip(values, -1.0, 1.0)


def _extract_sentence_embeddings(entry: Dict[str, Any]) -> np.ndarray:
    raw_embeddings = entry.get("sentence_embeddings") or []
    if not isinstance(raw_embeddings, list):
        return _empty_embeddings()
    vectors: List[np.ndarray] = []
    for vec in raw_embeddings:
        if np is None:
            arr = [float(v) for v in (vec if isinstance(vec, Iterable) else [vec])]
        else:
            arr = np.asarray(vec, dtype=float)
            if arr.ndim != 1:
                arr = arr.reshape(-1)
        vectors.append(arr)

    if not vectors:
        return _empty_embeddings()

    if np is None:
        return _normalize_rows(vectors)

    return _normalize_rows(np.vstack(vectors))


def _cluster_list(value: Any) -> List[int]:
    if not isinstance(value, list):
        return []
    clusters: List[int] = []
    for item in value:
        try:
            clusters.append(int(item))
        except (TypeError, ValueError):
            continue
    return clusters


def _predicted_one_minus_sim(k: int) -> float:
    if k <= 0:
        return 0.0
    fit_n = 22.529
    fit_a = 4.926e-01
    volume = math.pi ** (fit_n / 2.0) / math.gamma(1.0 + fit_n / 2.0)
    numerator = math.gamma(1.0 + 2.0 / fit_n)
    denominator = (k * volume) ** (2.0 / fit_n)
    return fit_a * (numerator / denominator)


def _normalize_annotation_entries(
    annotation: Dict[str, Any],
    annotation_file: str,
    annotation_index: int,
) -> Tuple[AnnotationTarget | None, int]:
    base_file = annotation.get("base_file")
    if not base_file:
        return None, 0

    annotation_labels: Dict[str, Any] = {}
    _apply_requested_labels(annotation_labels, annotation)

    def _build_entry(
        raw: Dict[str, Any],
        *,
        default_type: str = "target",
        entry_idx: int | None = None,
        apply_segment_idx: bool = False,
    ) -> InsertedEntry:
        insert_index = raw.get("insert_index") or annotation.get("insert_index")
        if insert_index is None:
            raise ValueError(f"Missing insert_index for annotation targeting {base_file} in {annotation_file}")

        entry_content = raw.get("entry") or {}
        entry = dict(entry_content)
        for key, value in raw.items():
            if key in {"entry", "entries", "insert_index"}:
                continue
            if key in entry and entry[key] == value:
                continue
            entry[key] = value

        entry.pop("entries", None)
        entry.setdefault("index", int(insert_index))
        entry.setdefault("source_file", annotation_file)
        entry.setdefault("base_file", base_file)
        if entry_idx is not None:
            entry["entry_idx"] = entry_idx
        entry_type = entry.setdefault("type", default_type)
        if entry_type == "target":
            entry.setdefault("original_index", annotation_index)
        _apply_requested_labels(entry, annotation)
        if apply_segment_idx and "segment_idx" in annotation and "segment_idx" not in entry:
            entry["segment_idx"] = annotation["segment_idx"]
        for key, value in annotation_labels.items():
            entry.setdefault(key, value)
        return InsertedEntry(
            base_file=base_file,
            insert_index=int(insert_index),
            entry_idx=entry_idx,
            entry=entry,
        )

    # Determine whether we have single or multiple inserted entries
    insertions: List[InsertedEntry] = []
    local_entry_idx = 0

    def _next_entry_idx() -> int:
        nonlocal local_entry_idx
        value = local_entry_idx
        local_entry_idx += 1
        return value

    if "entries" in annotation:
        entries: Iterable[Dict[str, Any]] = annotation["entries"]
        for raw in entries:
            entry_type = "followup" if raw.get("is_annotated") is False else "target"
            insertions.append(
                _build_entry(
                    raw,
                    default_type=entry_type,
                    entry_idx=_next_entry_idx(),
                    apply_segment_idx=True,
                )
            )

    elif "minute_entries" in annotation:
        for raw in annotation["minute_entries"]:
            entry_type = "followup" if raw.get("is_annotated") is False else "target"
            insertions.append(
                _build_entry(raw, default_type=entry_type, entry_idx=_next_entry_idx())
            )

    elif "entry" in annotation:
        insertions.append(
            _build_entry(
                annotation["entry"], entry_idx=_next_entry_idx(), apply_segment_idx=True
            )
        )

    elif "minute_entry" in annotation:
        insertions.append(
            _build_entry(annotation["minute_entry"], entry_idx=_next_entry_idx())
        )

    if not insertions:
        return None, 0

    target_original_index = None
    for item in insertions:
        if item.entry.get("type") == "target":
            target_original_index = item.entry.get("original_index")
            break
    if target_original_index is not None:
        for item in insertions:
            if item.entry.get("type") == "followup":
                item.entry["original_index"] = target_original_index

    return (
        AnnotationTarget(
            base_file=base_file,
            insertions=insertions,
            source_file=annotation_file,
            annotation_index=annotation_index,
        ),
        len(insertions),
    )


def _gather_annotations(
    path: Path, *, use_annotation_index_for_entry_idx: bool = False
) -> List[AnnotationTarget]:
    results: List[AnnotationTarget] = []
    if not path.exists():
        return results

    for annotation_file in sorted(path.glob("*.json")):
        entry_counter = 0
        payload = _load_json(annotation_file)
        annotations: Sequence[Dict[str, Any]] = payload.get("annotations", [])
        for idx, annotation in enumerate(annotations):
            entry_offset = idx if use_annotation_index_for_entry_idx else entry_counter
            normalized, insertion_count = _normalize_annotation_entries(
                annotation,
                annotation_file.name,
                idx,
            )
            if normalized:
                normalized.insertions.sort(key=lambda item: item.insert_index)
                for insertion, local_idx in zip(normalized.insertions, range(insertion_count)):
                    insertion.entry_idx = entry_offset + local_idx
                    insertion.entry["entry_idx"] = insertion.entry_idx
                results.append(normalized)
                if not use_annotation_index_for_entry_idx:
                    entry_counter += insertion_count
    return results


def _load_sentence_embeddings() -> Dict[str, Any]:
    try:
        import pandas as pd
    except ImportError:
        print("⚠️ pandas is not available; skipping sentence embedding attachment.")
        return {}

    if not SENTENCE_EMBEDDINGS_PARQUET.is_file():
        print(
            "⚠️ Sentence embeddings parquet missing; merged transcripts will not include"
            f" sentence vectors ({SENTENCE_EMBEDDINGS_PARQUET})."
        )
        return {}

    df = pd.read_parquet(SENTENCE_EMBEDDINGS_PARQUET)

    required_cols = {"transcript", "entry_idx", "sent_idx", "embedding", "sentence"}
    missing = required_cols - set(df.columns)
    if missing:
        raise RuntimeError(
            "Sentence embeddings parquet is missing required columns: " + ", ".join(sorted(missing))
        )

    cluster_cols = [col for col in ("cluster", "cluster_label") if col in df.columns]

    keep_cols = [
        col
        for col in (
            "transcript",
            "entry_idx",
            "sent_idx",
            "embedding",
            "base_file",
            "insert_index",
            "sentence",
            *cluster_cols,
        )
        if col in df.columns
    ]
    df = df[keep_cols]

    if "insert_index" not in df.columns:
        df["insert_index"] = None

    mapping: Dict[str, Any] = {"by_full": {}, "by_partial": {}}

    def _build_embeddings(rows: Iterable[Any]) -> List[Dict[str, Any]]:
        return [
            {
                "sentence": str(row.sentence) if row.sentence is not None else "",
                "embedding": [float(v) for v in row.embedding],
                "cluster": (
                    int(getattr(row, cluster_cols[0]))
                    if cluster_cols and getattr(row, cluster_cols[0], None) is not None
                    else None
                ),
            }
            for row in rows
        ]

    sorted_df = df.sort_values(
        ["transcript", "base_file", "entry_idx", "insert_index", "sent_idx"],
        kind="mergesort",
    )
    for (
        transcript_name,
        base_file,
        entry_idx,
        insert_index,
    ), group in sorted_df.groupby(
        ["transcript", "base_file", "entry_idx", "insert_index"],
        sort=False,
        dropna=False,
    ):
        insert_idx_val = int(insert_index) if insert_index == insert_index else None
        transcript_key = Path(str(transcript_name)).name
        base_key = Path(str(base_file)).name if base_file is not None else None
        if base_key is None:
            continue

        embeddings = _build_embeddings(group.itertuples(index=False))
        full_key = (transcript_key, base_key, int(entry_idx), insert_idx_val)
        mapping["by_full"][full_key] = embeddings

        partial_key = (transcript_key, base_key, int(entry_idx))
        mapping["by_partial"].setdefault(partial_key, []).append(
            (insert_idx_val, embeddings)
        )

    for partial_key, items in mapping["by_partial"].items():
        items.sort(key=lambda pair: (-1 if pair[0] is None else pair[0], pair[0] is None))

    return mapping


def _merge_entries(
    base_entries: Sequence[Dict[str, Any]],
    base_file: str,
    insertions: Sequence[InsertedEntry],
    sentence_embeddings: Dict[str, Any],
    *,
    require_embeddings: bool = True,
) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    insertion_idx = 0

    def _attach_sentence_embeddings(entry: Dict[str, Any]) -> None:
        if not sentence_embeddings:
            return

        transcript_key = entry.get("source_file") or entry.get("base_file")
        if not transcript_key:
            return

        candidates = sentence_embeddings or {}

        entry_idx = entry.get("entry_idx")
        base_key = entry.get("base_file")
        insert_index = entry.get("index", entry.get("insert_index"))

        if entry_idx is None or base_key is None:
            return

        transcript_name = Path(str(transcript_key)).name
        base_name = Path(str(base_key)).name
        full_key = (transcript_name, base_name, int(entry_idx), insert_index)

        embeddings_with_text: List[Dict[str, Any]] | None = candidates.get("by_full", {}).get(full_key)

        should_use_partial = entry.get("source_file") is None or transcript_name == base_name
        if embeddings_with_text is None and should_use_partial:
            partial_key = (base_name, base_name, int(entry_idx))
            candidate_lists = candidates.get("by_partial", {}).get(partial_key)
            if candidate_lists:
                embeddings_with_text = [item for _, group in candidate_lists for item in group]

        if embeddings_with_text is not None:
            entry["sentence_embeddings"] = [row["embedding"] for row in embeddings_with_text]
            entry["sentences"] = [row["sentence"] for row in embeddings_with_text]
            if embeddings_with_text and "cluster" in embeddings_with_text[0]:
                entry["sentence_clusters"] = [row.get("cluster") for row in embeddings_with_text]

    def _ensure_embeddings(entry: Dict[str, Any]) -> None:
        if not require_embeddings:
            return

        entry_type = (entry.get("type") or "base").lower()
        if entry_type not in {"base", "target", "followup"}:
            return

        embeddings = entry.get("sentence_embeddings") or []
        if sentence_embeddings and len(embeddings) == 0:
            transcript_key = entry.get("source_file") or entry.get("base_file")
            transcript_name = Path(str(transcript_key)).name if transcript_key else None
            base_key = entry.get("base_file")
            base_name = Path(str(base_key)).name if base_key else None
            entry_idx = entry.get("entry_idx")
            insert_index = entry.get("index", entry.get("insert_index"))

            full_key = (transcript_name, base_name, int(entry_idx) if entry_idx is not None else None, insert_index)

            partial_key = None
            should_use_partial = entry.get("source_file") is None or transcript_name == base_name
            if should_use_partial:
                partial_key = (base_name, base_name, int(entry_idx) if entry_idx is not None else None)

            raise ValueError(
                "Missing sentence embeddings for "
                f"{entry_type} entry {entry_idx} in {base_file}. "
                f"Checked key {full_key} (source_file={entry.get('source_file')})"
                + (
                    " and partial key " + str(partial_key)
                    if partial_key is not None
                    else ""
                )
                + f" in {SENTENCE_EMBEDDINGS_PARQUET.name}.\n"
                + _format_entry_error_context(entry, base_file)
            )

    for base_index, base_entry in enumerate(base_entries):
        replaced = False
        while insertion_idx < len(insertions) and insertions[insertion_idx].insert_index == base_index:
            entry = insertions[insertion_idx].entry
            entry.setdefault("entry_idx", insertions[insertion_idx].entry_idx)
            _attach_sentence_embeddings(entry)
            _ensure_embeddings(entry)
            merged.append(entry)
            insertion_idx += 1
            replaced = True

        if not replaced:
            entry = dict(base_entry)
            entry.setdefault("base_file", base_file)
            entry.setdefault("entry_idx", base_index)
            entry_type = entry.setdefault("type", "base")
            if entry_type == "base":
                entry["source_file"] = None
            _attach_sentence_embeddings(entry)
            _ensure_embeddings(entry)
            merged.append(entry)

    while insertion_idx < len(insertions):
        entry = insertions[insertion_idx].entry
        entry.setdefault("entry_idx", insertions[insertion_idx].entry_idx)
        _attach_sentence_embeddings(entry)
        _ensure_embeddings(entry)
        merged.append(entry)
        insertion_idx += 1

    for idx, entry in enumerate(merged):
        entry["index"] = idx

    _annotate_entries(merged, base_file, require_base_embeddings=bool(sentence_embeddings))
    return merged


def _compute_max_prev_sim(
    target_idx: int,
    base_file: str,
    entries: Sequence[Dict[str, Any]],
    embeddings_by_idx: Dict[int, np.ndarray],
) -> List[float]:
    target_embeddings = embeddings_by_idx.get(target_idx)
    if target_embeddings is None or _embedding_size(target_embeddings) == 0:
        return []

    base_name = Path(str(base_file)).name if base_file else None
    prev_vectors: List[np.ndarray] = []
    for entry in entries:
        try:
            entry_idx = int(entry.get("index", entry.get("entry_idx")))
        except (TypeError, ValueError):
            continue

        if entry_idx >= target_idx:
            continue

        entry_base = entry.get("base_file") or base_file
        if base_name and Path(str(entry_base)).name != base_name:
            continue

        emb = embeddings_by_idx.get(entry_idx)
        if emb is None or _embedding_size(emb) == 0:
            continue
        prev_vectors.append(emb)

    if not prev_vectors:
        return [0.0 for _ in range(_row_count(target_embeddings))]

    if np is None:
        prev_rows = [row for emb in prev_vectors for row in emb]
        if not prev_rows:
            return [0.0 for _ in range(_row_count(target_embeddings))]

        max_prev: List[float] = []
        for row in target_embeddings:
            sims = [_clamp_sim(sum(a * b for a, b in zip(row, prev))) for prev in prev_rows]
            max_prev.append(max(sims))
        return max_prev

    prev_emb = np.vstack(prev_vectors)
    sims = target_embeddings.dot(prev_emb.T)
    max_prev = np.max(_clamp_sim(sims), axis=1)
    return max_prev.tolist()


def _annotate_entries(
    entries: List[Dict[str, Any]], base_file: str, *, require_base_embeddings: bool = True
) -> None:
    embeddings_by_idx: Dict[int, np.ndarray] = {}
    sentence_counts: Dict[int, int] = {}
    clusters_by_idx: Dict[int, List[int]] = {}
    cum_sentences_map: Dict[int, int] = {}

    rolling_cum = 0
    for entry in entries:
        try:
            entry_idx = int(entry.get("index", entry.get("entry_idx")))
        except (TypeError, ValueError):
            entry_idx = len(sentence_counts)

        embeddings = _extract_sentence_embeddings(entry)
        entry_type = (entry.get("type") or "").lower()
        if entry_type in {"target", "followup"} and _embedding_size(embeddings) == 0:
            raise ValueError(
                f"Missing sentence embeddings for {entry_type} entry {entry_idx} in {base_file}.\n"
                + _format_entry_error_context(entry, base_file)
            )
        if require_base_embeddings and entry_type == "base" and _embedding_size(embeddings) == 0:
            raise ValueError(
                f"Missing sentence embeddings for base entry {entry_idx} in {base_file}.\n"
                + _format_entry_error_context(entry, base_file)
            )
        embeddings_by_idx[entry_idx] = embeddings
        sentence_counts[entry_idx] = _row_count(embeddings)
        clusters_by_idx[entry_idx] = _cluster_list(
            entry.get("sentence_clusters")
            or entry.get("clusters_present")
            or []
        )

        provided_cum = entry.get("cum_sentences")
        if isinstance(provided_cum, (int, float)) and not isinstance(provided_cum, bool):
            rolling_cum = int(provided_cum)
        else:
            rolling_cum += sentence_counts[entry_idx]
        cum_sentences_map[entry_idx] = rolling_cum

    seen_clusters: set[int] = set()
    for entry in entries:
        try:
            entry_idx = int(entry.get("index", entry.get("entry_idx")))
        except (TypeError, ValueError):
            continue

        sentence_clusters = _cluster_list(
            entry.get("sentence_clusters") or clusters_by_idx.get(entry_idx, [])
        )
        stored_new = _cluster_list(entry.get("new_sentence_clusters"))
        new_clusters = stored_new or [
            cluster for cluster in sentence_clusters if cluster not in seen_clusters
        ]
        seen_clusters.update(sentence_clusters)

        cum_value = entry.get("cum_sentences")
        if isinstance(cum_value, (int, float)) and not isinstance(cum_value, bool):
            entry["cum_sentences"] = int(cum_value)
        else:
            entry["cum_sentences"] = cum_sentences_map.get(entry_idx, 0)

        entry["sentence_clusters"] = sentence_clusters
        entry["new_sentence_clusters"] = new_clusters

        if (entry.get("type") or "").lower() != "target":
            continue

        max_prev_sim = entry.get("max_prev_sim")
        if not isinstance(max_prev_sim, list):
            max_prev_sim = _compute_max_prev_sim(
                entry_idx, base_file, entries, embeddings_by_idx
            )
        entry["max_prev_sim"] = max_prev_sim

        target_sentence_count = sentence_counts.get(entry_idx, len(max_prev_sim))
        prev_sentence_count = max(entry["cum_sentences"] - target_sentence_count, 0)
        k = max(1, prev_sentence_count + max(0, target_sentence_count - 1))
        denom = 1.0 - _predicted_one_minus_sim(k)
        embed_sim_raw = float(_mean(max_prev_sim)) if max_prev_sim else None
        if embed_sim_raw is None or denom <= 0.0 or not math.isfinite(denom):
            embed_sim = embed_sim_raw
        else:
            embed_sim = max(min(embed_sim_raw / (denom * 1.4), 1.0), -1.0)

        entry.setdefault("embed_sim_raw", embed_sim_raw)
        entry.setdefault("embed_sim", embed_sim)


def _normalize_keys(value: str | Iterable[str]) -> List[str]:
    if isinstance(value, str):
        return [value]
    return list(value)


def _normalize_base_key(value: str | Path) -> str:
    return Path(str(value)).name


def _merge_directory(
    base_dir: Path,
    output_dir: Path,
    annotation_targets: Sequence[AnnotationTarget],
    *,
    sentence_embeddings: Dict[str, Dict[str, Dict[int, List[Dict[str, Any]]]]] | None = None,
    base_key_transform=lambda p: p.name,
    output_name_builder=None,
    require_embeddings: bool = True,
) -> None:
    if not base_dir.exists():
        print(f"⚠️ Base directory missing, skipping: {base_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    base_to_targets: Dict[str, List[AnnotationTarget]] = {}
    for target in annotation_targets:
        base_key = _normalize_base_key(target.base_file)
        base_to_targets.setdefault(base_key, []).append(target)

    base_key_to_paths: Dict[str, List[Path]] = {}
    for base_path in sorted(base_dir.glob("*.json")):
        for raw_key in _normalize_keys(base_key_transform(base_path)):
            base_key = _normalize_base_key(raw_key)
            base_key_to_paths.setdefault(base_key, []).append(base_path)

    for targets in base_to_targets.values():
        targets.sort(key=lambda item: (item.source_file, item.annotation_index))

    used_targets: set[int] = set()
    merge_stats: List[Dict[str, Any]] = []

    for base_path in sorted(base_dir.glob("*.json")):
        base_file_keys = [
            _normalize_base_key(key) for key in _normalize_keys(base_key_transform(base_path))
        ]
        seen_targets = set()
        targets: List[AnnotationTarget] = []
        for key in base_file_keys:
            for target in base_to_targets.get(key, []):
                if id(target) in seen_targets:
                    continue
                seen_targets.add(id(target))
                targets.append(target)

        if not targets:
            continue

        base_payload_text = base_path.read_text(encoding="utf-8")
        for target in targets:
            used_targets.add(id(target))
            payload = json.loads(base_payload_text)
            key = _entries_key(payload)
            base_entries: Sequence[Dict[str, Any]] = payload.get(key, [])

            merged_entries = _merge_entries(
                base_entries,
                base_path.name,
                target.insertions,
                sentence_embeddings or {},
                require_embeddings=require_embeddings,
            )
            payload[key] = merged_entries
            payload.pop("source_file", None)

            if output_name_builder:
                output_name = output_name_builder(base_path, target)
            else:
                source_stem = Path(target.source_file).stem
                output_name = f"{base_path.stem}__{source_stem}_a{target.annotation_index:03d}.json"

            output_path = output_dir / output_name
            output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                "Merged"
                f" {len(target.insertions)} annotation entries into {output_path}"
            )

            normalized_source = _normalize_base_key(target.source_file)
            actual_count = sum(
                1
                for entry in merged_entries
                if _normalize_base_key(entry.get("source_file") or "") == normalized_source
                and _normalize_base_key(entry.get("base_file") or base_path.name)
                in base_file_keys
            )

            merge_stats.append(
                {
                    "output": output_name,
                    "source_file": normalized_source,
                    "expected": len(target.insertions),
                    "actual": actual_count,
                }
            )

    missing_base_keys = sorted(
        key for key in base_to_targets.keys() if key not in base_key_to_paths
    )
    unused_targets = [
        target
        for target in annotation_targets
        if id(target) not in used_targets
    ]
    count_mismatches = [
        stat for stat in merge_stats if stat["expected"] != stat["actual"]
    ]

    error_messages: List[str] = []
    if missing_base_keys:
        missing_str = ", ".join(missing_base_keys)
        error_messages.append(
            f"Missing base transcript files for annotations: {missing_str}"
        )
    if unused_targets:
        unused_str = ", ".join(
            f"{_normalize_base_key(t.base_file)} from {t.source_file}#{t.annotation_index}"
            for t in unused_targets
        )
        error_messages.append(
            f"Annotation targets not merged because no matching base file was found: {unused_str}"
        )
    if count_mismatches:
        mismatch_lines = [
            f"{stat['output']} expected {stat['expected']} insertions from {stat['source_file']} but found {stat['actual']}"
            for stat in count_mismatches
        ]
        error_messages.append("Insertion count mismatches detected:\n" + "\n".join(mismatch_lines))

    if error_messages:
        raise ValueError("\n".join(error_messages))

    if merge_stats:
        print("Annotation merge counts validated:")
        for stat in merge_stats:
            print(
                f" - {stat['output']}: {stat['actual']} of {stat['expected']} insertions from {stat['source_file']}"
            )


def main(argv: Sequence[str] | None = None) -> None:
    args = PARSER.parse_args(argv)

    sentence_embeddings = _load_sentence_embeddings()
    require_embeddings = not args.allow_missing_embeddings

    # Collect annotations for transcripts (non-minutes)
    transcript_annotations: List[AnnotationTarget] = []
    for directory in ANNOTATION_DIRS:
        transcript_annotations.extend(_gather_annotations(directory))

    # Collect minutes annotations separately
    minutes_annotations = _gather_annotations(
        SEGMENTED_MINUTES, use_annotation_index_for_entry_idx=True
    )

    if not args.skip_transcripts:
        _merge_directory(
            BASE_TRANSCRIPTS,
            OUTPUT_TRANSCRIPTS,
            transcript_annotations,
            sentence_embeddings=sentence_embeddings,
            require_embeddings=require_embeddings,
        )

    if not args.skip_minutes:
        _merge_directory(
            BASE_MINUTES,
            OUTPUT_MINUTES,
            minutes_annotations,
            sentence_embeddings=sentence_embeddings,
            base_key_transform=lambda p: [p.name, p.name.replace("_minutes", "")],
            require_embeddings=require_embeddings,
        )


if __name__ == "__main__":
    main()
