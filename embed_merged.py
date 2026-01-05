#!/usr/bin/env python3
"""
Embed merged transcripts produced by merge_annotations.py.

Unlike embed.py, this script assumes each JSON already contains the combined
base and annotation entries. It pulls precomputed sentence-level embeddings
from ``sentence_embeddings_with_clusters.parquet`` (built by genembeds.py)
and attaches per-entry similarity, cluster novelty, and focus metrics. Entry
lookups use the merged transcript's "source_file" metadata plus:

- targets/followups: match the composite key ``(entry_idx, original_idx)``
  (or ``original_index``); both values must line up between the merged JSON
  and the parquet rows before an embedding is reused.
- base entries: match ``entry_idx``/``index``

Followup influence comparisons also respect the composite key so that only
future rows tied to the same ``original_idx`` contribute to similarity and
row-index recovery diagnostics.
"""
import argparse
import json
import math
import os
import pickle
import re
from collections import Counter
from math import gamma, pi
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

DEFAULT_INPUT_DIR = Path(
    os.getenv("EMBED_MERGED_INPUT_DIR", "generated_transcripts/merged_transcripts")
)
DEFAULT_MINUTES_INPUT_DIR = Path(
    os.getenv("EMBED_MERGED_MINUTES_INPUT_DIR", "generated_transcripts/merged_minutes")
)
DEFAULT_OUTPUT_DIR = Path(
    os.getenv("EMBED_MERGED_OUTPUT_DIR", os.getenv("EMBED_OUTPUT_DIR", "generated_transcripts_with_predictions"))
)
DEFAULT_PARQUET = Path(
    os.getenv("EMBED_MERGED_PARQUET", "sentence_embeddings_with_clusters.parquet")
)
DEFAULT_CLUSTER_FREQ = Path(
    os.getenv("EMBED_MERGED_CLUSTER_FREQ", "cluster_label_frequencies.json")
)

WORD_RE = re.compile(r"[A-Za-z0-9]+")
SENTIMENT_VALUE_MAP = {"negative": -1, "neutral": 0, "positive": 1}
FUTURE_SENTIMENT_WINDOW = 5
NAME_PRESENT_WEIGHT = 1.5
NAME_ABSENT_WEIGHT = 0.5

DEBUG_MODE = False

ORDER_MAP: Dict[str, Dict[str, int]] = {
    "expertise": {
        "mistake": 0,
        "vague": 0,
        "reasonable": 1,
        "incisive": 2,
        "domain_expert": 2,
    }
}
EXPERTISE_MAP = ORDER_MAP["expertise"]

DEFAULT_SENTIMENT_MODEL_PATH = Path(
    os.getenv("SENTIMENT_MODEL_PATH", "xgb_target_sentiment_model.joblib")
)
DEFAULT_SENTIMENT_ENCODER_PATH = Path(
    os.getenv("SENTIMENT_ENCODER_PATH", "xgb_target_sentiment_label_encoder.joblib")
)
SENTIMENT_MODEL_PATH = DEFAULT_SENTIMENT_MODEL_PATH
SENTIMENT_ENCODER_PATH = DEFAULT_SENTIMENT_ENCODER_PATH
MINUTES_SENTIMENT_MODEL_PATH = Path(
    os.getenv("SENTIMENT_MODEL_PATH_MINUTES", "xgb_target_sentiment_model_minutes.joblib")
)
MINUTES_SENTIMENT_ENCODER_PATH = Path(
    os.getenv(
        "SENTIMENT_ENCODER_PATH_MINUTES",
        "xgb_target_sentiment_label_encoder_minutes.joblib",
    )
)
SENTENCE_MODEL_NAME = os.getenv(
    "SENTIMENT_SENTENCE_MODEL", "avsolatorio/GIST-Embedding-v0"
)
DBPEDIA_INDEX_PATH = Path(os.getenv("DBPEDIA_INDEX_PATH", "dbpedia_terms_index.pkl"))
MERGED_EVAL_RE = re.compile(r"merged_eval(\d+)\.json$")

_FIT_N = 22.529
_FIT_A = 4.926e-01

_FINANCE_AUTOMATON = None
_FINANCE_METADATA: Optional[list] = None
_EXPERTISE_PRED_MAP: Dict[str, int] = {}

_SENTENCE_MODEL: Optional[SentenceTransformer] = None
_SENTIMENT_CLASSIFIER = None
_SENTIMENT_ENCODER = None


def _Vn(n: float) -> float:
    return pi ** (n / 2.0) / gamma(1.0 + n / 2.0)


def predicted_one_minus_sim(k: int) -> float:
    """Predicted (1 - sim) using the fitted scaling law."""

    if k <= 0:
        return 0.0
    n = _FIT_N
    A = _FIT_A
    Vn = _Vn(n)
    return A * (gamma(1.0 + 2.0 / n) / ((k * Vn) ** (2.0 / n)))


def list_candidate_jsons(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    return sorted([p for p in path.glob("*.json") if p.is_file()])


def get_entries_list(
    data: Dict[str, Any], *, minutes: bool = False
) -> Optional[List[Dict[str, Any]]]:
    if minutes:
        for key in ("minutes", "minute_entries"):
            if isinstance(data.get(key), list):
                return data[key]
        if isinstance(data.get("minute_entry"), dict):
            return [data["minute_entry"]]

    if isinstance(data.get("transcript"), list):
        return data["transcript"]
    if isinstance(data.get("entries"), list):
        return data["entries"]
    return None


def _get_entry_text(entry: Dict[str, Any], text_field: str) -> Optional[str]:
    value = entry.get(text_field)
    return value if isinstance(value, str) else None


def _tokenize_words(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    return [match.group(0).lower() for match in WORD_RE.finditer(text)]


def encode_expertise_str(label: Any) -> Optional[int]:
    """Map expertise string or number to {0,1,2} or None."""

    if label is None:
        return None

    try:
        num = float(label)
        if math.isfinite(num):
            return max(0, min(2, int(round(num))))
    except Exception:
        pass

    if isinstance(label, str):
        norm = label.strip().lower()
        return EXPERTISE_MAP.get(norm)

    return None


def normalize_expertise_label(label: Any) -> Optional[int]:
    """Normalize an expertise label to the 0-2 range."""

    return encode_expertise_str(label)


def debug_print(message: str) -> None:
    if DEBUG_MODE:
        print(f"[debug] {message}")


def _try_load_dbpedia_finance_index(path: Path) -> Tuple[Optional[Any], Optional[list]]:
    """Load the finance-domain DBpedia index pickle if present."""

    if not path.exists():
        debug_print(f"DBpedia index not found at {path}; expertise coverage set to 0.")
        return None, None

    try:
        with path.open("rb") as f:
            index = pickle.load(f)
    except Exception as exc:
        debug_print(f"Failed to load DBpedia index: {exc}")
        return None, None

    domain_entry = index.get("finance") if isinstance(index, dict) else None
    if not domain_entry:
        debug_print("Finance domain missing in DBpedia index; expertise coverage disabled.")
        return None, None

    automaton = domain_entry.get("automaton")
    metadata = domain_entry.get("metadata")

    if metadata is None:
        debug_print("DBpedia finance metadata missing; expertise coverage disabled.")
        return None, None

    return automaton, metadata


def normalize_text_for_index(text: str) -> str:
    s = text.lower().replace("_", " ")
    return " ".join(s.split())


def _dbpedia_match_token_counts(text: str) -> Tuple[int, List[Tuple[str, int]]]:
    if not text or _FINANCE_AUTOMATON is None or not _FINANCE_METADATA:
        return 0, []

    content_lower = text.lower()
    tokens = re.findall(r"\w+", content_lower)
    if not tokens:
        return 0, []

    total_tokens = len(tokens)
    norm_text = normalize_text_for_index(text)

    matches: List[Tuple[str, int]] = []
    for end_idx, meta_idx in _FINANCE_AUTOMATON.iter(norm_text):
        rec = _FINANCE_METADATA[meta_idx]
        norm_label = rec.get("norm_label") or ""
        if not norm_label:
            continue

        label_len = len(norm_label)
        start_idx = end_idx - label_len + 1

        char_before = norm_text[start_idx - 1] if start_idx > 0 else " "
        char_after = norm_text[end_idx + 1] if end_idx + 1 < len(norm_text) else " "

        if re.match(r"\w", char_before):
            continue
        if re.match(r"\w", char_after):
            continue

        label_tokens = re.findall(r"\w+", norm_label)
        if not label_tokens:
            continue
        matches.append((norm_label, len(label_tokens)))

    return total_tokens, matches


def dbpedia_word_proportion(text: str) -> float:
    total_tokens, matches = _dbpedia_match_token_counts(text)
    if total_tokens <= 0:
        return 0.0

    covered_tokens = min(sum(count for _, count in matches), total_tokens)
    return covered_tokens / total_tokens


def dbpedia_strict_word_proportion(
    text: str, label_first_speaker: Dict[str, Optional[str]], current_speaker: Optional[str]
) -> Tuple[float, Set[str]]:
    total_tokens, matches = _dbpedia_match_token_counts(text)
    if total_tokens <= 0:
        return 0.0, set()

    labels_in_text = {label for label, _ in matches}
    new_token_total = 0
    for label, count in matches:
        first_speaker = label_first_speaker.setdefault(label, current_speaker)
        if first_speaker == current_speaker:
            new_token_total += count

    covered_tokens = min(new_token_total, total_tokens)
    return covered_tokens / total_tokens, labels_in_text


def load_expertise_pred_from_all_merged_evals(root: Path) -> Dict[str, int]:
    content_to_pred: Dict[str, int] = {}
    files = sorted(
        p for p in root.glob("merged_eval*.json") if MERGED_EVAL_RE.fullmatch(p.name)
    )

    if not files:
        debug_print("No merged_eval<n>.json files found; expertise predictions unavailable.")
        return content_to_pred

    for path in files:
        try:
            merged = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            debug_print(f"Failed to parse {path.name}: {exc}")
            continue

        for entry in merged.get("entries", []):
            content = entry.get("content")
            if not content:
                continue

            key = content.strip()
            pred_numeric = entry.get("expertise_pred")
            mapped_numeric = None

            if pred_numeric is not None:
                try:
                    mapped_numeric = max(0, min(2, int(round(float(pred_numeric)))))
                except Exception:
                    mapped_numeric = None

            if mapped_numeric is None:
                mapped_numeric = encode_expertise_str(entry.get("expertise_pred_raw"))

            if mapped_numeric is not None:
                content_to_pred[key] = mapped_numeric

    return content_to_pred


def _normalize_speaker_name(value: Any) -> Optional[str]:
    tokens = _tokenize_words(value) if isinstance(value, str) else []
    if not tokens:
        return None
    return " ".join(tokens)


def sentiment_artifact_status() -> Dict[str, bool]:
    return {
        "model": SENTIMENT_MODEL_PATH.is_file(),
        "encoder": SENTIMENT_ENCODER_PATH.is_file(),
    }


def sentiment_artifacts_available() -> bool:
    status = sentiment_artifact_status()
    return all(status.values())


def _compute_sentiment_score(label_probs: Dict[str, float]) -> Tuple[str, int, float]:
    canonical = [("negative", -1.0), ("neutral", 0.0), ("positive", 1.0)]
    avail = [
        (lab, val, label_probs.get(lab, 0.0))
        for lab, val in canonical
        if lab in label_probs
    ]

    if not avail:
        return "unknown", 0, 0.0

    total_prob = sum(prob for _, _, prob in avail)
    if total_prob <= 0.0 or not math.isfinite(total_prob):
        lab0, val0, _ = max(avail, key=lambda x: x[2])
        return lab0, int(val0), 0.0

    avail = [(lab, val, prob / total_prob) for lab, val, prob in avail]
    avail_sorted = sorted(avail, key=lambda x: x[2], reverse=True)
    lab1, val1, prob1 = avail_sorted[0]

    second_candidates = [
        (lab, val, prob)
        for lab, val, prob in avail_sorted[1:]
        if abs(val - val1) == 1.0
    ]

    if second_candidates:
        lab2, val2, prob2 = second_candidates[0]
    else:
        lab2, val2, prob2 = lab1, val1, 0.0

    denom = prob1 + prob2
    if denom <= 0.0 or not math.isfinite(denom):
        score = float(val1)
    else:
        score = float((prob1 * val1 + prob2 * val2) / denom)

    score = max(-1.0, min(1.0, score))
    return lab1, int(val1), score


def select_sentiment_artifacts(use_minutes: bool) -> None:
    """Switch active sentiment artifacts based on transcript type."""

    global SENTIMENT_MODEL_PATH, SENTIMENT_ENCODER_PATH
    global _SENTENCE_MODEL, _SENTIMENT_CLASSIFIER, _SENTIMENT_ENCODER

    SENTIMENT_MODEL_PATH = (
        MINUTES_SENTIMENT_MODEL_PATH if use_minutes else DEFAULT_SENTIMENT_MODEL_PATH
    )
    SENTIMENT_ENCODER_PATH = (
        MINUTES_SENTIMENT_ENCODER_PATH
        if use_minutes
        else DEFAULT_SENTIMENT_ENCODER_PATH
    )

    _SENTENCE_MODEL = None
    _SENTIMENT_CLASSIFIER = None
    _SENTIMENT_ENCODER = None


def _split_into_sentences(text: str) -> List[str]:
    if not isinstance(text, str):
        return []

    segments = re.split(r"(?<=[.!?])\s+", text)
    return [seg.strip() for seg in segments if seg and seg.strip()]


def load_sentiment_resources() -> Tuple[SentenceTransformer, Any, Any]:
    global _SENTENCE_MODEL, _SENTIMENT_CLASSIFIER, _SENTIMENT_ENCODER
    if _SENTENCE_MODEL is None:
        debug_print(f"Loading sentence transformer model: {SENTENCE_MODEL_NAME}")
        _SENTENCE_MODEL = SentenceTransformer(SENTENCE_MODEL_NAME)
    if _SENTIMENT_CLASSIFIER is None:
        debug_print(f"Loading sentiment classifier: {SENTIMENT_MODEL_PATH}")
        _SENTIMENT_CLASSIFIER = joblib.load(SENTIMENT_MODEL_PATH)
    if _SENTIMENT_ENCODER is None:
        debug_print(f"Loading sentiment label encoder: {SENTIMENT_ENCODER_PATH}")
        _SENTIMENT_ENCODER = joblib.load(SENTIMENT_ENCODER_PATH)
    return _SENTENCE_MODEL, _SENTIMENT_CLASSIFIER, _SENTIMENT_ENCODER


def predict_entry_sentiments(
    entries: List[Dict[str, Any]], text_field: str = "content"
) -> Tuple[List[Set[str]], Dict[int, np.ndarray], Dict[int, List[Tuple[np.ndarray, Set[str]]]]]:
    tokens_per_entry: List[Set[str]] = []
    contents: List[str] = []
    idx_map: List[int] = []
    passage_embeddings: Dict[int, np.ndarray] = {}

    sentence_texts: List[str] = []
    sentence_entry_indices: List[int] = []
    sentence_tokens: List[Set[str]] = []
    sentence_embedding_map: Dict[int, List[Tuple[np.ndarray, Set[str]]]] = {}

    for idx, entry in enumerate(entries):
        entry.pop("sentence_sentiments", None)
        content = _get_entry_text(entry, text_field)
        tokens = set(_tokenize_words(content)) if isinstance(content, str) else set()
        tokens_per_entry.append(tokens)
        if not _is_followup_entry(entry):
            for key in (
                "predicted_sentiment_label",
                "predicted_sentiment_score",
                "predicted_sentiment_probs",
            ):
                entry.pop(key, None)
            continue

        entry["predicted_sentiment_label"] = None
        entry["predicted_sentiment_score"] = None
        entry["predicted_sentiment_probs"] = None
        if isinstance(content, str) and content.strip():
            contents.append(content)
            idx_map.append(idx)

            for sent in _split_into_sentences(content):
                sentence_texts.append(sent)
                sentence_entry_indices.append(idx)
                sentence_tokens.append(set(_tokenize_words(sent)))
        elif DEBUG_MODE:
            reason = "non-string content" if not isinstance(content, str) else "blank content"
            debug_print(f"Entry {idx} skipped for sentiment ({reason}).")

    if not contents:
        debug_print("Sentiment prediction skipped: no entries contained content.")
        return tokens_per_entry, passage_embeddings, sentence_embedding_map

    if not sentiment_artifacts_available():
        status = sentiment_artifact_status()
        missing = [name for name, ok in status.items() if not ok]
        debug_print(
            "Sentiment artifacts unavailable: "
            + (", ".join(missing) if missing else "unknown reason")
        )
        for name, ok in status.items():
            path = SENTIMENT_MODEL_PATH if name == "model" else SENTIMENT_ENCODER_PATH
            debug_print(f" - {name} present={ok} ({path})")
        return tokens_per_entry, passage_embeddings, sentence_embedding_map

    debug_print(
        f"Running sentiment prediction for {len(contents)} of {len(entries)} entries."
    )

    try:
        sentence_model, clf, encoder = load_sentiment_resources()
        embeddings = sentence_model.encode(
            contents,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        if sentence_texts:
            sentence_embeddings = sentence_model.encode(
                sentence_texts,
                batch_size=32,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        else:
            sentence_embeddings = np.empty((0, embeddings.shape[1]))

        prob_matrix = clf.predict_proba(embeddings)
        class_labels = [str(c).lower() for c in encoder.classes_]
    except Exception as exc:
        debug_print(f"Sentiment prediction failed: {exc}")
        return tokens_per_entry, passage_embeddings, sentence_embedding_map

    for row_idx, entry_idx in enumerate(idx_map):
        prob_row = prob_matrix[row_idx]
        label_probs = {
            class_labels[j]: float(prob_row[j])
            for j in range(len(class_labels))
        }

        top_label, top_value, score = _compute_sentiment_score(label_probs)

        entries[entry_idx]["predicted_sentiment_label"] = top_label
        entries[entry_idx]["predicted_sentiment_score"] = score
        entries[entry_idx]["predicted_sentiment_probs"] = label_probs
        passage_embeddings[entry_idx] = embeddings[row_idx]
        debug_print(
            f"Entry {entry_idx} sentiment → "
            + f"label={top_label}, value={top_value}, score={score:.3f}, probs={label_probs}"
        )

    for row_idx, entry_idx in enumerate(sentence_entry_indices):
        emb = sentence_embeddings[row_idx]
        tokens = sentence_tokens[row_idx]
        sentence_embedding_map.setdefault(entry_idx, []).append((emb, tokens))

    return tokens_per_entry, passage_embeddings, sentence_embedding_map


def load_cluster_frequency_map(path: Path) -> Dict[int, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Cluster frequency file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    stats = data.get("label_statistics", [])
    freq_map: Dict[int, float] = {}
    for item in stats:
        cluster = item.get("cluster")
        freq = item.get("relative_frequency")
        if cluster is None or freq is None:
            continue
        try:
            cluster_int = int(cluster)
            freq_float = float(freq)
        except (TypeError, ValueError):
            continue
        freq_map[cluster_int] = freq_float
    return freq_map


_FINANCE_AUTOMATON, _FINANCE_METADATA = _try_load_dbpedia_finance_index(
    DBPEDIA_INDEX_PATH
)
_EXPERTISE_PRED_MAP = load_expertise_pred_from_all_merged_evals(Path("."))


def _is_target_entry(entry: Dict[str, Any]) -> bool:
    return (entry.get("type") or "").lower() == "target"


def _is_followup_entry(entry: Dict[str, Any]) -> bool:
    return (entry.get("type") or "").lower() == "followup"


def _normalize_index(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _lookup_entry_info(
    entry: Dict[str, Any],
    *,
    per_transcript: Dict[str, Dict[Any, Dict[str, Any]]],
    fallback_transcript: str,
) -> Tuple[Optional[Dict[str, Any]], str, Optional[Any]]:
    entry_type = (entry.get("type") or "").lower()
    transcript_candidates: List[str] = []

    def _add_candidate(value: Any) -> None:
        if not value:
            return
        candidate = Path(str(value)).name
        if candidate and candidate not in transcript_candidates:
            transcript_candidates.append(candidate)

    # When choosing which transcript to match in the parquet, favor the
    # annotation source for followup/target rows and the base_file for base rows.
    if entry_type == "base":
        _add_candidate(entry.get("base_file"))
        _add_candidate(entry.get("transcript"))
        _add_candidate(entry.get("source_file"))
    else:
        _add_candidate(entry.get("source_file"))
        _add_candidate(entry.get("transcript"))
        _add_candidate(entry.get("base_file"))

    _add_candidate(fallback_transcript)

    candidates: List[Any] = []
    insert_idx = _normalize_index(entry.get("insert_index"))
    entry_idx_value = _normalize_index(entry.get("entry_idx", entry.get("index")))
    original_idx = _normalize_index(entry.get("original_idx", entry.get("original_index")))

    def _add_candidate(value: Any) -> None:
        if value is None:
            return
        if value not in candidates:
            candidates.append(value)

    if entry_type == "base":
        _add_candidate(entry_idx_value)
        _add_candidate(insert_idx)
    else:
        # For targets/followups, align with parquet rows keyed by the original
        # annotation index and the merged insert/index position.
        if original_idx is not None:
            _add_candidate((insert_idx, original_idx) if insert_idx is not None else None)
            _add_candidate((entry_idx_value, original_idx) if entry_idx_value is not None else None)

        fallback_idx = _normalize_index(entry.get("index"))
        if fallback_idx is not None and original_idx is not None:
            _add_candidate((fallback_idx, original_idx))

        _add_candidate(original_idx)
        _add_candidate(entry_idx_value)
        _add_candidate(insert_idx)

    info = None
    matched_key: Any = None
    resolved_transcript_key = (
        transcript_candidates[0]
        if transcript_candidates
        else Path(str(fallback_transcript)).name
    )
    for transcript_key in transcript_candidates:
        transcript_map = per_transcript.get(transcript_key)
        if transcript_map is None:
            continue
        for candidate_key in candidates:
            if candidate_key is None:
                continue
            info = transcript_map.get(candidate_key)
            if info is not None:
                matched_key = candidate_key
                resolved_transcript_key = transcript_key
                break
        if info is not None:
            break

    return info, resolved_transcript_key, matched_key


def _choose_input_files(args: argparse.Namespace) -> List[Path]:
    if args.files:
        return [Path(p) for p in args.files]

    base_dir = args.input_dir_minutes if args.minutes else args.input_dir
    return list_candidate_jsons(base_dir)


def _set_entries_list(data: Dict[str, Any], entries: List[Dict[str, Any]], *, minutes: bool) -> None:
    if minutes:
        if isinstance(data.get("minutes"), list):
            data["minutes"] = entries
        elif isinstance(data.get("minute_entries"), list):
            data["minute_entries"] = entries
        elif isinstance(data.get("minute_entry"), dict):
            data["minute_entry"] = entries[0] if entries else {}
        else:
            data["minutes"] = entries
    else:
        if isinstance(data.get("transcript"), list):
            data["transcript"] = entries
        elif isinstance(data.get("entries"), list):
            data["entries"] = entries
        else:
            data["entries"] = entries


def _make_lookup_key(entry_idx: Any, original_idx: Any) -> Any:
    try:
        idx_int = int(entry_idx)
    except Exception:
        return entry_idx

    if pd.isna(original_idx):
        return idx_int

    try:
        return (idx_int, int(original_idx))
    except Exception:
        return idx_int


def _normalize_parquet_dataframe(
    parquet_path: Path,
    df: Optional[pd.DataFrame] = None,
    *,
    require_embedding: bool = False,
) -> pd.DataFrame:
    if df is None:
        if not parquet_path.is_file():
            raise FileNotFoundError(f"Parquet file not found: {parquet_path}")
        df = pd.read_parquet(parquet_path)

    required_cols = {"transcript", "sent_idx"}
    if require_embedding:
        required_cols.update({"embedding", "cluster"})

    missing = required_cols - set(df.columns)
    if missing:
        raise RuntimeError(f"Parquet is missing required columns: {missing}")

    if "entry_idx" not in df.columns and "insert_index" not in df.columns:
        raise RuntimeError("Parquet is missing both 'entry_idx' and 'insert_index'")

    entry_idx_series = (
        pd.to_numeric(df["entry_idx"], errors="coerce")
        if "entry_idx" in df.columns
        else pd.Series([pd.NA] * len(df))
    )
    if "insert_index" in df.columns:
        insert_idx_series = pd.to_numeric(df["insert_index"], errors="coerce")
        entry_idx_series = entry_idx_series.fillna(insert_idx_series)

    if entry_idx_series.isna().any():
        raise RuntimeError("Parquet contains rows without an entry_idx or insert_index value")

    df = df.copy()
    df["entry_idx"] = entry_idx_series

    orig_col = None
    if "original_idx" in df.columns:
        orig_col = "original_idx"
    elif "original_index" in df.columns:
        orig_col = "original_index"

    orig_series = (
        pd.to_numeric(df[orig_col], errors="coerce") if orig_col else pd.Series([pd.NA] * len(df))
    )
    df["original_idx"] = orig_series

    df["lookup_key"] = [
        _make_lookup_key(entry_val, orig_val)
        for entry_val, orig_val in zip(df["entry_idx"].to_numpy(), df["original_idx"].to_numpy())
    ]

    return df


def normalize_rows(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


def normalized_mean(vectors: List[np.ndarray]) -> Optional[np.ndarray]:
    if not vectors:
        return None

    stacked = np.vstack(vectors)
    if stacked.size == 0:
        return None

    mean_vec = stacked.mean(axis=0)
    norm = np.linalg.norm(mean_vec)
    if norm == 0.0 or not math.isfinite(norm):
        return None
    return mean_vec / norm


def per_row_max_cosine_prev_only(emb: np.ndarray) -> List[float]:
    n = emb.shape[0]
    if n == 0:
        return []
    out: List[float] = []
    for k in range(n):
        sims = emb[k].dot(emb[:k].T)
        m = float(np.max(sims)) if sims.size else 0.0
        if m > 1.0:
            m = 1.0
        elif m < -1.0:
            m = -1.0
        out.append(m)
    return out


def compute_entry_sims_from_parquet(
    parquet_path: Path, df: Optional[pd.DataFrame] = None
) -> Dict[str, Dict[Any, Dict[str, Any]]]:
    """Aggregate per-entry embedding similarity data from a parquet file."""

    df = _normalize_parquet_dataframe(parquet_path, df, require_embedding=True)

    include_insert_index = "insert_index" in df.columns
    include_base_file = "base_file" in df.columns

    df = df.copy()
    df["transcript_name"] = df["transcript"].apply(lambda v: Path(str(v)).name)

    cols = [
        "transcript",
        "transcript_name",
        "entry_idx",
        "lookup_key",
        "sent_idx",
        "embedding",
        "cluster",
    ]
    if include_base_file:
        df["base_name"] = df["base_file"].apply(
            lambda v: Path(str(v)).name if pd.notna(v) else None
        )
        cols.append("base_file")
        cols.append("base_name")
    if include_insert_index:
        cols.append("insert_index")
    if "original_idx" in df.columns:
        cols.append("original_idx")
    if "original_index" in df.columns:
        cols.append("original_index")

    df = df[cols]

    per_transcript: Dict[str, Dict[Any, Dict[str, Any]]] = {}

    transcript_order = list(dict.fromkeys(df["transcript_name"].tolist()))
    if include_base_file:
        for name in df["base_name"].dropna():
            if name not in transcript_order:
                transcript_order.append(name)

    for transcript_name in transcript_order:
        mask = df["transcript_name"] == transcript_name
        if include_base_file:
            mask |= df["base_name"] == transcript_name

        g = df.loc[mask]
        if g.empty:
            continue

        g = g.sort_values(["entry_idx", "sent_idx"], kind="mergesort")

        base_aliases = set()
        transcript_aliases = set()
        for value in g["transcript"].dropna():
            candidate = Path(str(value)).name
            if candidate:
                transcript_aliases.add(candidate)
        if include_base_file and "base_file" in g:
            for value in g["base_file"].dropna():
                candidate = Path(str(value)).name
                if candidate:
                    base_aliases.add(candidate)

        embs = np.vstack(g["embedding"].to_numpy())
        embs = normalize_rows(embs)
        g = g.assign(norm_embedding=list(embs))

        max_prev = per_row_max_cosine_prev_only(embs)
        g = g.assign(max_prev_sim=max_prev)

        cluster_counts = g["cluster"].dropna().astype(int).value_counts().to_dict()

        agg_clusters: Dict[Any, List[int]] = {}
        entry_embeddings: Dict[Any, np.ndarray] = {}
        for lookup_key, sub in g.groupby("lookup_key", sort=False):
            clusters = (
                sub["cluster"].dropna().astype(int).unique().tolist()
            )
            clusters = sorted(clusters)
            agg_clusters[lookup_key] = clusters

            emb_rows = sub["norm_embedding"].to_numpy()
            if emb_rows.size:
                entry_embeddings[lookup_key] = np.vstack(emb_rows)
            else:
                entry_embeddings[lookup_key] = np.empty((0, embs.shape[1]))

        per_entry_temp: Dict[Any, Dict[str, Any]] = {}
        ordered_keys = list(dict.fromkeys(g["lookup_key"].tolist()))
        for lookup_key, sub in g.groupby("lookup_key", sort=False):
            clusters_present = agg_clusters.get(lookup_key, [])
            sentence_matrix = entry_embeddings.get(lookup_key, np.empty((0, embs.shape[1])))
            mean_embedding = None
            if isinstance(sentence_matrix, np.ndarray) and sentence_matrix.size:
                mean_vec = sentence_matrix.mean(axis=0)
                norm = np.linalg.norm(mean_vec)
                if norm > 0.0 and math.isfinite(norm):
                    mean_embedding = mean_vec / norm

            sims = sub["max_prev_sim"].to_numpy()
            weights: List[float] = []
            for cluster_value in sub["cluster"]:
                if pd.isna(cluster_value):
                    n = 1
                else:
                    cluster_int = int(cluster_value)
                    if cluster_int == -1:
                        n = 1
                    else:
                        n = int(cluster_counts.get(cluster_int, 1))
                        if n <= 0:
                            n = 1
                weight = 1.0 / math.log(n + 1)
                weights.append(weight)

            if weights:
                weight_sum = float(np.sum(weights))
                if weight_sum > 0:
                    mean_sim = float(np.average(sims, weights=weights))
                else:
                    mean_sim = float(np.mean(sims)) if sims.size else 0.0
            else:
                mean_sim = 0.0

            sent_count = int(sub.shape[0])
            first_row = sub.iloc[0]

            per_entry_temp[lookup_key] = {
                "entry_idx": _make_lookup_key(first_row["entry_idx"], pd.NA)
                if isinstance(lookup_key, tuple)
                else int(first_row["entry_idx"]),
                "original_idx": _normalize_index(first_row.get("original_idx") or first_row.get("original_index")),
                "embed_sim_raw": mean_sim,
                "sent_count": sent_count,
                "clusters_present": clusters_present,
                "sentence_embeddings": sentence_matrix,
                "mean_embedding": mean_embedding,
            }

        seen_clusters = set()
        per_entry_final: Dict[Any, Dict[str, Any]] = {}
        for lookup_key in ordered_keys:
            info = per_entry_temp[lookup_key]
            clusters_present = info["clusters_present"]
            new_clusters = [c for c in clusters_present if c not in seen_clusters]
            seen_clusters.update(clusters_present)

            info_with_new = dict(info)
            info_with_new["new_clusters"] = new_clusters
            per_entry_final[lookup_key] = info_with_new

        if include_insert_index and "insert_index" in g:
            alias_pairs = (
                g[["entry_idx", "insert_index", "original_idx"]]
                .dropna(subset=["entry_idx", "insert_index"])
                .drop_duplicates()
                .itertuples(index=False, name=None)
            )
            for entry_idx_val, insert_idx_val, orig_val in alias_pairs:
                if entry_idx_val == insert_idx_val:
                    continue
                source_key = _make_lookup_key(entry_idx_val, orig_val)
                insert_key = _make_lookup_key(insert_idx_val, orig_val)
                source_info = per_entry_final.get(source_key)
                if source_info is None:
                    continue

                normalized_mean = source_info.get("mean_embedding")

                target_info = per_entry_final.get(insert_key)
                if target_info is None:
                    per_entry_final[insert_key] = source_info
                elif normalized_mean is not None:
                    target_info["mean_embedding"] = normalized_mean

                if normalized_mean is not None:
                    source_info["mean_embedding"] = normalized_mean

        per_transcript[transcript_name] = per_entry_final

        for alias in sorted(base_aliases | transcript_aliases):
            if alias not in per_transcript:
                per_transcript[alias] = per_entry_final

    return per_transcript


def _to_native(value: Any) -> Any:
    if isinstance(value, (np.generic, np.ndarray)):
        try:
            return value.item()
        except Exception:
            return value.tolist() if isinstance(value, np.ndarray) else value
    return value


def _sentence_snippet(value: Any, *, max_len: int = 120) -> Optional[str]:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if len(stripped) <= max_len:
        return stripped
    return stripped[:max_len] + "…"


def build_parquet_row_lookup(
    parquet_path: Path, df: Optional[pd.DataFrame] = None
) -> Dict[str, Dict[Any, Dict[str, Any]]]:
    df = _normalize_parquet_dataframe(parquet_path, df)

    include_base_file = "base_file" in df.columns
    include_insert_index = "insert_index" in df.columns

    df = df.copy()
    df["transcript_name"] = df["transcript"].apply(lambda v: Path(str(v)).name)
    if include_base_file:
        df["base_name"] = df["base_file"].apply(
            lambda v: Path(str(v)).name if pd.notna(v) else None
        )

    drop_columns = {"embedding"}
    metadata_columns = [c for c in df.columns if c not in drop_columns]

    per_transcript: Dict[str, Dict[Any, Dict[str, Any]]] = {}

    transcript_order = list(dict.fromkeys(df["transcript_name"].tolist()))
    if include_base_file:
        for name in df["base_name"].dropna():
            if name not in transcript_order:
                transcript_order.append(name)

    for transcript_name in transcript_order:
        mask = df["transcript_name"] == transcript_name
        if include_base_file:
            mask |= df["base_name"] == transcript_name

        g = df.loc[mask]
        if g.empty:
            continue

        g = g.sort_values(["entry_idx", "sent_idx"], kind="mergesort")

        base_aliases = set()
        transcript_aliases = set()
        for value in g["transcript"].dropna():
            candidate = Path(str(value)).name
            if candidate:
                transcript_aliases.add(candidate)
        if include_base_file and "base_file" in g:
            for value in g["base_file"].dropna():
                candidate = Path(str(value)).name
                if candidate:
                    base_aliases.add(candidate)

        entry_meta: Dict[Any, Dict[str, Any]] = {}
        for lookup_key, sub in g.groupby("lookup_key", sort=False):
            first_row = sub.iloc[0]
            meta: Dict[str, Any] = {"transcript": transcript_name}
            for col in metadata_columns:
                if col == "transcript":
                    continue
                value = first_row[col]
                try:
                    is_missing = pd.isna(value)
                except Exception:
                    is_missing = False
                if is_missing:
                    continue
                meta[col] = _to_native(value)

            snippet_field = None
            for candidate_field in ("sentence", "content", "minute", "text"):
                snippet_field = candidate_field
                snippet_value = _sentence_snippet(first_row.get(candidate_field))
                if snippet_value:
                    meta["sentence_snippet"] = snippet_value
                    meta["sentence_field"] = candidate_field
                    break
            if "sentence_snippet" not in meta:
                meta["sentence_field"] = snippet_field

            if "row_index" in sub:
                try:
                    row_indices = [int(v) for v in sub["row_index"].dropna().astype(int)]
                except Exception:
                    row_indices = []
                if row_indices:
                    meta["row_indices"] = row_indices

            entry_meta[lookup_key] = meta

        if include_insert_index and "insert_index" in g:
            alias_pairs = (
                g[["entry_idx", "insert_index", "original_idx"]]
                .dropna(subset=["entry_idx", "insert_index"])
                .drop_duplicates()
                .itertuples(index=False, name=None)
            )
            for entry_idx_val, insert_idx_val, orig_val in alias_pairs:
                if entry_idx_val == insert_idx_val:
                    continue
                source_meta = entry_meta.get(_make_lookup_key(entry_idx_val, orig_val))
                if source_meta is None:
                    continue
                entry_meta.setdefault(_make_lookup_key(insert_idx_val, orig_val), source_meta)

        per_transcript[transcript_name] = entry_meta
        for alias in sorted(base_aliases | transcript_aliases):
            if alias not in per_transcript:
                per_transcript[alias] = entry_meta

    return per_transcript


def _lookup_parquet_row(
    parquet_lookup: Dict[str, Dict[Any, Dict[str, Any]]],
    transcript_key: str,
    entry_key: Optional[Any],
) -> Optional[Dict[str, Any]]:
    if entry_key is None:
        return None
    transcript_map = parquet_lookup.get(transcript_key)
    if transcript_map is None:
        return None
    return transcript_map.get(entry_key)


def compute_focus_score_for_entry(
    current_embeddings: np.ndarray, previous_embeddings: List[np.ndarray]
) -> Optional[float]:
    if current_embeddings.size == 0:
        return None

    valid_previous = [arr for arr in previous_embeddings if isinstance(arr, np.ndarray) and arr.size]
    if not valid_previous:
        return None

    last_three = valid_previous[-3:]
    emb_curr = normalized_mean(last_three)
    if emb_curr is None:
        return None

    older_count = len(valid_previous) - len(last_three)
    emb_old: Optional[np.ndarray] = None
    if older_count > 0:
        emb_old = normalized_mean(valid_previous[:older_count])

    candidate_vectors = [vec for arr in last_three for vec in arr]
    if not candidate_vectors:
        return None

    scored_vectors: List[Tuple[float, np.ndarray]] = []
    for vec in candidate_vectors:
        cos_curr = float(vec.dot(emb_curr))
        score = cos_curr
        if emb_old is not None:
            score -= float(vec.dot(emb_old)) / 5.0
        scored_vectors.append((score, vec))

    scored_vectors.sort(key=lambda x: x[0], reverse=True)
    top_vectors = [vec for _, vec in scored_vectors[:3]]
    if not top_vectors:
        return None

    top_matrix = np.vstack(top_vectors)
    sims = current_embeddings.dot(top_matrix.T)
    if sims.size == 0:
        return None

    max_sims = sims.max(axis=1)
    return float(max_sims.mean())


def compute_influence_for_entry(
    entry_idx: int,
    mean_embeddings: Dict[int, Optional[np.ndarray]],
    entry_sources: Optional[Dict[int, Any]] = None,
    resolved_parquet_idx: Optional[Dict[int, Optional[Any]]] = None,
    resolved_parquet_meta: Optional[Dict[int, Optional[Dict[str, Any]]]] = None,
    *,
    return_details: bool = False,
) -> Any:
    detail: Dict[str, Any] = {
        "future_indices": [],
        "current_to_future": [],
        "baseline_to_future": [],
    }

    current_source = entry_sources.get(entry_idx) if entry_sources else None

    def _resolved(idx: int) -> Optional[Any]:
        if not resolved_parquet_idx:
            return None
        return resolved_parquet_idx.get(idx)

    def _resolved_meta(idx: int) -> Optional[Dict[str, Any]]:
        if not resolved_parquet_meta:
            return None
        return resolved_parquet_meta.get(idx)

    def _finalize(value: Optional[float]) -> Any:
        if return_details:
            detail["influence"] = None if value is None else float(value)
            return value, detail
        return value

    def _normalize(vec: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if vec is None:
            return None
        norm = float(np.linalg.norm(vec))
        if norm <= 0:
            return None
        return vec / norm

    def _meta_original(idx: int) -> Optional[int]:
        meta = _resolved_meta(idx)
        if meta:
            meta_val = meta.get("original_idx") or meta.get("original_index")
            norm_meta_val = _normalize_index(meta_val)
            if norm_meta_val is not None:
                return norm_meta_val

        if entry_sources:
            source = entry_sources.get(idx)
            if isinstance(source, tuple) and len(source) > 2:
                return _normalize_index(source[2])
            if isinstance(source, dict):
                return _normalize_index(
                    source.get("original_idx") or source.get("original_index")
                )

        return None

    def _collect_future_row_indices() -> List[int]:
        if not resolved_parquet_meta:
            return []

        current_meta = _resolved_meta(entry_idx)
        if not current_meta:
            return []

        current_source = _normalized_meta_source(current_meta)
        current_original_idx = _meta_original(entry_idx)
        row_indices: List[int] = []

        for offset in range(1, 5):
            candidate_meta = _resolved_meta(entry_idx + offset)
            if not candidate_meta:
                continue
            if _normalized_meta_source(candidate_meta) != current_source:
                continue
            candidate_original_idx = _normalize_index(
                candidate_meta.get("original_idx") or candidate_meta.get("original_index")
            )
            if (
                current_original_idx is not None
                and candidate_original_idx is not None
                and candidate_original_idx != current_original_idx
            ):
                continue

            if isinstance(candidate_meta.get("row_indices"), list):
                row_indices.extend(
                    [int(idx) for idx in candidate_meta["row_indices"] if idx is not None]
                )
            elif candidate_meta.get("row_index") is not None:
                try:
                    row_indices.append(int(candidate_meta["row_index"]))
                except Exception:
                    pass

        return row_indices

    def _normalize_base_file(base_file: Optional[str], transcript: Optional[str]) -> Optional[str]:
        normalized = base_file or transcript
        if normalized is None:
            return None
        return Path(str(normalized)).name

    def _normalized_meta_source(meta: Optional[Dict[str, Any]]) -> Optional[Tuple[Optional[str], Optional[str]]]:
        if not meta:
            return None
        transcript = meta.get("transcript")
        base_file = _normalize_base_file(meta.get("base_file"), transcript)
        return (transcript, base_file)

    def _normalized_entry_source(
        idx: int,
    ) -> Optional[Tuple[Optional[str], Optional[str], Optional[int]]]:
        if entry_sources is None:
            return None
        source = entry_sources.get(idx)
        if source is None:
            return None

        transcript: Optional[str] = None
        base_file: Optional[str] = None
        original_idx: Optional[int] = None
        if isinstance(source, tuple):
            if source:
                transcript = source[0]
            if len(source) > 1:
                base_file = source[1]
            if len(source) > 2:
                original_idx = _normalize_index(source[2])
        elif isinstance(source, dict):
            transcript = source.get("transcript")
            base_file = source.get("base_file")
            original_idx = _normalize_index(
                source.get("original_idx") or source.get("original_index")
            )
        else:
            base_file = str(source)

        normalized_base = _normalize_base_file(base_file, transcript)
        return (transcript, normalized_base, original_idx)

    detail["current_parquet_idx"] = _resolved(entry_idx)
    detail["current_parquet_row"] = _resolved_meta(entry_idx)
    detail["current_source"] = current_source

    current_raw = mean_embeddings.get(entry_idx)
    current = _normalize(current_raw)
    if current is None:
        detail["reason"] = (
            "missing current embedding" if current_raw is None else "zero-norm current embedding"
        )
        return _finalize(None)

    normalized_current_source = _normalized_entry_source(entry_idx)

    def _same_source(candidate_idx: int) -> bool:
        if entry_sources is None:
            return True
        candidate_source = _normalized_entry_source(candidate_idx)
        if candidate_source is None or normalized_current_source is None:
            return False

        curr_transcript, curr_base, _ = normalized_current_source
        cand_transcript, cand_base, _ = candidate_source

        transcript_match = (
            curr_transcript is not None
            and cand_transcript is not None
            and cand_transcript == curr_transcript
        )
        base_match = (
            curr_base is not None and cand_base is not None and cand_base == curr_base
        )

        return transcript_match or base_match

    def _same_original(candidate_idx: int) -> bool:
        current_orig = _meta_original(entry_idx)
        candidate_orig = _meta_original(candidate_idx)
        if current_orig is None or candidate_orig is None:
            return True
        return candidate_orig == current_orig

    future_vectors: List[Tuple[int, np.ndarray]] = []
    for offset in range(1, 5):
        candidate_idx = entry_idx + offset
        if not _same_source(candidate_idx):
            continue
        if not _same_original(candidate_idx):
            continue
        candidate = _normalize(mean_embeddings.get(candidate_idx))
        if candidate is not None:
            future_vectors.append((candidate_idx, candidate))

    if not future_vectors:
        detail["reason"] = "no future embeddings"
        detail["missing_future_row_indices"] = _collect_future_row_indices()
        return _finalize(None)

    detail["future_indices"] = [idx for idx, _ in future_vectors]
    detail["future_parquet_indices"] = [_resolved(idx) for idx, _ in future_vectors]
    detail["future_parquet_rows"] = [_resolved_meta(idx) for idx, _ in future_vectors]
    if entry_sources is not None:
        detail["future_sources"] = [entry_sources.get(idx) for idx, _ in future_vectors]

    sims_current: List[Tuple[int, float]] = [
        (future_idx, float(current.dot(vec))) for future_idx, vec in future_vectors
    ]
    detail["current_to_future"] = [
        {"future_index": idx, "similarity": sim} for idx, sim in sims_current
    ]

    if not sims_current:
        detail["reason"] = "no similarity values for current embedding"
        return _finalize(None)

    influence = float(np.mean([sim for _, sim in sims_current]))
    detail["current_mean"] = influence

    previous_candidates: List[Tuple[float, int, np.ndarray]] = []
    for offset in range(1, 4):
        prev_idx = entry_idx - offset
        if not _same_source(prev_idx):
            continue
        if not _same_original(prev_idx):
            continue
        prev_embedding = _normalize(mean_embeddings.get(prev_idx))
        if prev_embedding is not None:
            similarity_to_current = float(current.dot(prev_embedding))
            previous_candidates.append((similarity_to_current, prev_idx, prev_embedding))

    if previous_candidates:
        previous_candidates.sort(key=lambda x: x[0], reverse=True)
        best_similarity, best_idx, best_prev = previous_candidates[0]

        detail["baseline_prev_index"] = best_idx
        detail["baseline_parquet_idx"] = _resolved(best_idx)
        detail["baseline_parquet_row"] = _resolved_meta(best_idx)
        detail["baseline_source"] = entry_sources.get(best_idx) if entry_sources else None
        detail["baseline_similarity_to_current"] = float(best_similarity)

        sims_prev: List[Tuple[int, float]] = [
            (future_idx, float(best_prev.dot(vec))) for future_idx, vec in future_vectors
        ]
        detail["baseline_to_future"] = [
            {"future_index": idx, "similarity": sim} for idx, sim in sims_prev
        ]

        if sims_prev:
            baseline_mean = float(np.mean([sim for _, sim in sims_prev]))
            detail["baseline_mean"] = baseline_mean
            influence -= baseline_mean

    return _finalize(influence)


def compute_rehash_for_entry(
    entry_idx: int, mean_embeddings: Dict[int, Optional[np.ndarray]], min_gap: int = 6
) -> Optional[float]:
    if entry_idx < 0 or min_gap <= 0:
        return None

    current = mean_embeddings.get(entry_idx)
    if current is None:
        return None

    threshold_idx = entry_idx - min_gap
    candidates: List[np.ndarray] = []
    for idx, emb in mean_embeddings.items():
        if emb is None:
            continue
        if idx <= threshold_idx:
            candidates.append(emb)

    if not candidates:
        return None

    similarities = [float(current.dot(emb)) for emb in candidates]
    return max(similarities) if similarities else None


def compute_speaker_word_shares(
    entries: List[Dict[str, Any]], text_field: str = "content"
) -> Dict[int, Optional[float]]:
    tokenized_entries: List[List[str]] = []
    speakers: List[Optional[str]] = []

    for entry in entries:
        content = _get_entry_text(entry, text_field) or ""
        tokenized_entries.append(_tokenize_words(content))
        speakers.append(_normalize_speaker_name(entry.get("speaker")))

    freqs: Counter = Counter()
    for tokens in tokenized_entries:
        freqs.update(tokens)

    first_speaker_by_word: Dict[str, Optional[str]] = {}
    for tokens, speaker in zip(tokenized_entries, speakers):
        for tok in tokens:
            if tok not in first_speaker_by_word:
                first_speaker_by_word[tok] = speaker

    weights = {w: 1.0 / freq for w, freq in freqs.items() if freq > 0}

    shares: Dict[int, Optional[float]] = {}
    for idx, tokens in enumerate(tokenized_entries):
        denom = sum(weights.get(t, 0.0) for t in tokens)
        if denom <= 0:
            shares[idx] = None
            continue

        num = sum(
            weights.get(t, 0.0)
            for t in tokens
            if first_speaker_by_word.get(t) == speakers[idx]
        )

        shares[idx] = float(num / denom) if denom > 0 else None

    return shares


def _count_name_mentions_in_tokens(
    tokens: List[str],
    name_tokens: List[str],
    unique_name_tokens: Tuple[str, ...],
    unique_token_set: Optional[Set[str]] = None,
) -> int:
    if not tokens or not name_tokens:
        return 0

    total = 0
    i = 0
    m = len(unique_name_tokens)

    if unique_token_set is None:
        unique_token_set = set(unique_name_tokens)

    while i < len(tokens):
        if m > 1 and tokens[i : i + m] == unique_name_tokens:
            total += 1
            i += m
            continue

        if tokens[i] in unique_token_set:
            total += 1
        i += 1

    return total


def count_name_mentions_in_future_entries(
    entries: List[Dict[str, Any]], idx: int, text_field: str = "content"
) -> int:
    if idx < 0 or idx >= len(entries):
        return 0

    normalized_speaker = _normalize_speaker_name(entries[idx].get("speaker"))
    if not normalized_speaker:
        return 0

    name_tokens = normalized_speaker.split()
    unique_name_tokens = tuple(dict.fromkeys(name_tokens))
    unique_token_set = set(unique_name_tokens)

    total_mentions = 0
    for future_idx in range(idx + 1, len(entries)):
        next_speaker = _normalize_speaker_name(entries[future_idx].get("speaker"))
        if next_speaker is not None and next_speaker == normalized_speaker:
            break

        content = _get_entry_text(entries[future_idx], text_field)
        if not isinstance(content, str):
            continue

        content_tokens = _tokenize_words(content)
        total_mentions += _count_name_mentions_in_tokens(
            content_tokens, name_tokens, unique_name_tokens, unique_token_set
        )

    return total_mentions


def compute_weighted_future_sentiment_for_targets(
    entries: List[Dict[str, Any]],
    content_tokens: List[Set[str]],
    passage_embeddings: Dict[int, np.ndarray],
    sentence_embeddings: Dict[int, List[Tuple[np.ndarray, Set[str]]]],
    *,
    block_ids: Optional[List[Any]] = None,
    text_field: str = "content",
    debug: bool = False,
    debug_first_entry_only: bool = False,
) -> List[Dict[str, Any]]:
    """Compute weighted future sentiment only for target entries."""

    debug_rows: List[Dict[str, Any]] = []

    def _normalize_speaker(value: Any) -> Optional[str]:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped.lower() if stripped else None
        return None

    artifacts_available = sentiment_artifacts_available()
    if artifacts_available:
        _, clf, encoder = load_sentiment_resources()
        class_labels = [str(c).lower() for c in encoder.classes_]
    else:
        clf = None
        class_labels = []

    def _score_embedding(embedding: Optional[np.ndarray]) -> Optional[float]:
        if embedding is None or clf is None:
            return None
        try:
            probs = clf.predict_proba(embedding.reshape(1, -1))[0]
        except Exception:
            return None
        label_probs = {class_labels[j]: float(probs[j]) for j in range(len(class_labels))}
        _, _, score = _compute_sentiment_score(label_probs)
        return score

    block_ids = block_ids if block_ids and len(block_ids) == len(entries) else None

    seen_debug_blocks: Set[Any] = set()

    for idx, entry in enumerate(entries):
        if not _is_target_entry(entry) or "importance" not in entry:
            entry.pop("weighted_future_sentiment", None)
            continue

        speaker_tokens = set(_tokenize_words(entry.get("speaker", "")))
        current_speaker_norm = _normalize_speaker(entry.get("speaker"))
        current_block = block_ids[idx] if block_ids else None

        capture_debug = debug
        if debug and debug_first_entry_only and block_ids:
            if current_block in seen_debug_blocks:
                capture_debug = False
            else:
                seen_debug_blocks.add(current_block)

        weighted_sum = 0.0
        total_weight = 0.0

        component_debug: List[Dict[str, Any]] = [] if capture_debug else []

        future_indices: List[int] = []
        max_idx = min(len(entries), idx + 1 + FUTURE_SENTIMENT_WINDOW)
        for future_idx in range(idx + 1, max_idx):
            if block_ids and block_ids[future_idx] != current_block:
                break
            if current_speaker_norm is not None:
                if _normalize_speaker(entries[future_idx].get("speaker")) == current_speaker_norm:
                    break
            if not _is_followup_entry(entries[future_idx]):
                continue
            future_indices.append(future_idx)

        for offset, future_idx in enumerate(future_indices, start=1):
            passage_embedding = passage_embeddings.get(future_idx)
            has_name = bool(
                speaker_tokens
                and content_tokens[future_idx]
                and speaker_tokens.intersection(content_tokens[future_idx])
            )

            final_embedding: Optional[np.ndarray]
            if not has_name:
                future_value = entries[future_idx].get("predicted_sentiment_score")
                final_embedding = passage_embedding
            else:
                relevant_sentence_embs = [
                    emb
                    for emb, tokens in sentence_embeddings.get(future_idx, [])
                    if speaker_tokens.intersection(tokens)
                ]

                if relevant_sentence_embs and passage_embedding is not None:
                    all_vectors = np.vstack([passage_embedding, *relevant_sentence_embs])
                    final_embedding = all_vectors.mean(axis=0)
                elif relevant_sentence_embs:
                    all_vectors = np.vstack(relevant_sentence_embs)
                    final_embedding = all_vectors.mean(axis=0)
                else:
                    final_embedding = passage_embedding

                future_value = _score_embedding(final_embedding)
                if future_value is None:
                    future_value = entries[future_idx].get("predicted_sentiment_score")

            if future_value is None:
                future_value = _score_embedding(final_embedding)
                if future_value is None:
                    continue

            named_weight = NAME_PRESENT_WEIGHT if has_name else NAME_ABSENT_WEIGHT
            raw_weight = (0.66 ** (offset - 1)) * named_weight + (named_weight - 0.5) / 2.0

            weighted_sum += future_value * raw_weight
            total_weight += raw_weight

            if capture_debug:
                component_debug.append(
                    {
                        "future_index": future_idx,
                        text_field: _get_entry_text(entries[future_idx], text_field),
                        "sentiment_score": future_value,
                        "raw_weight": raw_weight,
                    }
                )

        if total_weight > 0.0 and math.isfinite(total_weight):
            entry["weighted_future_sentiment"] = weighted_sum / total_weight
        else:
            entry["weighted_future_sentiment"] = 0.0

        if capture_debug and component_debug and total_weight > 0.0 and math.isfinite(total_weight):
            normalized_components = []
            for comp in component_debug:
                normalized_components.append(
                    {
                        "future_index": comp["future_index"],
                        text_field: comp.get(text_field),
                        "sentiment_score": comp["sentiment_score"],
                        "weight": comp["raw_weight"] / total_weight,
                        "raw_weight": comp["raw_weight"],
                    }
                )

            debug_rows.append(
                {
                    "index": idx,
                    text_field: _get_entry_text(entry, text_field),
                    "weighted_future_sentiment": entry["weighted_future_sentiment"],
                    "components": normalized_components,
                }
            )

    return debug_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Attach embeddings to merged transcripts.")
    parser.add_argument("files", nargs="*", help="Optional specific merged transcript files to process.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing merged transcripts.",
    )
    parser.add_argument(
        "--input-dir-minutes",
        type=Path,
        default=DEFAULT_MINUTES_INPUT_DIR,
        help="Directory containing merged minutes transcripts.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for enriched transcripts.",
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=DEFAULT_PARQUET,
        help="Parquet file with sentence embeddings and clusters.",
    )
    parser.add_argument(
        "--cluster-frequencies",
        type=Path,
        default=DEFAULT_CLUSTER_FREQ,
        help="Cluster frequency summary JSON from genembeds.py.",
    )
    parser.add_argument(
        "--minutes",
        action="store_true",
        help="Process merged minutes instead of transcripts.",
    )
    parser.add_argument(
        "--wfs-debug",
        action="store_true",
        help="Write weighted future sentiment debug output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    select_sentiment_artifacts(args.minutes)

    normalized_parquet = _normalize_parquet_dataframe(args.parquet, require_embedding=True)
    per_transcript = compute_entry_sims_from_parquet(args.parquet, normalized_parquet)
    parquet_row_lookup = build_parquet_row_lookup(args.parquet, normalized_parquet)
    cluster_freq_map = load_cluster_frequency_map(args.cluster_frequencies)

    input_files = _choose_input_files(args)
    if not input_files:
        print(f"No JSON files found in {args.input_dir if not args.minutes else args.input_dir_minutes}")
        return

    text_field = "minute" if args.minutes else "content"

    grouped_payloads: Dict[str, Dict[str, Any]] = {}
    grouped_wfs_debug: Dict[str, List[Dict[str, Any]]] = {}
    grouped_influence_details: Dict[str, List[Dict[str, Any]]] = {}

    for path in input_files:
        name = path.name
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = get_entries_list(data, minutes=args.minutes)
        file_requested_expertise = data.get("requested_expertise")
        if entries is None:
            data["_embed_note"] = "No 'transcript' or 'entries' list found."
            out_path = args.output_dir / (path.stem + ".with_sims.json")
            out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"⚠️  {name}: no transcript/entries list; wrote {out_path.name}")
            continue

        def _resolve_expertise(entry: Dict[str, Any]) -> Optional[int]:
            expertise_value = (
                entry.get("expertise")
                or entry.get("requested_expertise")
                or file_requested_expertise
            )
            return normalize_expertise_label(expertise_value)

        has_expertise_targets = any(
            _is_target_entry(entry) and _resolve_expertise(entry) is not None
            for entry in entries
        )

        content_tokens, passage_embeddings, sentence_embedding_map = predict_entry_sentiments(
            entries, text_field
        )
        wfs_debug_rows = compute_weighted_future_sentiment_for_targets(
            entries,
            content_tokens,
            passage_embeddings,
            sentence_embedding_map,
            text_field=text_field,
            debug=args.wfs_debug,
            debug_first_entry_only=args.minutes,
        )

        entry_info_by_idx: Dict[int, Dict[str, Any]] = {}
        mean_embeddings_map: Dict[int, Optional[np.ndarray]] = {}
        entry_source_map: Dict[int, Optional[Tuple[str, Optional[str], Optional[int]]]] = {}
        resolved_parquet_idx: Dict[int, Optional[Any]] = {}
        resolved_parquet_meta: Dict[int, Optional[Dict[str, Any]]] = {}
        for idx, entry in enumerate(entries):
            info, transcript_key, parquet_idx = _lookup_entry_info(
                entry, per_transcript=per_transcript, fallback_transcript=name
            )
            if info is not None:
                entry_info_by_idx[idx] = info
                mean_embeddings_map[idx] = info.get("mean_embedding")
            base_file = None
            if isinstance(info, dict):
                base_file = info.get("base_file") or info.get("source_file")

            base_file = base_file or entry.get("base_file") or entry.get("source_file")

            resolved_meta = _lookup_parquet_row(
                parquet_row_lookup, transcript_key, parquet_idx
            )
            meta_base_file = None
            if resolved_meta:
                meta_base_file = resolved_meta.get("base_file")

            base_file = base_file or meta_base_file
            normalized_base_file = base_file or transcript_key
            if normalized_base_file is not None:
                normalized_base_file = Path(str(normalized_base_file)).name

            normalized_source_key = transcript_key
            if (
                transcript_key not in parquet_row_lookup
                and normalized_base_file is not None
            ):
                normalized_source_key = normalized_base_file
            original_idx = _normalize_index(
                entry.get("original_idx", entry.get("original_index"))
            )
            meta_original_idx = _normalize_index(
                resolved_meta.get("original_idx") if resolved_meta else None
            )

            entry_source_map[idx] = (
                normalized_source_key,
                normalized_base_file,
                meta_original_idx if meta_original_idx is not None else original_idx,
            )
            resolved_parquet_idx[idx] = parquet_idx
            resolved_parquet_meta[idx] = resolved_meta

        cum_sentences = 0
        previous_sentence_embeddings: List[np.ndarray] = []
        label_first_speaker: Dict[str, Optional[str]] = {}
        normalized_speakers = [_normalize_speaker_name(e.get("speaker")) for e in entries]
        speaker_word_shares = (
            compute_speaker_word_shares(entries, text_field)
            if has_expertise_targets
            else {}
        )

        for idx, entry in enumerate(entries):
            content = entry.get(text_field)
            content_key = content.strip() if isinstance(content, str) else None
            expertise_gt = _resolve_expertise(entry)
            expertise_pred_model = _EXPERTISE_PRED_MAP.get(content_key) if content_key else None

            info = entry_info_by_idx.get(idx)
            rehash_value = compute_rehash_for_entry(idx, mean_embeddings_map)
            influence_value: Optional[float] = None
            influence_calc: Optional[Dict[str, Any]] = None
            future_name_mentions: Optional[int] = None

            if _is_target_entry(entry) and has_expertise_targets and expertise_gt is not None:
                dbpedia_coverage = dbpedia_word_proportion(content) if content else 0.0
                dbpedia_coverage_strict = 0.0
                normalized_speaker = normalized_speakers[idx]
                if content:
                    dbpedia_coverage_strict, _ = dbpedia_strict_word_proportion(
                        content, label_first_speaker, normalized_speaker
                    )

                entry["expertise_gt"] = expertise_gt
                entry["expertise_pred_model"] = expertise_pred_model
                entry["dbpedia_coverage"] = dbpedia_coverage
                entry["dbpedia_coverage_strict"] = dbpedia_coverage_strict
                entry["speaker_words"] = speaker_word_shares.get(idx)

            if info is not None:
                raw = info["embed_sim_raw"]
                sent_count = info["sent_count"]
                sentence_clusters = info["clusters_present"]
                new_clusters = info["new_clusters"]
                sentence_embeddings = info.get("sentence_embeddings")

                cum_sentences += sent_count

                if _is_target_entry(entry):
                    entry["embed_sim_raw"] = raw

                    k = max(1, cum_sentences - 1)
                    denom = 1.0 - predicted_one_minus_sim(k)
                    scaled = raw if denom <= 0.0 or not np.isfinite(denom) else raw / (denom * 1.4)
                    scaled = max(min(scaled, 1.0), -1.0)

                    entry["embed_sim"] = float(scaled)
                    entry["cum_sentences"] = cum_sentences
                    entry["sentence_clusters"] = sentence_clusters
                    entry["new_sentence_clusters"] = new_clusters
                    entry["rehash"] = None if rehash_value is None else float(rehash_value)

                    topic_novelty = sum(float(cluster_freq_map.get(cluster, 0.0)) for cluster in new_clusters)
                    entry["topic_novelty"] = float(topic_novelty)

                    entry["variety"] = len(sentence_clusters)

                    inv_freqs: List[float] = []
                    for cluster in sentence_clusters:
                        freq = cluster_freq_map.get(cluster)
                        if freq is None or freq <= 0.0:
                            continue
                        inv_freqs.append(1.0 / float(freq))
                    entry["uniqueness"] = float(sum(inv_freqs) / len(inv_freqs)) if inv_freqs else None

                    focus_score = None
                    if isinstance(sentence_embeddings, np.ndarray):
                        focus_score = compute_focus_score_for_entry(
                            sentence_embeddings,
                            previous_sentence_embeddings,
                        )
                    entry["focus_score"] = None if focus_score is None else float(focus_score)

                if isinstance(sentence_embeddings, np.ndarray) and sentence_embeddings.size:
                    previous_sentence_embeddings.append(sentence_embeddings)

            else:
                if _is_target_entry(entry):
                    entry["embed_sim_raw"] = None
                    entry["embed_sim"] = None
                    entry["sentence_clusters"] = []
                    entry["new_sentence_clusters"] = []
                    entry["cum_sentences"] = cum_sentences - 1
                    entry["topic_novelty"] = 0.0
                    entry["variety"] = 0
                    entry["uniqueness"] = None
                    entry["focus_score"] = None
                    entry["rehash"] = None

            if _is_target_entry(entry):
                if "importance" in entry:
                    influence_value, influence_calc = compute_influence_for_entry(
                        idx,
                        mean_embeddings_map,
                        entry_source_map,
                        resolved_parquet_idx,
                        resolved_parquet_meta,
                        return_details=True,
                    )
                else:
                    influence_calc = {"reason": "missing importance label"}
            else:
                entry.pop("influence", None)

            future_name_mentions = count_name_mentions_in_future_entries(
                entries, idx, text_field
            )
            entry["future_name_mentions"] = future_name_mentions

            if _is_target_entry(entry):
                entry["influence"] = None if influence_value is None else float(influence_value)

                source_key = Path(str(entry.get("source_file") or name)).name
                grouped_influence_details.setdefault(source_key, []).append(
                    {
                        "index": idx,
                        "entry_idx": entry.get("entry_idx", entry.get("index")),
                        "original_idx": entry.get("original_idx", entry.get("original_index")),
                        text_field: content,
                        "importance": entry.get("importance"),
                        "influence": entry.get("influence"),
                        "calculations": influence_calc,
                    }
                )

        target_entries = [entry for entry in entries if _is_target_entry(entry)]
        if not target_entries:
            print(f"⚠️  {name}: no target entries after processing; skipping")
            continue

        first_source = Path(str(target_entries[0].get("source_file") or name)).name
        grouped_payload = grouped_payloads.setdefault(
            first_source,
            {"source_file": first_source, "text_field": text_field},
        )
        grouped_entries = get_entries_list(grouped_payload, minutes=args.minutes)
        if grouped_entries is None:
            grouped_entries = []
            _set_entries_list(grouped_payload, grouped_entries, minutes=args.minutes)
        grouped_entries.extend(target_entries)

        if args.wfs_debug and wfs_debug_rows:
            grouped_wfs_debug.setdefault(first_source, []).extend(wfs_debug_rows)

    for source_file, details in sorted(grouped_influence_details.items()):
        sidecar_out = args.output_dir / (Path(source_file).stem + ".influence.json")
        payload = {
            "source_file": source_file,
            "text_field": text_field,
            "entries": details,
        }
        sidecar_out.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"📝 Wrote influence calculations to {sidecar_out.name}")

    for source_file, payload in sorted(grouped_payloads.items()):
        out_path = args.output_dir / (Path(source_file).stem + ".with_sims.json")
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"✅ {source_file} → {out_path.name}")

    if args.wfs_debug:
        for source_file, debug_rows in sorted(grouped_wfs_debug.items()):
            debug_out = args.output_dir / (Path(source_file).stem + ".wfsdebug.json")
            debug_payload = {
                "source_file": source_file,
                "text_field": text_field,
                "entries": debug_rows,
            }
            debug_out.write_text(
                json.dumps(debug_payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"📝 Wrote weighted future sentiment debug to {debug_out.name}")


if __name__ == "__main__":
    main()
