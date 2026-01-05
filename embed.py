#!/usr/bin/env python3
"""
Use precomputed sentence embeddings (from sentence_embeddings_with_clusters.parquet)
to compute per-entry redundancy-style similarity scores AND cluster coverage.

Pipeline:

1. Load Parquet:
   - Must contain columns:
       • transcript (str)  : JSON filename (e.g., "transcript1.json")
       • entry_idx (int)   : index of the passage within that transcript
       • sent_idx (int)    : index of the sentence within the passage
       • embedding         : list[float]
       • cluster           : HDBSCAN label for the sentence (int, may include -1 for noise)

2. For each transcript:
   - Sort sentences by (entry_idx, sent_idx) to get chronological order.
   - L2-normalize embeddings.
   - For each sentence k, compute:
         max_prev_sim[k] = max_{j < k} cosine(emb[k], emb[j])
     (Backward-only similarity. If k == 0, max_prev_sim = 0.0.)

3. Aggregate to per-entry (passage) similarity and cluster sets:
   - For each (transcript, entry_idx):
         embed_sim_raw     = mean(max_prev_sim) over all sentences in that entry
         sent_count        = number of sentences in that entry
         sentence_clusters = sorted list of unique cluster labels in that entry
                             (NaNs are dropped; -1 is kept if present)

   - Within each transcript, iterate entries in ascending entry_idx:
         new_sentence_clusters for entry e =
             sentence_clusters(e) minus union of sentence_clusters of all earlier entries.

4. Rescaling (same logic as your previous script):
   - Maintain cumulative sentence count per transcript:
         cum_sentences starts at 0.
         For each entry in order:
             sent_count = number of sentences in this entry
             cum_sentences += sent_count
   - For entry with at least one sentence:
         k = max(1, cum_sentences - 1)   # 0-based "global sentence index"
         denom = 1 - predicted_one_minus_sim(k)
         embed_sim = embed_sim_raw / (denom * 1.4)
         clamp embed_sim to [-1, 1].
   - For entries with no sentences or no parquet rows:
         embed_sim_raw = None
         embed_sim     = None
         cum_sentences = cum_sentences - 1

5. For each transcript JSON under INPUT_DIR:
   - Load JSON.
   - Locate its 'transcript' or 'entries' list.
   - Attach per-entry fields:
         e["embed_sim_raw"]
         e["embed_sim"]
         e["cum_sentences"]
         e["sentence_clusters"]      (list[int])
         e["new_sentence_clusters"]  (list[int])
         e["rehash"]                 (float | None)
   - Write to OUTPUT_DIR / (stem + ".with_sims.json").

Config (via env vars if desired):
- EMBED_INPUT_DIR   (default: "generated_transcripts")
- EMBED_OUTPUT_DIR  (default: "generated_transcripts_with_predictions")
- SENTENCE_PARQUET  (default: "sentence_embeddings_with_clusters.parquet")
"""

import argparse
import os
import json
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set, Iterable
import hashlib
import math
import re
from collections import Counter
from bisect import bisect_right

import numpy as np
import pandas as pd
from math import gamma, pi
import joblib
from sentence_transformers import SentenceTransformer

# -------- Config --------
# Transcripts are expected under ./generated_transcripts (either pass a file
# path explicitly or let the default directory be used). Outputs now default to
# a separate folder so we can preserve raw transcripts while saving the
# predicted/revised versions.
INPUT_DIR = Path(os.getenv("EMBED_INPUT_DIR", "generated_transcripts"))
MINUTES_INPUT_DIR = Path(
    os.getenv("EMBED_MINUTES_INPUT_DIR", "generated_transcripts/simple_runs_minutes")
)
OUTPUT_DIR_DEFAULT = "generated_transcripts_with_predictions"
OUTPUT_DIR = Path(os.getenv("EMBED_OUTPUT_DIR", OUTPUT_DIR_DEFAULT))
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

PARQUET_PATH = Path(os.getenv("SENTENCE_PARQUET", "sentence_embeddings_with_clusters.parquet"))
CLUSTER_FREQ_PATH = Path(os.getenv("CLUSTER_FREQUENCIES", "cluster_label_frequencies.json"))
SENTIMENT_MODEL_PATH = Path(
    os.getenv("SENTIMENT_MODEL_PATH", "xgb_target_sentiment_model.joblib")
)
SENTIMENT_ENCODER_PATH = Path(
    os.getenv("SENTIMENT_ENCODER_PATH", "xgb_target_sentiment_label_encoder.joblib")
)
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

TRAINING_DIRS: Tuple[Path, ...] = (
    Path("generated_transcripts") / "redundancy_focus_annotations",
    Path("generated_transcripts") / "importance_valence_annotations",
    Path("generated_transcripts") / "expertise_topic_annotations",
)
TRAINING_TRANSCRIPT_DIRS: Tuple[Path, ...] = (
    Path("generated_transcripts") / "simple_runs",
    Path("generated_transcripts"),
)
SEGMENTED_MINUTES_DIR = Path(
    os.getenv("EMBED_SEGMENTED_MINUTES_DIR", "generated_transcripts/segmented_minutes")
)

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

# ---- Fitted nearest-neighbor model (your params) ----
_FIT_N = 22.529
_FIT_A = 4.926e-01

def _Vn(n: float) -> float:
    return pi ** (n / 2.0) / gamma(1.0 + n / 2.0)

def predicted_one_minus_sim(k: int) -> float:
    """
    f(k, n): predicted (1 - sim) using the fitted scaling law.
    k is a 0-based index (we will use cum_sentences - 1).
    """
    if k <= 0:
        return 0.0
    n = _FIT_N
    A = _FIT_A
    Vn = _Vn(n)
    return A * (gamma(1.0 + 2.0 / n) / ((k * Vn) ** (2.0 / n)))

# -------- Helpers --------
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

def normalize_rows(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


def normalized_mean(vectors: List[np.ndarray]) -> Optional[np.ndarray]:
    """Return the normalized mean of the provided 2D arrays of vectors."""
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


def cosine_similarity(vec_a: Optional[np.ndarray], vec_b: Optional[np.ndarray]) -> Optional[float]:
    if vec_a is None or vec_b is None:
        return None
    return float(vec_a.dot(vec_b))


WORD_RE = re.compile(r"[A-Za-z0-9]+")

SENTIMENT_VALUE_MAP = {"negative": -1, "neutral": 0, "positive": 1}
FUTURE_SENTIMENT_WINDOW = 5
NAME_PRESENT_WEIGHT = 1.5
NAME_ABSENT_WEIGHT = 0.5

DEBUG_MODE = False

_FINANCE_AUTOMATON = None
_FINANCE_METADATA: Optional[list] = None
_EXPERTISE_PRED_MAP: Dict[str, int] = {}

_SENTENCE_MODEL: Optional[SentenceTransformer] = None
_SENTIMENT_CLASSIFIER = None
_SENTIMENT_ENCODER = None


def _tokenize_words(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    return [match.group(0).lower() for match in WORD_RE.finditer(text)]


def encode_expertise_str(label: Any) -> Optional[int]:
    """Map expertise string or number to {0,1,2} or None."""

    if label is None:
        return None

    # Direct numeric handling (e.g., 0-10 scales). Clamp to [0, 2].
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
    """Normalize an expertise label to the 0-2 range.

    This is a light wrapper around :func:`encode_expertise_str` to keep the
    terminology consistent with other parts of the codebase.
    """

    return encode_expertise_str(label)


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
    """
    Return the total token count plus a list of (normalized label, token_count)
    matches from the DBpedia automaton.
    """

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
    """
    Proportion of word tokens covered by finance-domain DBpedia labels.
    Returns 0.0 if the index is unavailable or text is empty.
    """

    total_tokens, matches = _dbpedia_match_token_counts(text)
    if total_tokens <= 0:
        return 0.0

    covered_tokens = min(sum(count for _, count in matches), total_tokens)
    return covered_tokens / total_tokens


def dbpedia_strict_word_proportion(
    text: str,
    label_first_speaker: Dict[str, Optional[str]],
    current_speaker: Optional[str],
) -> Tuple[float, Set[str]]:
    """
    Variant of DBpedia coverage that counts labels whose first occurrence in
    the transcript belongs to the current speaker. The first speaker for a
    label is tracked in ``label_first_speaker`` and updated in-place when a
    label is encountered for the first time.

    Returns the strict coverage and the set of labels encountered in ``text`` so
    callers can update ``label_first_speaker`` for subsequent passages.
    """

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


def compute_speaker_word_shares(
    entries: List[Dict[str, Any]], text_field: str = "content"
) -> Dict[int, Optional[float]]:
    """Compute speaker-specific word ownership proportions for each entry.

    For a transcript, first compute overall word frequencies. Weight each word
    by 1/freq. For each entry, the speaker_words proportion is:

        sum_{w in entry & first_speaker[w] == speaker} (1/freq_w)
        -----------------------------------------------------------
        sum_{w in entry} (1/freq_w)
    """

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


def compute_expertise_tokens(
    entries: List[Dict[str, Any]], text_field: str = "content"
) -> Tuple[List[Set[str]], Dict[int, int], List[float], List[float]]:
    """Tokenize entries and derive expertise-related signals.

    Returns a tuple of:
    - tokens per entry (set of lowercase word tokens)
    - predicted labels keyed by entry index when a cached prediction is found
    - DBpedia coverage values per entry
    - strict DBpedia coverage values per entry (speaker-first occurrences)
    """

    content_tokens: List[Set[str]] = []
    predicted_labels: Dict[int, int] = {}
    dbpedia_coverages: List[float] = []
    dbpedia_strict_coverages: List[float] = []

    label_first_speaker: Dict[str, Optional[str]] = {}
    normalized_speakers = [_normalize_speaker_name(e.get("speaker")) for e in entries]

    for idx, entry in enumerate(entries):
        content = _get_entry_text(entry, text_field)
        tokens = set(_tokenize_words(content)) if content else set()
        content_tokens.append(tokens)

        content_key = content.strip() if content else None
        cached_pred = _EXPERTISE_PRED_MAP.get(content_key) if content_key else None
        if cached_pred is not None:
            predicted_labels[idx] = cached_pred

        coverage = dbpedia_word_proportion(content) if content else 0.0
        dbpedia_coverages.append(coverage)

        strict_coverage = 0.0
        if content:
            strict_coverage, labels_in_text = dbpedia_strict_word_proportion(
                content,
                label_first_speaker,
                normalized_speakers[idx],
            )
            if labels_in_text:
                # Track the first speaker for newly seen labels
                for label in labels_in_text:
                    label_first_speaker.setdefault(label, normalized_speakers[idx])

        dbpedia_strict_coverages.append(strict_coverage)

    return content_tokens, predicted_labels, dbpedia_coverages, dbpedia_strict_coverages


def load_expertise_pred_from_all_merged_evals(root: Path) -> Dict[str, int]:
    """Map passage content to model-predicted expertise scores (0/1/2)."""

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
    """Normalize a speaker name for comparison.

    Uses the tokenized words from the speaker string, lowercased and joined with
    spaces. Returns None when the provided value cannot be interpreted as a
    valid name.
    """

    tokens = _tokenize_words(value) if isinstance(value, str) else []
    if not tokens:
        return None
    return " ".join(tokens)


def _count_name_mentions_in_tokens(
    tokens: List[str],
    full_name_tokens: List[str],
    unique_name_tokens: Tuple[str, ...],
    unique_token_set: Optional[Set[str]] = None,
) -> int:
    if not tokens or not full_name_tokens:
        return 0

    total = 0
    i = 0
    m = len(full_name_tokens)

    if unique_token_set is None:
        unique_token_set = set(unique_name_tokens)

    while i < len(tokens):
        if m > 1 and tokens[i : i + m] == full_name_tokens:
            total += 1
            i += m
            continue

        if tokens[i] in unique_token_set:
            total += 1
        i += 1

    return total


def count_name_mentions_in_future_entries(
    entries: List[Dict[str, Any]],
    idx: int,
    text_field: str = "content",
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
            content_tokens,
            name_tokens,
            unique_name_tokens,
            unique_token_set,
        )

    return total_mentions


def debug_print(message: str) -> None:
    if DEBUG_MODE:
        print(f"[debug] {message}")


_FINANCE_AUTOMATON, _FINANCE_METADATA = _try_load_dbpedia_finance_index(
    DBPEDIA_INDEX_PATH
)
_EXPERTISE_PRED_MAP = load_expertise_pred_from_all_merged_evals(Path("."))


def sentiment_artifact_status() -> Dict[str, bool]:
    return {
        "model": SENTIMENT_MODEL_PATH.is_file(),
        "encoder": SENTIMENT_ENCODER_PATH.is_file(),
    }


def sentiment_artifacts_available() -> bool:
    status = sentiment_artifact_status()
    return all(status.values())


def _compute_sentiment_score(label_probs: Dict[str, float]) -> Tuple[str, int, float]:
    """Return (label, discrete_value, continuous_score)."""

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


def _split_into_sentences(text: str) -> List[str]:
    if not isinstance(text, str):
        return []

    # Simple sentence splitter based on punctuation; keeps meaningful segments.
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
    """Embed each entry's content, predict sentiment, and return token sets.

    Also runs the sentiment model on individual sentences within each passage.
    Returns overall passage embeddings and per-entry sentence embeddings for
    downstream weighting logic (embeddings are kept out of the JSON output).
    """

    tokens_per_entry: List[Set[str]] = []
    contents: List[str] = []
    idx_map: List[int] = []
    passage_embeddings: Dict[int, np.ndarray] = {}

    sentence_texts: List[str] = []
    sentence_entry_indices: List[int] = []
    sentence_tokens: List[Set[str]] = []
    sentence_embedding_map: Dict[int, List[Tuple[np.ndarray, Set[str]]]] = {}

    for idx, entry in enumerate(entries):
        content = _get_entry_text(entry, text_field)
        tokens = set(_tokenize_words(content)) if isinstance(content, str) else set()
        tokens_per_entry.append(tokens)
        entry["predicted_sentiment_label"] = None
        entry["predicted_sentiment_score"] = None
        entry["predicted_sentiment_probs"] = None
        entry["sentence_sentiments"] = []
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
            sentence_prob_matrix = clf.predict_proba(sentence_embeddings)
        else:
            sentence_embeddings = np.empty((0, embeddings.shape[1]))
            sentence_prob_matrix = np.empty((0, 0))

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
        entries[entry_idx]["predicted_sentiment_score"] = top_value
        entries[entry_idx]["predicted_sentiment_score"] = score
        entries[entry_idx]["predicted_sentiment_probs"] = label_probs
        passage_embeddings[entry_idx] = embeddings[row_idx]
        debug_print(
            f"Entry {entry_idx} sentiment → "
            + f"label={top_label}, value={top_value}, score={score:.3f}, probs={label_probs}"
        )

    for row_idx, entry_idx in enumerate(sentence_entry_indices):
        prob_row = sentence_prob_matrix[row_idx]
        label_probs = {
            class_labels[j]: float(prob_row[j])
            for j in range(len(class_labels))
        }

        top_label, top_value, score = _compute_sentiment_score(label_probs)
        sentence_info = {
            "sentence": sentence_texts[row_idx],
            "label": top_label,
            "value": top_value,
            "score": score,
            "probs": label_probs,
        }
        entries[entry_idx]["sentence_sentiments"].append(sentence_info)

        emb = sentence_embeddings[row_idx]
        tokens = sentence_tokens[row_idx]
        sentence_embedding_map.setdefault(entry_idx, []).append((emb, tokens))

    return tokens_per_entry, passage_embeddings, sentence_embedding_map


def compute_weighted_future_sentiment(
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
    """Attach weighted sentiment sum from the next passages.

    Considers up to the next five passages, truncated if the transcript ends or if
    the current speaker speaks again within that window. When ``block_ids`` is
    provided, the lookahead stops at the first entry whose block differs from the
    current entry, ensuring we do not cross minute/annotation blocks. The raw
    weight for the i-th considered future passage is
    ``0.66^(i-1) * named_i + (named_i - 0.5) / 2`` where ``named_i`` is 1.5 if the
    passage mentions the current speaker and 0.5 otherwise. Weights are
    normalized to sum to 1 over the used passages.
    """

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


def compute_focus_score_for_entry(
    current_embeddings: np.ndarray,
    previous_embeddings: List[np.ndarray],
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
    focus = float(max_sims.mean())
    return focus


def compute_influence_for_entry(
    entry_idx: int,
    mean_embeddings: Dict[int, Optional[np.ndarray]],
    entry_sources: Optional[Dict[int, Any]] = None,
) -> Optional[float]:
    current = mean_embeddings.get(entry_idx)
    if current is None:
        return None

    current_source = entry_sources.get(entry_idx) if entry_sources else None

    def _same_source(candidate_idx: int) -> bool:
        if entry_sources is None:
            return True
        return entry_sources.get(candidate_idx) == current_source

    future_vectors = []
    for offset in range(1, 5):
        candidate_idx = entry_idx + offset
        if not _same_source(candidate_idx):
            continue
        candidate = mean_embeddings.get(candidate_idx)
        if candidate is not None:
            future_vectors.append(candidate)

    if not future_vectors:
        return None

    sims_current = [float(current.dot(vec)) for vec in future_vectors]
    if not sims_current:
        return None

    avg_current = float(np.mean(sims_current))

    influence = avg_current

    previous_candidates = []
    for offset in range(1, 4):
        prev_idx = entry_idx - offset
        if not _same_source(prev_idx):
            continue
        prev_embedding = mean_embeddings.get(prev_idx)
        if prev_embedding is not None:
            similarity_to_current = float(current.dot(prev_embedding))
            previous_candidates.append((similarity_to_current, prev_embedding))

    if previous_candidates:
        previous_candidates.sort(key=lambda x: x[0], reverse=True)
        best_prev = previous_candidates[0][1]

        sims_prev = [float(best_prev.dot(vec)) for vec in future_vectors]
        if sims_prev:
            avg_prev = float(np.mean(sims_prev))
            influence -= avg_prev

    return influence


def compute_influence_for_sequence(
    position: int, ordered_embeddings: List[Optional[np.ndarray]]
) -> Optional[float]:
    """Compute influence using sequential neighbors rather than index offsets."""

    if position < 0 or position >= len(ordered_embeddings):
        return None

    current = ordered_embeddings[position]
    if current is None:
        return None

    future_vectors = [
        emb
        for emb in ordered_embeddings[position + 1 : position + 5]
        if emb is not None
    ]

    if not future_vectors:
        return None

    sims_current = [float(current.dot(vec)) for vec in future_vectors]
    if not sims_current:
        return None

    influence = float(np.mean(sims_current))

    previous_candidates: List[Tuple[float, np.ndarray]] = []
    for prev_pos in range(position - 1, max(-1, position - 4), -1):
        prev_embedding = ordered_embeddings[prev_pos]
        if prev_embedding is None:
            continue
        similarity_to_current = float(current.dot(prev_embedding))
        previous_candidates.append((similarity_to_current, prev_embedding))

    if previous_candidates:
        previous_candidates.sort(key=lambda x: x[0], reverse=True)
        best_prev = previous_candidates[0][1]
        sims_prev = [float(best_prev.dot(vec)) for vec in future_vectors]
        if sims_prev:
            influence -= float(np.mean(sims_prev))

    return influence


def compute_influence_components(
    position: int, ordered_embeddings: List[Optional[np.ndarray]]
) -> Optional[Dict[str, Any]]:
    """Return the components used for the influence calculation.

    Captures the indices of future entries considered, cosine similarities from
    the current entry to those futures, the prior entry chosen for comparison,
    and its similarities to the same futures. Mirrors
    :func:`compute_influence_for_sequence` so debug consumers can inspect the
    raw values that drive the influence/importance score.
    """

    if position < 0 or position >= len(ordered_embeddings):
        return None

    current = ordered_embeddings[position]
    if current is None:
        return None

    future_indices: List[int] = []
    future_vectors: List[np.ndarray] = []
    for future_pos in range(position + 1, min(len(ordered_embeddings), position + 5)):
        candidate = ordered_embeddings[future_pos]
        if candidate is not None:
            future_indices.append(future_pos)
            future_vectors.append(candidate)

    if not future_vectors:
        return None

    sims_current = [float(current.dot(vec)) for vec in future_vectors]

    previous_candidates: List[Tuple[float, int, np.ndarray]] = []
    for prev_pos in range(position - 1, max(-1, position - 4), -1):
        prev_embedding = ordered_embeddings[prev_pos]
        if prev_embedding is None:
            continue
        similarity_to_current = float(current.dot(prev_embedding))
        previous_candidates.append((similarity_to_current, prev_pos, prev_embedding))

    prior_pos: Optional[int] = None
    sims_prior: List[float] = []
    if previous_candidates:
        previous_candidates.sort(key=lambda x: x[0], reverse=True)
        _, prior_pos, prior_embedding = previous_candidates[0]
        sims_prior = [float(prior_embedding.dot(vec)) for vec in future_vectors]

    influence = float(np.mean(sims_current))
    if sims_prior:
        influence -= float(np.mean(sims_prior))

    return {
        "future_indices": future_indices,
        "current_sims": sims_current,
        "prior_pos": prior_pos,
        "prior_sims": sims_prior,
        "influence": influence,
    }


def compute_influence_components_by_index(
    entry_idx: int,
    mean_embeddings: Dict[int, Optional[np.ndarray]],
    entry_sources: Optional[Dict[int, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Influence components anchored to transcript indices.

    Uses the base transcript indices (``entry_idx``) rather than annotation
    sequence position so the prior comparison passage comes directly from the
    neighboring entries in the originating transcript/minutes file.
    """

    if entry_idx < 0:
        return None

    current = mean_embeddings.get(entry_idx)
    if current is None:
        return None

    current_source = entry_sources.get(entry_idx) if entry_sources else None

    def _same_source(candidate_idx: int) -> bool:
        if entry_sources is None:
            return True
        return entry_sources.get(candidate_idx) == current_source

    future_indices: List[int] = []
    future_vectors: List[np.ndarray] = []
    for offset in range(1, 5):
        candidate_idx = entry_idx + offset
        if not _same_source(candidate_idx):
            continue
        candidate = mean_embeddings.get(candidate_idx)
        if candidate is None:
            continue
        future_indices.append(candidate_idx)
        future_vectors.append(candidate)

    if not future_vectors:
        return None

    sims_current = [float(current.dot(vec)) for vec in future_vectors]

    previous_candidates: List[Tuple[float, int, np.ndarray]] = []
    for offset in range(1, 4):
        prev_idx = entry_idx - offset
        if not _same_source(prev_idx):
            continue
        prev_embedding = mean_embeddings.get(prev_idx)
        if prev_embedding is None:
            continue
        similarity_to_current = float(current.dot(prev_embedding))
        previous_candidates.append((similarity_to_current, prev_idx, prev_embedding))

    prior_index: Optional[int] = None
    sims_prior: List[float] = []
    if previous_candidates:
        previous_candidates.sort(key=lambda x: x[0], reverse=True)
        _, prior_index, prior_embedding = previous_candidates[0]
        sims_prior = [float(prior_embedding.dot(vec)) for vec in future_vectors]

    influence = float(np.mean(sims_current))
    if sims_prior:
        influence -= float(np.mean(sims_prior))

    return {
        "future_indices": future_indices,
        "current_sims": sims_current,
        "prior_index": prior_index,
        "prior_pos": prior_index,
        "prior_sims": sims_prior,
        "influence": influence,
    }


def compute_rehash_for_entry(
    entry_idx: int, mean_embeddings: Dict[int, Optional[np.ndarray]], min_gap: int = 6
) -> Optional[float]:
    """
    Return the maximum cosine similarity between the current entry and any entry
    that is at least ``min_gap`` indices behind it.
    """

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


def per_row_max_cosine_prev_only(emb: np.ndarray) -> List[float]:
    """
    Given (n,d) normalized embeddings in chronological order, compute for each row k:
      max_{j < k} dot(emb[k], emb[j])
    If no j < k exists (k == 0), return 0.0 for that row.
    Returns a list of floats in [-1,1].
    """
    n = emb.shape[0]
    if n == 0:
        return []
    out: List[float] = []
    for k in range(n):
        sims = emb[k].dot(emb[:k].T)  # shape (k,)
        m = float(np.max(sims)) if sims.size else 0.0
        # clamp
        if m > 1.0:
            m = 1.0
        elif m < -1.0:
            m = -1.0
        out.append(m)
    return out

# -------- Core: compute per-entry sims & clusters from parquet --------
def compute_entry_sims_from_parquet(
    parquet_path: Path,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """
    Returns:
        per_transcript: dict[transcript_name][entry_idx] = {
            "embed_sim_raw": float,
            "sent_count": int,
            "clusters_present": List[int],
            "new_clusters": List[int],
        }
    """
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    df = pd.read_parquet(parquet_path)

    required_cols = {"transcript", "entry_idx", "sent_idx", "embedding", "cluster"}
    missing = required_cols - set(df.columns)
    if missing:
        raise RuntimeError(f"Parquet is missing required columns: {missing}")

    df = df.copy()
    cols = ["transcript", "entry_idx", "sent_idx", "embedding", "cluster"]
    include_base_file = "base_file" in df.columns
    if include_base_file:
        cols.append("base_file")

    df = df[cols]

    per_transcript: Dict[str, Dict[int, Dict[str, Any]]] = {}

    # Work per transcript
    for transcript_name, g in df.groupby("transcript", sort=False):
        # Sort chronologically within transcript
        g = g.sort_values(["entry_idx", "sent_idx"], kind="mergesort")

        base_aliases = set()
        if include_base_file and "base_file" in g:
            for value in g["base_file"].dropna():
                candidate = Path(str(value)).name
                if candidate:
                    base_aliases.add(candidate)

        # Stack embeddings
        embs = np.vstack(g["embedding"].to_numpy())  # shape (n,d)
        embs = normalize_rows(embs)
        g = g.assign(norm_embedding=list(embs))

        # Compute per-sentence max-prev similarity
        max_prev = per_row_max_cosine_prev_only(embs)  # len == len(g)
        g = g.assign(max_prev_sim=max_prev)

        # Cluster counts for weighting similarities
        cluster_counts = (
            g["cluster"].dropna().astype(int).value_counts().to_dict()
        )

        # Aggregate cluster labels per entry_idx
        # (drop NaNs, cast to int, unique, sorted)
        agg_clusters: Dict[int, List[int]] = {}
        entry_embeddings: Dict[int, np.ndarray] = {}
        for entry_idx, sub in g.groupby("entry_idx"):
            clusters = (
                sub["cluster"]
                .dropna()
                .astype(int)
                .unique()
                .tolist()
            )
            clusters = sorted(clusters)
            agg_clusters[int(entry_idx)] = clusters

            emb_rows = sub["norm_embedding"].to_numpy()
            if emb_rows.size:
                entry_embeddings[int(entry_idx)] = np.vstack(emb_rows)
            else:
                entry_embeddings[int(entry_idx)] = np.empty((0, embs.shape[1]))

        # Build temporary per-entry dict (without "new_clusters" yet)
        per_entry_temp: Dict[int, Dict[str, Any]] = {}
        for entry_idx, sub in g.groupby("entry_idx"):
            clusters_present = agg_clusters.get(int(entry_idx), [])
            sentence_matrix = entry_embeddings.get(int(entry_idx), np.empty((0, embs.shape[1])))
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

            per_entry_temp[int(entry_idx)] = {
                "embed_sim_raw": mean_sim,
                "sent_count": sent_count,
                "clusters_present": clusters_present,
                "sentence_embeddings": sentence_matrix,
                "mean_embedding": mean_embedding,
            }

        # Now compute "new_clusters" per entry in chronological order
        seen_clusters = set()
        per_entry_final: Dict[int, Dict[str, Any]] = {}
        for entry_idx in sorted(per_entry_temp.keys()):
            info = per_entry_temp[entry_idx]
            clusters_present = info["clusters_present"]
            # New clusters first introduced in this entry
            new_clusters = [c for c in clusters_present if c not in seen_clusters]
            seen_clusters.update(clusters_present)

            info_with_new = dict(info)
            info_with_new["new_clusters"] = new_clusters
            per_entry_final[entry_idx] = info_with_new

        per_transcript[transcript_name] = per_entry_final

        # Allow lookups by base_file for annotation payloads when available.
        for alias in sorted(base_aliases):
            if alias not in per_transcript:
                per_transcript[alias] = per_entry_final

    return per_transcript

# -------- Apply to JSON transcripts --------
def attach_sims_to_transcripts(
    per_transcript: Dict[str, Dict[int, Dict[str, Any]]],
    cluster_freq_map: Dict[int, float],
    training: bool = False,
    training_files: Optional[List[Path]] = None,
    *,
    use_minutes: bool = False,
    input_files: Optional[List[Path]] = None,
    wfs_debug: bool = False,
    importance_debug_use_base_transcript: bool = False,
) -> None:
    """
    For each JSON in INPUT_DIR, if its name appears in per_transcript, attach:
        e["embed_sim_raw"]
        e["embed_sim"]
        e["cum_sentences"]
        e["sentence_clusters"]
        e["new_sentence_clusters"]
        e["rehash"]
    and write OUTPUT_DIR / (stem + ".with_sims.json").
    """
    if input_files is not None:
        json_files = input_files
    else:
        json_files = (
            training_files
            if training and training_files is not None
            else list_candidate_jsons(MINUTES_INPUT_DIR if use_minutes else INPUT_DIR)
        )
    if not json_files:
        print(f"No JSON files found in {INPUT_DIR}")
        return

    for path in json_files:
        name = path.name
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = get_entries_list(data, minutes=use_minutes)
        file_requested_expertise = data.get("requested_expertise")
        wfs_debug_rows: List[Dict[str, Any]] = []

        if entries is None:
            if use_minutes and isinstance(data.get("annotations"), list):
                attach_sims_to_annotations(
                    per_transcript,
                    cluster_freq_map,
                    [path],
                    use_minutes=use_minutes,
                    training=training,
                    wfs_debug=wfs_debug,
                    importance_debug_use_base_transcript=importance_debug_use_base_transcript,
                )
                continue

            out_path = OUTPUT_DIR / (path.stem + ".with_sims.json")
            data["_embed_note"] = "No 'transcript' or 'entries' list found."
            out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"⚠️  {name}: no transcript/entries list; wrote {out_path.name}")
            continue

        text_field = "minute" if use_minutes else "content"
        content_tokens, passage_embeddings, sentence_embedding_map = predict_entry_sentiments(
            entries, text_field
        )
        wfs_debug_rows = compute_weighted_future_sentiment(
            entries,
            content_tokens,
            passage_embeddings,
            sentence_embedding_map,
            text_field=text_field,
            debug=wfs_debug,
            debug_first_entry_only=use_minutes,
        )

        entry_sims = per_transcript.get(name, {})
        cum_sentences = 0
        previous_sentence_embeddings: List[np.ndarray] = []
        mean_embeddings_map: Dict[int, Optional[np.ndarray]] = {
            idx: info.get("mean_embedding")
            for idx, info in entry_sims.items()
        }
        entry_source_map: Dict[int, Optional[str]] = {}
        for idx, info in entry_sims.items():
            source: Optional[str] = None
            if isinstance(info, dict):
                source = info.get("source_file") or info.get("base_file")
            entry_source_map[idx] = source or name
        label_first_speaker: Dict[str, Optional[str]] = {}
        normalized_speakers = [_normalize_speaker_name(e.get("speaker")) for e in entries]
        speaker_word_shares = compute_speaker_word_shares(entries, text_field)

        for idx, e in enumerate(entries):
            content = _get_entry_text(e, text_field)
            content_key = content.strip() if content else None
            expertise_value = e.get("expertise")
            if not expertise_value:
                expertise_value = e.get("requested_expertise")
            if not expertise_value:
                expertise_value = file_requested_expertise
            expertise_gt = encode_expertise_str(expertise_value)
            expertise_pred_model = (
                _EXPERTISE_PRED_MAP.get(content_key) if content_key else None
            )
            dbpedia_coverage = dbpedia_word_proportion(content) if content else 0.0
            dbpedia_coverage_strict = 0.0
            normalized_speaker = normalized_speakers[idx]
            if content:
                dbpedia_coverage_strict, _ = dbpedia_strict_word_proportion(
                    content, label_first_speaker, normalized_speaker
                )

            info = entry_sims.get(idx)
            influence_value = compute_influence_for_entry(
                idx, mean_embeddings_map, entry_source_map
            )
            rehash_value = compute_rehash_for_entry(idx, mean_embeddings_map)
            future_name_mentions = count_name_mentions_in_future_entries(
                entries, idx, text_field
            )

            e["dict_expertise"] = {
                "expertise_gt": expertise_gt,
                "expertise_pred_model": expertise_pred_model,
                "dbpedia_coverage": dbpedia_coverage,
                "dbpedia_coverage_strict": dbpedia_coverage_strict,
                "speaker_words": speaker_word_shares.get(idx),
            }

            if info is not None:
                raw = info["embed_sim_raw"]
                sent_count = info["sent_count"]
                sentence_clusters = info["clusters_present"]
                new_clusters = info["new_clusters"]
                sentence_embeddings = info.get("sentence_embeddings")

                cum_sentences += sent_count

                # Store raw similarity
                e["embed_sim_raw"] = raw

                # Scale by predicted sim = 1 - f(k, n), skipping k == 0
                k = max(1, cum_sentences - 1)  # 0-based global sentence index
                denom = 1.0 - predicted_one_minus_sim(k)  # predicted cosine similarity

                if denom <= 0.0 or not math.isfinite(denom):
                    scaled = raw  # fallback: leave unchanged
                else:
                    scaled = raw / (denom * 1.4)

                # clamp for numeric sanity
                if scaled > 1.0:
                    scaled = 1.0
                elif scaled < -1.0:
                    scaled = -1.0

                e["embed_sim"] = float(scaled)
                e["cum_sentences"] = cum_sentences
                e["sentence_clusters"] = sentence_clusters
                e["new_sentence_clusters"] = new_clusters
                e["rehash"] = None if rehash_value is None else float(rehash_value)

                topic_novelty = sum(
                    float(cluster_freq_map.get(cluster, 0.0))
                    for cluster in new_clusters
                )
                e["topic_novelty"] = float(topic_novelty)

                variety = len(sentence_clusters)
                e["variety"] = variety

                inv_freqs: List[float] = []
                for cluster in sentence_clusters:
                    freq = cluster_freq_map.get(cluster)
                    if freq is None or freq <= 0.0:
                        continue
                    inv_freqs.append(1.0 / float(freq))
                if inv_freqs:
                    e["uniqueness"] = float(sum(inv_freqs) / len(inv_freqs))
                else:
                    e["uniqueness"] = None

                focus_score = None
                if isinstance(sentence_embeddings, np.ndarray):
                    focus_score = compute_focus_score_for_entry(
                        sentence_embeddings,
                        previous_sentence_embeddings,
                    )
                e["focus_score"] = None if focus_score is None else float(focus_score)

                if (
                    isinstance(sentence_embeddings, np.ndarray)
                    and sentence_embeddings.size
                ):
                    previous_sentence_embeddings.append(sentence_embeddings)

            else:
                # Entry has no sentences (or no row in parquet)
                e["embed_sim_raw"] = None
                e["embed_sim"] = None
                e["sentence_clusters"] = []
                e["new_sentence_clusters"] = []
                e["cum_sentences"] = cum_sentences - 1
                e["topic_novelty"] = 0.0
                e["variety"] = 0
                e["uniqueness"] = None
                e["focus_score"] = None
                e["rehash"] = None

            e["influence"] = None if influence_value is None else float(influence_value)
            e["future_name_mentions"] = future_name_mentions

        out_path = OUTPUT_DIR / (path.stem + ".with_sims.json")
        out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"✅ {name} → {out_path.name}")

        if wfs_debug and wfs_debug_rows:
            debug_out = OUTPUT_DIR / (path.stem + ".wfsdebug.json")
            debug_payload = {
                "source_file": name,
                "text_field": text_field,
                "entries": wfs_debug_rows,
            }
            if alias_embedding_used:
                debug_payload["alias_warning"] = True
                debug_payload["alias_transcript"] = selected_candidate
            debug_out.write_text(
                json.dumps(debug_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"📝 {name} → {debug_out.name}")

def _annotations_iter(
    annotations: Iterable[Dict[str, Any]], *, use_minutes: bool = False
) -> Iterable[Tuple[int, Dict[str, Any], int]]:
    """Yield each annotation block with a resolved transcript entry index.

    The index prefers explicit metadata (e.g., ``insert_index`` or
    ``window_start``) so similarity scores align with the originating simple
    transcript entry. If no metadata is available, fall back to a sequential
    counter to preserve prior behavior.
    """

    def _to_int(value: Any) -> Optional[int]:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)) and math.isfinite(value):
            return int(value)
        if isinstance(value, str) and value.strip().lstrip("-+").isdigit():
            try:
                return int(value.strip())
            except ValueError:
                return None
        return None

    def _resolve_idx(
        block: Any, ann: Any, block_offset: int, fallback_idx: int
    ) -> int:
        candidates = []
        for obj in (
            block,
            block.get("entry") if isinstance(block, dict) else None,
            ann,
        ):
            if not isinstance(obj, dict):
                continue
            for key in ("insert_index", "entry_idx", "entry_index"):
                idx_val = _to_int(obj.get(key))
                if idx_val is not None:
                    return idx_val
            window_start = _to_int(obj.get("window_start"))
            if window_start is not None:
                candidates.append(window_start + block_offset)

        if candidates:
            return candidates[0]
        return fallback_idx

    idx = 0
    group_id = 0
    entry_keys = (
        "minute_entries",
        "minute_entry",
        "entries",
    ) if use_minutes else ("entries",)

    for ann in annotations:
        if isinstance(ann, dict):
            handled = False
            for key in entry_keys:
                blocks = ann.get(key)
                if isinstance(blocks, list):
                    for offset, block in enumerate(blocks):
                        yield _resolve_idx(block, ann, offset, idx), block, group_id
                        idx += 1
                    handled = True
                    group_id += 1
                    break
            if handled:
                continue

        yield _resolve_idx(ann, ann, 0, idx), ann, group_id
        idx += 1
        group_id += 1


def _infer_source_transcript_name(data: Dict[str, Any], default_name: str) -> str:
    """
    Infer the originating simple transcript name for an annotation payload.

    The base transcript is usually stored under ``base_file`` within each
    annotation entry. When absent, fall back to a deterministic mapping from
    the annotation filename (e.g., ``annotations_<name>.json`` → ``<name>.json``)
    or ultimately the raw filename itself.
    """

    def _normalize(candidate: Optional[str]) -> Optional[str]:
        if isinstance(candidate, str) and candidate.strip():
            return Path(candidate).name
        return None

    annotations = data.get("annotations")
    if isinstance(annotations, list):
        for ann in annotations:
            if not isinstance(ann, dict):
                continue

            candidate = _normalize(ann.get("base_file"))
            if candidate:
                return candidate

            entries = ann.get("entries")
            if isinstance(entries, list):
                for block in entries:
                    if not isinstance(block, dict):
                        continue
                    candidate = _normalize(block.get("base_file"))
                    if candidate:
                        return candidate

    if default_name.startswith("annotations_"):
        stripped = default_name[len("annotations_") :]
        return stripped

    return default_name


def _load_transcript_entries(
    candidate_names: List[str], *, use_minutes: bool = False
) -> Optional[List[Dict[str, Any]]]:
    """Attempt to load transcript entries from a list of candidate filenames."""

    seen_paths: Set[Path] = set()

    def _candidate_paths(name: str) -> List[Path]:
        base_path = Path(name)

        if ".with_sims" in base_path.name:
            cleaned_name = base_path.name.replace(".with_sims", "")
            base_path = base_path.with_name(cleaned_name)

        base_variants = [base_path]
        if base_path.suffix != ".json":
            base_variants.append(base_path.with_suffix(".json"))

        def _minutes_variants(variant: Path) -> List[Path]:
            if "_minutes" in variant.name:
                return []

            minutes_name = variant.stem + "_minutes"
            if variant.suffix:
                minutes_name += variant.suffix
            minutes_variant = variant.with_name(minutes_name)

            variants: List[Path] = [minutes_variant]
            if minutes_variant.suffix != ".json":
                variants.append(minutes_variant.with_suffix(".json"))
            return variants

        minutes_variants: List[Path] = []
        if use_minutes:
            seen_minutes: Set[Path] = set()
            for variant in base_variants:
                for minutes_variant in _minutes_variants(variant):
                    if minutes_variant not in seen_minutes:
                        seen_minutes.add(minutes_variant)
                        minutes_variants.append(minutes_variant)

        paths: List[Path] = []

        def _append_paths(variants: List[Path], roots: List[Path]) -> None:
            for variant in variants:
                if variant.is_absolute():
                    paths.append(variant)
                else:
                    for root in roots:
                        paths.append(root / variant)

        if use_minutes and minutes_variants:
            minutes_roots = [MINUTES_INPUT_DIR, SEGMENTED_MINUTES_DIR]
            _append_paths(minutes_variants, minutes_roots)

        search_roots = [INPUT_DIR, Path(".")]
        if use_minutes:
            search_roots.extend([MINUTES_INPUT_DIR, SEGMENTED_MINUTES_DIR])
        search_roots.extend(TRAINING_TRANSCRIPT_DIRS)

        _append_paths(base_variants + minutes_variants, search_roots)
        return paths

    for candidate in candidate_names:
        for path in _candidate_paths(candidate):
            if path in seen_paths:
                continue
            if OUTPUT_DIR in path.parents or ".with_sims" in path.name:
                continue
            seen_paths.add(path)
            if not path.is_file():
                continue

            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue

            entries = get_entries_list(data, minutes=use_minutes)
            if entries is not None:
                return entries

    return None


def attach_sims_to_annotations(
    per_transcript: Dict[str, Dict[int, Dict[str, Any]]],
    cluster_freq_map: Dict[int, float],
    files: List[Path],
    *,
    use_minutes: bool = False,
    training: bool = False,
    wfs_debug: bool = False,
    importance_debug_use_base_transcript: bool = False,
) -> None:
    for path in files:
        name = path.name
        data = json.loads(path.read_text(encoding="utf-8"))
        annotations = data.get("annotations")
        wfs_debug_rows: List[Dict[str, Any]] = []
        importance_debug_rows: List[Dict[str, Any]] = []
        if not isinstance(annotations, list):
            out_path = OUTPUT_DIR / (path.stem + ".with_sims.json")
            data["_embed_note"] = "No 'annotations' list found."
            out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"⚠️  {name}: no annotations list; wrote {out_path.name}")
            continue

        annotation_type = path.parent.name
        entry_keys = (
            "minute_entries",
            "minute_entry",
            "entries",
        ) if use_minutes else ("entries",)

        root_requested_expertise = data.get("requested_expertise")
        if use_minutes and annotation_type == SEGMENTED_MINUTES_DIR.name:
            source_file = data.get("source_file")
            candidates: List[str] = [path.name]
            if isinstance(source_file, str):
                candidates.append(source_file)
                candidates.append(str(Path(source_file).parent.name))
            for candidate in candidates:
                if not candidate:
                    continue
                if "importance_valence_annotations" in candidate:
                    annotation_type = "importance_valence_annotations"
                    break
                if "expertise_topic_annotations" in candidate:
                    annotation_type = "expertise_topic_annotations"
                    break
                if "redundancy_focus_annotations" in candidate:
                    annotation_type = "redundancy_focus_annotations"
                    break

        if use_minutes and annotation_type not in {
            "importance_valence_annotations",
            "expertise_topic_annotations",
            "redundancy_focus_annotations",
        }:
            # Heuristically detect importance/valence minutes payloads so that
            # sentiment prediction (including weighted future sentiment) runs
            # for minutes JSONs stored outside the standard annotation folders.
            ann_list = data.get("annotations")

            def _is_minutes_importance_block(block: Any) -> bool:
                if not isinstance(block, dict):
                    return False
                keys = {
                    "requested_importance",
                    "requested_response_valence",
                    "requested_first_passage_valence",
                }
                return any(key in block for key in keys)

            if isinstance(ann_list, list) and any(
                _is_minutes_importance_block(a) for a in ann_list
            ):
                annotation_type = "importance_valence_annotations"

        run_sentiment = annotation_type == "importance_valence_annotations"
        text_field = "minute" if use_minutes else "content"

        def _annotation_entry(block: Any) -> Optional[Dict[str, Any]]:
            if not isinstance(block, dict):
                return None

            if use_minutes:
                if isinstance(block.get("minute_entry"), dict):
                    return block.get("minute_entry")
                if isinstance(block.get("minute"), str):
                    return block
            entry = block.get("entry") if isinstance(block, dict) else None
            if isinstance(entry, dict):
                return entry
            return block if isinstance(block, dict) else None

        block_requested_expertise: Dict[int, Any] = {}
        for ann in annotations:
            if not isinstance(ann, dict):
                continue
            ann_requested_expertise = ann.get("requested_expertise")
            if ann_requested_expertise:
                block_requested_expertise[id(ann)] = ann_requested_expertise

            for key in entry_keys:
                blocks = ann.get(key)
                if not isinstance(blocks, list):
                    continue
                for block in blocks:
                    if not isinstance(block, dict):
                        continue
                    block_value = block.get("requested_expertise")
                    if block_value:
                        block_requested_expertise[id(block)] = block_value
                    if ann_requested_expertise and id(block) not in block_requested_expertise:
                        block_requested_expertise[id(block)] = ann_requested_expertise

        resolved_annotations = list(_annotations_iter(annotations, use_minutes=use_minutes))

        def _minutes_entries_signature(
            entries: Optional[List[Dict[str, Any]]], text_field: str
        ) -> Optional[Tuple[int, str]]:
            if not isinstance(entries, list):
                return None

            texts: List[str] = []
            for entry in entries:
                text = _get_entry_text(entry, text_field)
                texts.append(text if text is not None else "")

            joined = "\n".join(texts)
            digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()
            return len(texts), digest

        annotation_entry_texts: Dict[int, str] = {}
        minutes_payload_signature: Optional[Tuple[int, str]] = None
        minutes_signature_source: Optional[str] = None
        if use_minutes:
            payload_minutes = get_entries_list(data, minutes=True)
            if isinstance(payload_minutes, list):
                minutes_payload_signature = _minutes_entries_signature(
                    payload_minutes, text_field
                )
                minutes_signature_source = "payload"

            for entry_idx, block, _ in resolved_annotations:
                entry = _annotation_entry(block)
                text = _get_entry_text(entry or {}, text_field)
                if text is not None:
                    annotation_entry_texts[entry_idx] = text

            if minutes_payload_signature is None:
                ordered_annotation_entries = [
                    _annotation_entry(block) or {} for _, block, _ in resolved_annotations
                ]
                minutes_payload_signature = _minutes_entries_signature(
                    ordered_annotation_entries, text_field
                )
                if minutes_payload_signature:
                    minutes_signature_source = "annotations"

        entry_positions: Dict[int, int] = {}
        # Predict sentiments for the five-block importance/valence annotations only
        if run_sentiment:
            all_entries: List[Dict[str, Any]] = []
            block_ids: List[int] = []
            for _, block, group_id in resolved_annotations:
                entry = _annotation_entry(block)
                if entry is not None:
                    entry_positions[id(entry)] = len(all_entries)
                    all_entries.append(entry)
                    block_ids.append(group_id)
            content_tokens, passage_embeddings, sentence_embedding_map = predict_entry_sentiments(
                all_entries, text_field
            )
            wfs_debug_rows = compute_weighted_future_sentiment(
                all_entries,
                content_tokens,
                passage_embeddings,
                sentence_embedding_map,
                block_ids=block_ids,
                text_field=text_field,
                debug=wfs_debug,
                debug_first_entry_only=use_minutes,
            )

        def _collect_candidates() -> List[str]:
            candidates: List[str] = []

            # 1) Exact annotation filename used in the parquet "transcript" column.
            candidates.append(name)

            # 2) Inferred transcript name from base_file or naming patterns.
            inferred = _infer_source_transcript_name(data, name)
            if inferred not in candidates:
                candidates.append(inferred)

            # 3) Explicit base_file declarations attached to annotations or blocks.
            base_files: Set[str] = set()
            for ann in annotations:
                if isinstance(ann, dict):
                    for value in (ann.get("base_file"),):
                        if isinstance(value, str) and value.strip():
                            base_files.add(Path(value).name)
                    entries = ann.get("entries")
                    if isinstance(entries, list):
                        for block in entries:
                            if isinstance(block, dict):
                                value = block.get("base_file")
                                if isinstance(value, str) and value.strip():
                                    base_files.add(Path(value).name)

            for bf in sorted(base_files):
                if bf not in candidates:
                    candidates.append(bf)

            return candidates

        candidates = _collect_candidates()

        def _validate_minutes_candidate(
            candidate_name: str, candidate_sims: Dict[int, Dict[str, Any]]
        ) -> Tuple[bool, Optional[Tuple[int, str]]]:
            if not use_minutes:
                return True, None

            candidate_entries = _load_transcript_entries(
                [candidate_name], use_minutes=True
            )
            candidate_signature = _minutes_entries_signature(
                candidate_entries, text_field
            )

            if minutes_payload_signature and candidate_signature:
                if candidate_signature != minutes_payload_signature:
                    return False, candidate_signature

            if annotation_entry_texts:
                if candidate_entries:
                    for idx, expected_text in annotation_entry_texts.items():
                        if idx >= len(candidate_entries):
                            return False, candidate_signature
                        candidate_text = _get_entry_text(
                            candidate_entries[idx], text_field
                        )
                        if candidate_text != expected_text:
                            return False, candidate_signature
                else:
                    missing_idx = any(
                        idx not in candidate_sims for idx in annotation_entry_texts
                    )
                    if missing_idx:
                        return False, candidate_signature

            if (
                minutes_signature_source == "payload"
                and minutes_payload_signature
                and candidate_entries is None
            ):
                expected_len = minutes_payload_signature[0]
                candidate_len = len(candidate_sims) if candidate_sims else None
                if candidate_len is not None and candidate_len != expected_len:
                    return False, candidate_signature

            return True, candidate_signature

        entry_sims: Dict[int, Dict[str, Any]] = {}
        selected_candidate: Optional[str] = None
        for candidate in candidates:
            candidate_sims = per_transcript.get(candidate, {})
            if not candidate_sims:
                continue

            is_valid, _ = _validate_minutes_candidate(candidate, candidate_sims)
            if not is_valid:
                continue

            entry_sims = candidate_sims
            selected_candidate = candidate
            break

        alias_embedding_used = bool(
            use_minutes and selected_candidate and selected_candidate != name
        )

        base_indices_sorted = sorted(entry_sims)
        base_context_available = training and bool(base_indices_sorted)

        cumulative_sentences_map: Dict[int, int] = {}
        clusters_before_map: Dict[int, Set[int]] = {}
        embeddings_before_map: Dict[int, List[np.ndarray]] = {}
        all_seen_clusters: Set[int] = set()
        all_prev_embeddings: List[np.ndarray] = []

        if base_context_available:
            cumulative = 0
            seen_clusters: Set[int] = set()
            prev_embeddings: List[np.ndarray] = []

            for idx in base_indices_sorted:
                info = entry_sims[idx]

                clusters_before_map[idx] = set(seen_clusters)
                embeddings_before_map[idx] = list(prev_embeddings)

                sent_count = int(info.get("sent_count", 0) or 0)
                cumulative += sent_count
                cumulative_sentences_map[idx] = cumulative

                sentence_embeddings = info.get("sentence_embeddings")
                if isinstance(sentence_embeddings, np.ndarray) and sentence_embeddings.size:
                    prev_embeddings.append(sentence_embeddings)

                seen_clusters.update(info.get("clusters_present", []) or [])

            all_seen_clusters = set(seen_clusters)
            all_prev_embeddings = list(prev_embeddings)

        def _base_cum_sentences(idx: int, sent_count: int) -> int:
            if not base_context_available:
                return sent_count

            if idx in cumulative_sentences_map:
                return cumulative_sentences_map[idx]

            pos = bisect_right(base_indices_sorted, idx) - 1
            previous_cum = cumulative_sentences_map.get(base_indices_sorted[pos], 0) if pos >= 0 else 0
            return previous_cum + sent_count

        def _clusters_before(idx: int) -> Set[int]:
            if not base_context_available:
                return set()

            pos = bisect_right(base_indices_sorted, idx) - 1
            if pos < 0:
                return set()
            if idx > base_indices_sorted[-1]:
                return set(all_seen_clusters)
            ref_idx = base_indices_sorted[pos]
            return set(clusters_before_map.get(ref_idx, set()))

        def _embeddings_before(idx: int) -> List[np.ndarray]:
            if not base_context_available:
                return []

            pos = bisect_right(base_indices_sorted, idx) - 1
            if pos < 0:
                return []
            if idx > base_indices_sorted[-1]:
                return list(all_prev_embeddings)
            ref_idx = base_indices_sorted[pos]
            return list(embeddings_before_map.get(ref_idx, []))

        transcript_entries: Optional[List[Dict[str, Any]]] = None
        transcript_speaker_word_shares: Dict[int, Optional[float]] = {}
        annotated_entries_by_idx: Dict[int, Dict[str, Any]] = {}
        aggregated_entries: List[Dict[str, Any]] = []
        expertise_tokens: List[Set[str]] = []
        expertise_predicted_labels: Dict[int, int] = {}
        expertise_dbpedia_coverages: List[float] = []
        expertise_dbpedia_strict_coverages: List[float] = []

        transcript_candidates = candidates
        if selected_candidate:
            transcript_candidates = [
                selected_candidate,
                *[c for c in candidates if c != selected_candidate],
            ]
        transcript_entries = _load_transcript_entries(
            transcript_candidates, use_minutes=use_minutes
        )

        if alias_embedding_used:
            debug_block = data.setdefault("_embed_debug", {})
            debug_block["alias_transcript"] = selected_candidate
            if minutes_signature_source:
                debug_block["alias_signature_source"] = minutes_signature_source
        if transcript_entries is None:
            for entry_idx, block, _ in resolved_annotations:
                entry = _annotation_entry(block)
                if entry is not None:
                    annotated_entries_by_idx[entry_idx] = entry
            if annotated_entries_by_idx:
                max_idx = max(annotated_entries_by_idx)
                aggregated_entries = [
                    annotated_entries_by_idx.get(i, {}) for i in range(max_idx + 1)
                ]

        expertise_entries = transcript_entries or aggregated_entries
        if expertise_entries:
            (
                expertise_tokens,
                expertise_predicted_labels,
                expertise_dbpedia_coverages,
                expertise_dbpedia_strict_coverages,
            ) = compute_expertise_tokens(expertise_entries, text_field)
            transcript_speaker_word_shares = compute_speaker_word_shares(
                expertise_entries, text_field
            )

        cum_sentences = 0
        previous_sentence_embeddings: List[np.ndarray] = []
        mean_embeddings_map: Dict[int, Optional[np.ndarray]] = {
            idx: info.get("mean_embedding") for idx, info in entry_sims.items()
        }
        entry_source_map: Dict[int, Optional[str]] = {}
        for idx, info in entry_sims.items():
            source: Optional[str] = None
            if isinstance(info, dict):
                source = info.get("source_file") or info.get("base_file")
            entry_source_map[idx] = source or name

        ordered_embeddings: List[Optional[np.ndarray]] = []
        ordered_entries: List[Dict[str, Any]] = []
        ordered_entries_by_idx: Dict[int, Dict[str, Any]] = {}
        first_pos_by_group: Dict[int, int] = {}
        sentiment_skip_reasons: List[str] = []
        for seq_pos, (entry_idx, block, group_id) in enumerate(resolved_annotations):
            block_entry = _annotation_entry(block)
            emb: Optional[np.ndarray] = None

            if use_minutes and run_sentiment:
                if block_entry is not None:
                    pos = entry_positions.get(id(block_entry))
                    if pos is not None:
                        emb = passage_embeddings.get(pos)

            if emb is None:
                emb = mean_embeddings_map.get(entry_idx)

            ordered_embeddings.append(emb)
            ordered_entries.append(block_entry or {})
            if block_entry is not None and entry_idx not in ordered_entries_by_idx:
                ordered_entries_by_idx[entry_idx] = block_entry
            if group_id not in first_pos_by_group:
                first_pos_by_group[group_id] = seq_pos
        for seq_pos, (entry_idx, block, group_id) in enumerate(resolved_annotations):
            info = entry_sims.get(entry_idx)
            entry = _annotation_entry(block) or {}

            suppress_sentiment_extras = False
            if training and use_minutes and run_sentiment:
                pos = entry_positions.get(id(entry))
                suppress_sentiment_extras = pos is not None and pos % FUTURE_SENTIMENT_WINDOW != 0
                if suppress_sentiment_extras:
                    sentiment_skip_reasons.append(
                        (
                            f"Entry {entry_idx} (window position {pos}) skipped influence/"
                            "weighted_future_sentiment: not first entry in the "
                            f"{FUTURE_SENTIMENT_WINDOW}-entry window during minutes training."
                        )
                    )

            if run_sentiment:
                if use_minutes or training:
                    influence_value = compute_influence_for_entry(
                        entry_idx, mean_embeddings_map, entry_source_map
                    )
                else:
                    influence_value = compute_influence_for_sequence(seq_pos, ordered_embeddings)
            else:
                influence_value = compute_influence_for_sequence(seq_pos, ordered_embeddings)
            rehash_value = compute_rehash_for_entry(entry_idx, mean_embeddings_map)

            capture_importance_debug = (
                wfs_debug
                and use_minutes
                and run_sentiment
                and first_pos_by_group.get(group_id) == seq_pos
            )

            expertise_value = entry.get("expertise")
            if not expertise_value:
                expertise_value = entry.get("requested_expertise")
            if not expertise_value:
                expertise_value = block_requested_expertise.get(id(entry))
            if not expertise_value and isinstance(block, dict):
                expertise_value = block.get("requested_expertise")
            if not expertise_value:
                expertise_value = block_requested_expertise.get(id(block))
            if not expertise_value:
                expertise_value = root_requested_expertise
            expertise_gt = normalize_expertise_label(expertise_value)
            expertise_pred_model = expertise_predicted_labels.get(entry_idx)
            speaker_word_share = transcript_speaker_word_shares.get(entry_idx)

            dbpedia_coverage = (
                expertise_dbpedia_coverages[entry_idx]
                if entry_idx < len(expertise_dbpedia_coverages)
                else 0.0
            )
            dbpedia_coverage_strict = (
                expertise_dbpedia_strict_coverages[entry_idx]
                if entry_idx < len(expertise_dbpedia_strict_coverages)
                else 0.0
            )

            entry["dict_expertise"] = {
                "expertise_gt": expertise_gt,
                "expertise_pred_model": expertise_pred_model,
                "dbpedia_coverage": dbpedia_coverage,
                "dbpedia_coverage_strict": dbpedia_coverage_strict,
                "speaker_words": speaker_word_share,
            }

            if info is not None:
                raw = info["embed_sim_raw"]
                sent_count = info["sent_count"]
                sentence_clusters = info["clusters_present"]
                sentence_embeddings = info.get("sentence_embeddings")

                if base_context_available:
                    cum_sentences = _base_cum_sentences(entry_idx, sent_count)
                    prior_clusters = _clusters_before(entry_idx)
                    new_clusters = [c for c in sentence_clusters if c not in prior_clusters]
                else:
                    cum_sentences += sent_count
                    prior_clusters = set()
                    new_clusters = info["new_clusters"]

                k = max(1, cum_sentences - 1)
                denom = 1.0 - predicted_one_minus_sim(k)
                scaled = raw if denom <= 0.0 or not math.isfinite(denom) else raw / (denom * 1.4)
                if scaled > 1.0:
                    scaled = 1.0
                elif scaled < -1.0:
                    scaled = -1.0

                entry["embed_sim_raw"] = raw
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
                if isinstance(sentence_embeddings, np.ndarray) and sentence_embeddings.size:
                    if base_context_available:
                        prev_embeddings = _embeddings_before(entry_idx)
                    else:
                        prev_embeddings = previous_sentence_embeddings
                    focus_score = compute_focus_score_for_entry(
                        sentence_embeddings,
                        prev_embeddings,
                    )
                    if not base_context_available:
                        previous_sentence_embeddings.append(sentence_embeddings)
                entry["focus_score"] = None if focus_score is None else float(focus_score)
            else:
                entry["embed_sim_raw"] = None
                entry["embed_sim"] = None
                entry["sentence_clusters"] = []
                entry["new_sentence_clusters"] = []
                if base_context_available:
                    cum_sentences = _base_cum_sentences(entry_idx, 0) - 1
                else:
                    cum_sentences = cum_sentences - 1
                entry["cum_sentences"] = cum_sentences
                entry["topic_novelty"] = 0.0
                entry["variety"] = 0
                entry["uniqueness"] = None
                entry["focus_score"] = None
                entry["rehash"] = None

            if capture_importance_debug:
                if use_minutes:
                    influence_components = compute_influence_components_by_index(
                        entry_idx, mean_embeddings_map, entry_source_map
                    )
                else:
                    influence_components = compute_influence_components(
                        seq_pos, ordered_embeddings
                    )

                if influence_components is not None:
                    use_base_for_debug = (
                        importance_debug_use_base_transcript and transcript_entries
                    )

                    def _minutes_debug_entry(idx: Optional[int]) -> Optional[Dict[str, Any]]:
                        if not isinstance(idx, int):
                            return None
                        if not use_base_for_debug and idx in ordered_entries_by_idx:
                            return ordered_entries_by_idx.get(idx)
                        if transcript_entries and 0 <= idx < len(transcript_entries):
                            return transcript_entries[idx]
                        return ordered_entries_by_idx.get(idx)

                    if use_minutes:
                        prior_idx = influence_components.get("prior_index")
                        prior_entry = _minutes_debug_entry(prior_idx)
                    else:
                        prior_idx = influence_components.get("prior_pos")
                        prior_entry = (
                            ordered_entries[prior_idx]
                            if isinstance(prior_idx, int)
                            and 0 <= prior_idx < len(ordered_entries)
                            else None
                        )

                    prior_text = _get_entry_text(prior_entry or {}, text_field)

                    followups: List[Dict[str, Any]] = []
                    future_indices = influence_components.get("future_indices", [])
                    current_sims = influence_components.get("current_sims", [])
                    prior_sims = influence_components.get("prior_sims", [])

                    for pos_idx, future_target in enumerate(future_indices):
                        follow_entry: Dict[str, Any]
                        if use_minutes and transcript_entries:
                            follow_entry = _minutes_debug_entry(future_target) or {}
                        else:
                            follow_entry = (
                                ordered_entries[future_target]
                                if 0 <= future_target < len(ordered_entries)
                                else {}
                            )

                        followups.append(
                            {
                                "index": future_target,
                                text_field: _get_entry_text(follow_entry, text_field),
                                "similarity_to_current": current_sims[pos_idx]
                                if pos_idx < len(current_sims)
                                else None,
                                "similarity_to_prior": prior_sims[pos_idx]
                                if pos_idx < len(prior_sims)
                                else None,
                            }
                        )

                    importance_debug_rows.append(
                        {
                            "index": seq_pos,
                            "entry_index": entry_idx,
                            text_field: _get_entry_text(entry, text_field),
                            "influence": influence_components.get("influence"),
                            "prior_index": influence_components.get(
                                "prior_index", influence_components.get("prior_pos")
                            ),
                            "prior_text": prior_text,
                            "followups": followups,
                        }
                    )

            if suppress_sentiment_extras:
                entry["weighted_future_sentiment"] = None
                entry["influence"] = None
            else:
                entry["influence"] = None if influence_value is None else float(influence_value)

        out_path = OUTPUT_DIR / (path.stem + ".with_sims.json")
        out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"✅ {name} → {out_path.name}")

        if wfs_debug and wfs_debug_rows:
            debug_out = OUTPUT_DIR / (path.stem + ".wfsdebug.json")
            debug_payload = {
                "source_file": name,
                "text_field": text_field,
                "entries": wfs_debug_rows,
            }
            if alias_embedding_used:
                debug_payload["alias_warning"] = True
                debug_payload["alias_transcript"] = selected_candidate
            debug_out.write_text(
                json.dumps(debug_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"📝 {name} → {debug_out.name}")
            for reason in sentiment_skip_reasons:
                print(f"ℹ️ {name}: {reason}")

        if wfs_debug and importance_debug_rows:
            importance_out = OUTPUT_DIR / (path.stem + ".importance_debug.json")
            importance_payload = {
                "source_file": name,
                "text_field": text_field,
                "text_selection": (
                    "base_transcript_entries"
                    if importance_debug_use_base_transcript and transcript_entries
                    else "annotation_blocks"
                ),
                "text_selection_note": (
                    "Annotation blocks are preferred for prior/followup text; "
                    "set --importance-debug-base-transcript to force base transcript "
                    "sentences or allow fallback only when annotation blocks are missing."
                ),
                "entries": importance_debug_rows,
            }
            if alias_embedding_used:
                importance_payload["alias_warning"] = True
                importance_payload["alias_transcript"] = selected_candidate
            importance_out.write_text(
                json.dumps(importance_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"📝 {name} → {importance_out.name}")

# -------- Main --------
def main(argv: Optional[List[str]] = None):
    global DEBUG_MODE
    global SENTIMENT_MODEL_PATH, SENTIMENT_ENCODER_PATH

    parser = argparse.ArgumentParser(description="Compute redundancy-style sims")
    parser.add_argument("--debug", action="store_true", help="Enable verbose logging")
    parser.add_argument(
        "--training",
        action="store_true",
        help="Annotate segmented training transcripts across training directories.",
    )
    parser.add_argument(
        "--minutes",
        action="store_true",
        help="Use minutes JSON files (minute text) instead of raw transcript content.",
    )
    parser.add_argument(
        "--wfsdebug",
        action="store_true",
        help="Write weighted future sentiment debug payloads to sidecar JSON files.",
    )
    parser.add_argument(
        "--importance-debug-base-transcript",
        action="store_true",
        help=(
            "When emitting minutes importance debug payloads, pull prior/follow-up text "
            "from the base transcript instead of the annotation blocks."
        ),
    )
    args = parser.parse_args(argv)

    DEBUG_MODE = args.debug

    if args.minutes:
        SENTIMENT_MODEL_PATH = MINUTES_SENTIMENT_MODEL_PATH
        SENTIMENT_ENCODER_PATH = MINUTES_SENTIMENT_ENCODER_PATH

    if DEBUG_MODE:
        debug_print("Debug logging enabled.")
        debug_print(f"Input directory: {INPUT_DIR}")
        debug_print(f"Parquet path: {PARQUET_PATH}")

    if not PARQUET_PATH.is_file():
        raise FileNotFoundError(f"Parquet file not found: {PARQUET_PATH}")
    print(f"Loading sentence embeddings from {PARQUET_PATH} ...")
    per_transcript = compute_entry_sims_from_parquet(PARQUET_PATH)
    print(f"Computed per-entry sims for {len(per_transcript)} transcripts.")
    cluster_freq_map = load_cluster_frequency_map(CLUSTER_FREQ_PATH)

    if args.training:
        files: List[Path] = []
        if args.minutes:
            files.extend(list_candidate_jsons(SEGMENTED_MINUTES_DIR))
        else:
            for directory in TRAINING_DIRS:
                files.extend(list_candidate_jsons(directory))
        if not files:
            print("No JSON files found in training directories")
            return
        attach_sims_to_annotations(
            per_transcript,
            cluster_freq_map,
            files,
            use_minutes=args.minutes,
            training=True,
            wfs_debug=args.wfsdebug,
            importance_debug_use_base_transcript=args.importance_debug_base_transcript,
        )
    else:
        input_files = list_candidate_jsons(MINUTES_INPUT_DIR if args.minutes else INPUT_DIR)
        attach_sims_to_transcripts(
            per_transcript,
            cluster_freq_map,
            use_minutes=args.minutes,
            input_files=input_files,
            wfs_debug=args.wfsdebug,
            importance_debug_use_base_transcript=args.importance_debug_base_transcript,
        )

if __name__ == "__main__":
    main()
