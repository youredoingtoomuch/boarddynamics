#!/usr/bin/env python3
"""
Compute sentence-weighted Weighted Future Sentiment (WFS) for raw transcripts.

Revisions in this version:
- Name matching now allows PARTIAL matches:
  * A sentence "has the target speaker's name" if it contains ANY token from the
    speaker name whose length > 3 (e.g., "Victor" matches "Victor Ong"; "Ong" does not).
  * We also allow substring matches between eligible name tokens and sentence tokens,
    as long as the compared tokens are >3 characters.
- Adds histogram output for WFS grouped by response_valence_triggered:
  * unpopular, neutral, mixed_response, popular

Core WFS logic (sentence-level):
- Unit is sentences, embedded/scored individually.
- Candidate future passages: walk forward until same speaker reappears or block changes,
  within FUTURE_WINDOW entries.
- Each sentence gets:
  * sentiment score: P(pos) - P(neg) via logit_sentence_sentiment_multiclass
  * negation prob:   P(True) via logit_sentence_negation
  * subject probs:   P(second_person_individual), P(second_person_group),
                     P(third_person_individual), P(third_person_collective),
                     P(other) via logit_sentence_subject_multiclass
                     combined into subject_prob_score =
                     p_2nd_ind + p_3rd_ind + 0.5 * (p_2nd_grp + p_3rd_coll)
  * addressed prob:  P(True) via logit_sentence_addressed_previous on features:
        [emb_sentence] + [emb_sentence * emb_target]  (elementwise product)

Sentence weighting rules per future passage:
A) If ANY sentence in a passage matches target speaker name (partial match rule):
   - Retain ONLY name-matching sentences
   - PLUS retain adjacent sentence(s) if negation predicted True for the adjacent sentence
   - Multiply weights for all retained by 1.5 * m/n (m total sentences, n retained)

B) If NO target name matches in the passage:
   - Weight each sentence by addressed_prob * subject_prob_score

C) For any sentence with negation predicted True:
   - If its subject_prob_score < adjacent sentence subject_prob_score, replace with the higher adjacent value

D) If another board member's name appears in the sentence (partial match rule):
   - Multiply that sentence weight by 0.5

E) Distance decay:
   - Multiply all sentence weights in passage j by 1/offset, where offset = j - i

Finally:
- Normalize sentence weights across all retained sentences for the target entry (sum to 1)
- WFS = weighted average of sentence sentiment scores

Outputs:
- JSONL: per target entry: wfs + per-sentence details
- PNG histogram: WFS distribution by response_valence_triggered (unpopular/neutral/mixed_response/popular)
"""

from __future__ import annotations

import argparse
import json
import hashlib
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import joblib
import numpy as np
import matplotlib.pyplot as plt
import pacmap
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer

# ----------------------------
# Paths / constants
# ----------------------------

RAW_TRANSCRIPTS_DIR = Path("generated_transcripts") / "raw_transcripts"
DEFAULT_OUT_JSONL = Path("wfs_sentence_weighted.jsonl")
DEFAULT_HIST_PNG = Path("wfs_sentence_weighted_hist.png")

EMBED_MODEL_NAME = "Alibaba-NLP/gte-multilingual-base"

# Sentence-model artifacts (from your revised training script)
SENTIMENT_MODEL_PATH = Path("logit_sentence_sentiment_multiclass.joblib")
SENTIMENT_ENCODER_PATH = Path("logit_sentence_sentiment_multiclass_label_encoder.joblib")
NEGATION_MODEL_PATH = Path("logit_sentence_negation.joblib")
SUBJECT_MODEL_PATH = Path("logit_sentence_subject_multiclass.joblib")
SUBJECT_ENCODER_PATH = Path("logit_sentence_subject_multiclass_label_encoder.joblib")
ADDRESSED_MODEL_PATH = Path("logit_sentence_addressed_previous.joblib")
CONSTRUCTIVENESS_MODEL_PATH = Path("logit_sentence_constructiveness.joblib")
CONSTRUCTIVENESS_ENCODER_PATH = Path("logit_sentence_constructiveness_label_encoder.joblib")

SUBJECT_LABELS = [
    "second_person_individual",
    "second_person_group",
    "third_person_individual",
    "third_person_collective",
    "other",
]

CONSTRUCTIVE_LABEL = "constructive_neutral"
NON_CONSTRUCTIVE_LABELS = [
    "vague_filler",
    "empty_doubt",
    "topic_shift",
    "info_only",
    "deflection_hedge",
]

FUTURE_WINDOW = 5

NEGATION_TRUE_THRESHOLD = 0.62
NAME_PASSAGE_RETENTION_MULT = 2
OTHER_MEMBER_PENALTY = 0.5

# Tokenization: alphabetic tokens
WORD_RE = re.compile(r"[A-Za-z]{2,}")

# Histogram grouping labels
VALENCE_BINS = ["unpopular", "neutral", "mixed_response", "popular"]


@dataclass
class WFSConfig:
    decay_p: float = 1.0
    name_retain_k: int = 0
    name_passage_retention_mult: float = float(NAME_PASSAGE_RETENTION_MULT)
    group_coeff: float = 0.5
    addr_gamma: float = 1.0
    neg_thresh: float = float(NEGATION_TRUE_THRESHOLD)
    other_member_penalty: float = float(OTHER_MEMBER_PENALTY)
    neutral_sentiment_value: float = 0.0
    cons_scale: float = 2.0
    cons_shift: float = -0.4
    cons_beta: float = 0.5
    cons_vague_filler_weight: float = 0.0
    cons_empty_doubt_weight: float = 0.0
    cons_topic_shift_weight: float = 0.0
    cons_info_only_weight: float = 0.0
    cons_deflection_hedge_weight: float = 0.0
    min_sent_len: int = 10


# ----------------------------
# Helpers: JSON
# ----------------------------

def _json_safe(x: Any) -> Any:
    if x is None:
        return None
    if isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return str(x)


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(_json_safe(r), ensure_ascii=False) + "\n")


# ----------------------------
# Helpers: text + names
# ----------------------------

def _tokenize_words(text: str) -> Set[str]:
    return set(w.lower() for w in WORD_RE.findall(text or ""))


def _cluster_list(value: Any) -> List[int]:
    clusters: List[int] = []
    if isinstance(value, (list, tuple)):
        for item in value:
            try:
                clusters.append(int(item))
            except (TypeError, ValueError):
                continue
    return clusters


def _speaker_name_parts(speaker: Any) -> Set[str]:
    """
    Eligible name tokens for partial matching: tokens with length > 3.
    Example: "Victor Ong" -> {"victor"} ("ong" excluded because len=3)
    """
    toks = _tokenize_words(str(speaker or ""))
    return {t for t in toks if len(t) > 3}


def _sentence_has_partial_name(name_parts: Set[str], sent_tokens: Set[str]) -> bool:
    """
    True if any eligible name token (>3 chars) matches sentence tokens, with:
    - exact token match OR
    - substring match (name in token OR token in name), with sentence token length > 3
    """
    if not name_parts or not sent_tokens:
        return False

    # Exact token match
    if name_parts.intersection(sent_tokens):
        return True

    sent_long = [t for t in sent_tokens if len(t) > 3]
    if not sent_long:
        return False

    for name_tok in name_parts:
        for st in sent_long:
            if name_tok in st or st in name_tok:
                return True
    return False


def _split_into_sentences(text: str, min_len: int = 10) -> List[str]:
    """
    Lightweight splitter: split on .?!; while keeping decent-length candidates.
    Keeps remainder as a sentence if non-empty.
    """
    if not text or not text.strip():
        return []

    sents: List[str] = []
    start = 0
    for i, ch in enumerate(text):
        if ch not in ".?!;":
            continue
        cand = text[start : i + 1].strip()
        if len(cand) >= min_len:
            sents.append(cand)
            start = i + 1

    rem = text[start:].strip()
    if rem:
        sents.append(rem)
    return sents


def _normalize_speaker_name(value: Any) -> Optional[str]:
    if isinstance(value, str):
        s = value.strip()
        if s:
            return s.lower()
    return None


# ----------------------------
# Load raw transcripts
# ----------------------------

def list_json_files(paths: Sequence[str], fallback_dir: Path) -> List[Path]:
    if paths:
        return [Path(p) for p in paths]
    if not fallback_dir.exists():
        return []
    return sorted(p for p in fallback_dir.glob("*.json") if p.is_file())


def _set_entry_index_fields(entry: Dict[str, Any], idx_value: Any) -> None:
    try:
        idx_int = int(idx_value)
    except (TypeError, ValueError):
        return

    entry.setdefault("index", idx_int)
    entry.setdefault("entry_idx", idx_int)


def _load_annotation_payloads(
    payload: Dict[str, Any], path: Path
) -> Optional[List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]]:
    annotations = payload.get("annotations")
    if not isinstance(annotations, list):
        return None

    created_at = payload.get("created_at")
    source_file = payload.get("source_file") or path.name
    expanded: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []

    for ann_idx, ann in enumerate(annotations):
        if not isinstance(ann, dict):
            continue

        base_file = ann.get("base_file")
        base_name = Path(str(base_file)).name if base_file else None

        entries: List[Dict[str, Any]] = []
        for local_idx, item in enumerate(ann.get("entries") or []):
            if not isinstance(item, dict):
                continue

            entry_block = item.get("entry", item)
            if not isinstance(entry_block, dict):
                continue

            entry = dict(entry_block)
            _set_entry_index_fields(entry, item.get("insert_index"))
            entry.setdefault("base_file", base_name or base_file)
            entry.setdefault("source_file", source_file)
            entry.setdefault("annotation_index", ann_idx)
            if "is_annotated" in item:
                entry.setdefault("is_annotated", item.get("is_annotated"))

            entries.append(entry)

        ann_payload = {
            "source_file": source_file,
            "base_file": base_file,
            "annotation_index": ann_idx,
            "generated_at": created_at,
            "window_start": ann.get("window_start"),
            "window_end": ann.get("window_end"),
            "requested_importance": ann.get("requested_importance"),
            "requested_response_valence": ann.get("requested_response_valence"),
            "requested_first_passage_valence": ann.get("requested_first_passage_valence"),
        }

        expanded.append((ann_payload, entries))

    return expanded


def load_raw_transcript(path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    ann_payloads = _load_annotation_payloads(payload, path)
    if ann_payloads:
        if len(ann_payloads) > 1:
            raise ValueError(
                f"Multiple annotation windows present in {path}; use load_payloads_for_path instead."
            )
        return ann_payloads[0]

    entries = payload.get("transcript", [])
    if not isinstance(entries, list):
        raise ValueError(f"Expected 'transcript' list in {path}")
    return payload, entries


def load_payloads_for_path(
    path: Path,
) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    ann_payloads = _load_annotation_payloads(payload, path)
    if ann_payloads is not None:
        return ann_payloads

    entries = payload.get("transcript", [])
    if not isinstance(entries, list):
        raise ValueError(f"Expected 'transcript' list in {path}")
    return [(payload, entries)]


def _extract_block_ids(entries: Sequence[Dict[str, Any]]) -> Optional[List[Any]]:
    block_ids: List[Any] = []
    for e in entries:
        block_ids.append(
            e.get("block_id")
            or e.get("block")
            or e.get("context_block")
            or e.get("minute_block")
        )
    return block_ids if any(b is not None for b in block_ids) else None


def _collect_member_token_sets(entries: Sequence[Dict[str, Any]]) -> List[Set[str]]:
    """
    Unique eligible name token sets (len>3) for board member names from 'speaker' fields.
    """
    members: List[Set[str]] = []
    seen: Set[frozenset] = set()
    for e in entries:
        toks = _speaker_name_parts(e.get("speaker"))
        if not toks:
            continue
        ft = frozenset(toks)
        if ft in seen:
            continue
        seen.add(ft)
        members.append(toks)
    return members


# ----------------------------
# Models: load + predict
# ----------------------------

def _load_or_die(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    return joblib.load(path)


def _prob_true_binary_logit(clf: Any, X: np.ndarray) -> float:
    """
    Return P(True) from a binary sklearn classifier.
    """
    probs = clf.predict_proba(X)[0]
    classes = getattr(clf, "classes_", None)
    if classes is None:
        return float(probs[-1])
    for i, c in enumerate(classes):
        if isinstance(c, (bool, np.bool_)) and bool(c):
            return float(probs[i])
        if isinstance(c, (int, np.integer)) and int(c) == 1:
            return float(probs[i])
        if str(c).strip().lower() in {"true", "1", "yes"}:
            return float(probs[i])
    return float(probs[-1])


def _predict_label_probabilities(clf: Any, le: Any, X: np.ndarray) -> Dict[str, float]:
    """
    Return a mapping of class label -> probability using provided label encoder when available.
    """
    probs = clf.predict_proba(X)[0]
    if le is not None and hasattr(le, "classes_"):
        classes = [str(c) for c in le.classes_]
    else:
        classes = [str(c) for c in getattr(clf, "classes_", [])]

    return {classes[i]: float(probs[i]) for i in range(min(len(classes), len(probs)))}


def _sentiment_score_signed(
    clf: Any, le: Any, X: np.ndarray, neutral_value: float = 0.0
) -> Tuple[float, Dict[str, float]]:
    """
    Score = P(positive) - P(negative) from a multiclass sentiment logit that also
    includes neutral. Returns the probability mapping as well.
    """
    probs = clf.predict_proba(X)[0]
    if le is not None and hasattr(le, "classes_"):
        classes = [str(c).strip().lower() for c in le.classes_]
    else:
        classes = [str(c).strip().lower() for c in getattr(clf, "classes_", [])]

    cls_to_i = {c: i for i, c in enumerate(classes)}
    pos_i = cls_to_i.get("positive")
    neg_i = cls_to_i.get("negative")
    neu_i = cls_to_i.get("neutral")

    pos = float(probs[pos_i]) if pos_i is not None else 0.0
    neg = float(probs[neg_i]) if neg_i is not None else 0.0
    neu = float(probs[neu_i]) if neu_i is not None else 0.0
    out_probs = {classes[i]: float(probs[i]) for i in range(min(len(classes), len(probs)))}
    return (pos - neg + float(neutral_value) * neu), out_probs


def _predict_subject_probabilities(
    clf: Any, le: Any, X: np.ndarray, labels: Sequence[str]
) -> Dict[str, float]:
    probs = clf.predict_proba(X)[0]
    classes = []
    if le is not None and hasattr(le, "classes_"):
        classes = [str(c) for c in le.classes_]
    elif hasattr(clf, "classes_"):
        classes = [str(c) for c in clf.classes_]

    cls_to_i = {c: i for i, c in enumerate(classes)}
    out: Dict[str, float] = {}
    for label in labels:
        idx = cls_to_i.get(label)
        out[label] = float(probs[idx]) if idx is not None else 0.0
    return out


def _normalize_subject_probabilities(prob_map: Dict[str, float]) -> Dict[str, float]:
    """
    Return model probabilities for the known subject labels (including "other") without
    additional rescaling.
    """
    return {lbl: max(0.0, float(prob_map.get(lbl, 0.0))) for lbl in SUBJECT_LABELS}


def _subject_prob_score(norm_probs: Dict[str, float], group_coeff: float = 0.5) -> float:
    return float(
        norm_probs.get("second_person_individual", 0.0)
        + norm_probs.get("third_person_individual", 0.0)
        + group_coeff
        * (
            norm_probs.get("second_person_group", 0.0)
            + norm_probs.get("third_person_collective", 0.0)
        )
    )


# ----------------------------
# Embedding
# ----------------------------

def embed_texts(model: SentenceTransformer, texts: List[str], batch_size: int = 32) -> np.ndarray:
    if not texts:
        return np.zeros((0, model.get_sentence_embedding_dimension()), dtype=np.float32)
    arr = model.encode(texts, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True)
    return np.asarray(arr, dtype=np.float32)


def _generate_sentence_clusters(
    embeddings: np.ndarray, entry_sentences: List[List[str]], flat_map: List[Tuple[int, int]]
) -> List[List[Optional[int]]]:
    """Replicate clustering from genembeds.py for fresh transcripts.

    - PaCMAP to 2 dimensions with n_neighbors=10, random_state=42
    - K-Means with k=50, random_state=42, n_init=10
    """

    if embeddings.size == 0:
        return [[None for _ in sents] for sents in entry_sentences]

    reducer = pacmap.PaCMAP(n_components=2, n_neighbors=10, random_state=42)
    coords = reducer.fit_transform(embeddings)

    clusterer = KMeans(n_clusters=50, random_state=42, n_init=10)
    try:
        labels = clusterer.fit_predict(coords)
    except ValueError as exc:
        flat_sentences: List[str] = [s for sents in entry_sentences for s in sents]
        print("Sentence clustering failed; dumping extracted sentences for debugging:", file=sys.stderr)
        print(f"Error: {exc}", file=sys.stderr)
        for idx, sent in enumerate(flat_sentences):
            print(f"[{idx}] {sent}", file=sys.stderr)
        raise

    entry_clusters: List[List[Optional[int]]] = [
        [None for _ in sents] for sents in entry_sentences
    ]
    for lbl, (ei, si) in zip(labels, flat_map):
        if 0 <= ei < len(entry_clusters) and 0 <= si < len(entry_clusters[ei]):
            entry_clusters[ei][si] = int(lbl)

    return entry_clusters


# ----------------------------
# WFS logic (sentence-weighted)
# ----------------------------

def _contains_other_member(
    member_token_sets: Sequence[Set[str]],
    target_name_tokens: Set[str],
    sent_tokens: Set[str],
) -> bool:
    if not sent_tokens:
        return False
    for toks in member_token_sets:
        if not toks:
            continue
        if toks == target_name_tokens:
            continue
        if _sentence_has_partial_name(toks, sent_tokens):
            return True
    return False


@dataclass
class PreparedFileData:
    block_ids: Optional[List[Any]]
    member_token_sets: List[Set[str]]
    entry_texts: List[str]
    entry_sentences: List[List[str]]
    entry_sentence_tokens: List[List[Set[str]]]
    entry_sentence_clusters: List[List[Optional[int]]]
    entry_cluster_sets: List[Set[int]]
    prev_clusters: List[Set[int]]
    entry_to_flat: List[List[int]]
    emb_entries: np.ndarray
    emb_sents: np.ndarray
    flat_map: List[Tuple[int, int]]
    sent_sentiment_score: np.ndarray
    sent_sentiment_probs: List[Dict[str, float]]
    sent_neg_prob: np.ndarray
    sent_subj_probs: List[Dict[str, float]]
    sentence_word_counts: Counter[str]
    total_sentences: int
    addr_cache: Dict[Tuple[int, int], np.ndarray]
    cons_cache: Dict[Tuple[int, int], Tuple[np.ndarray, List[Dict[str, float]], List[str]]]
    min_sent_len: int


def _prepare_file_data(
    payload: Dict[str, Any],
    entries: List[Dict[str, Any]],
    *,
    embedder: SentenceTransformer,
    sentiment_clf: Any,
    sentiment_le: Any,
    negation_clf: Any,
    subject_clf: Any,
    subject_le: Any,
    min_sent_len: int,
    config: WFSConfig,
) -> PreparedFileData:
    cfg = config
    block_ids = _extract_block_ids(entries)
    member_token_sets = _collect_member_token_sets(entries)

    entry_texts: List[str] = []
    for e in entries:
        t = e.get("content")
        if not isinstance(t, str):
            t = e.get("text") if isinstance(e.get("text"), str) else ""
        entry_texts.append(t)

    emb_entries = embed_texts(embedder, entry_texts, batch_size=32)
    dim = emb_entries.shape[1]

    entry_sentences: List[List[str]] = []
    entry_sentence_tokens: List[List[Set[str]]] = []
    entry_sentence_clusters: List[List[Optional[int]]] = []
    flat_sentences: List[str] = []
    flat_map: List[Tuple[int, int]] = []

    sentence_word_counts: Counter[str] = Counter()
    total_sentences = 0

    for ei, t in enumerate(entry_texts):
        sents = _split_into_sentences(t, min_len=min_sent_len)
        entry_sentences.append(sents)
        toks_list: List[Set[str]] = []
        cluster_list = _cluster_list(
            entries[ei].get("sentence_clusters") or entries[ei].get("clusters_present")
        )
        aligned_clusters: List[Optional[int]] = []
        for si, s in enumerate(sents):
            toks = _tokenize_words(s)
            toks_list.append(toks)
            if si < len(cluster_list):
                aligned_clusters.append(cluster_list[si])
            elif cluster_list:
                aligned_clusters.append(cluster_list[-1])
            else:
                aligned_clusters.append(None)
            flat_sentences.append(s)
            flat_map.append((ei, si))
            if toks:
                sentence_word_counts.update(toks)
            total_sentences += 1
        entry_sentence_tokens.append(toks_list)
        entry_sentence_clusters.append(aligned_clusters[: len(sents)])

    emb_sents = (
        embed_texts(embedder, flat_sentences, batch_size=64)
        if flat_sentences
        else np.zeros((0, dim), dtype=np.float32)
    )

    sent_sentiment_score = np.zeros((len(flat_sentences),), dtype=np.float32)
    sent_sentiment_probs: List[Dict[str, float]] = []
    sent_neg_prob = np.zeros((len(flat_sentences),), dtype=np.float32)
    sent_subj_probs: List[Dict[str, float]] = []

    for k in range(len(flat_sentences)):
        emb = emb_sents[k].reshape(1, -1)
        score, probs = _sentiment_score_signed(
            sentiment_clf,
            sentiment_le,
            emb,
            neutral_value=float(cfg.neutral_sentiment_value),
        )
        sent_sentiment_score[k] = float(score)
        sent_sentiment_probs.append(probs)
        sent_neg_prob[k] = float(_prob_true_binary_logit(negation_clf, emb))
        subj_raw = _predict_subject_probabilities(subject_clf, subject_le, emb, SUBJECT_LABELS)
        subj_norm = _normalize_subject_probabilities(subj_raw)
        sent_subj_probs.append(subj_norm)

    entry_to_flat: List[List[int]] = [[] for _ in range(len(entries))]
    for k, (ei, si) in enumerate(flat_map):
        if 0 <= ei < len(entry_to_flat):
            entry_to_flat[ei].append(k)

    has_entry_clusters = any(
        any(c is not None for c in clusters) for clusters in entry_sentence_clusters
    )

    if not has_entry_clusters and len(flat_sentences) == emb_sents.shape[0]:
        entry_sentence_clusters = _generate_sentence_clusters(
            emb_sents, entry_sentences, flat_map
        )

    entry_cluster_sets: List[Set[int]] = [
        {c for c in clusters if c is not None} for clusters in entry_sentence_clusters
    ]

    prev_clusters: List[Set[int]] = []
    for idx in range(len(entry_cluster_sets)):
        prev: Set[int] = set()
        for back in range(1, 4):
            prev_idx = idx - back
            if prev_idx < 0:
                break
            prev.update(entry_cluster_sets[prev_idx])
        prev_clusters.append(prev)

    return PreparedFileData(
        block_ids=block_ids,
        member_token_sets=member_token_sets,
        entry_texts=entry_texts,
        entry_sentences=entry_sentences,
        entry_sentence_tokens=entry_sentence_tokens,
        entry_sentence_clusters=entry_sentence_clusters,
        entry_cluster_sets=entry_cluster_sets,
        prev_clusters=prev_clusters,
        entry_to_flat=entry_to_flat,
        emb_entries=emb_entries,
        emb_sents=emb_sents,
        flat_map=flat_map,
        sent_sentiment_score=sent_sentiment_score,
        sent_sentiment_probs=sent_sentiment_probs,
        sent_neg_prob=sent_neg_prob,
        sent_subj_probs=sent_subj_probs,
        sentence_word_counts=sentence_word_counts,
        total_sentences=total_sentences,
        addr_cache={},
        cons_cache={},
        min_sent_len=min_sent_len,
    )



def compute_sentence_weighted_wfs_for_file(
    payload: Dict[str, Any],
    entries: List[Dict[str, Any]],
    *,
    embedder: SentenceTransformer,
    sentiment_clf: Any,
    sentiment_le: Any,
    negation_clf: Any,
    subject_clf: Any,
    subject_le: Any,
    addressed_clf: Any,
    constructiveness_clf: Any,
    constructiveness_le: Any,
    window: int,
    config: Optional[WFSConfig] = None,
    inference_cache: Optional[
        Dict[Tuple[str, int, int, str], PreparedFileData]
    ] = None,
    prepared_data: Optional[PreparedFileData] = None,
    entry_indices: Optional[List[int]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Returns JSONL rows, one per target entry with computed WFS and details.

    If ``prepared_data`` and ``entry_indices`` are supplied, reuse precomputed
    embeddings/clusters from a shared PreparedFileData context indexed by
    ``entry_indices`` instead of recomputing them for the provided entries.
    """

    cfg = config or WFSConfig()
    data: Optional[PreparedFileData] = prepared_data
    indices: List[int]

    if data is not None:
        indices = entry_indices or list(range(len(entries)))
        if len(indices) != len(entries):
            raise ValueError(
                "Length of entry_indices must match entries when prepared_data is provided."
            )
    else:
        entries_fingerprint = json.dumps(
            entries, sort_keys=True, ensure_ascii=False, default=str
        )
        entries_hash = hashlib.md5(entries_fingerprint.encode("utf-8")).hexdigest()
        cache_key = (
            str(payload.get("source_file") or ""),
            int(cfg.min_sent_len),
            len(entries),
            entries_hash,
        )
        if inference_cache is not None:
            data = inference_cache.get(cache_key)
            if data is not None and len(data.entry_texts) != len(entries):
                data = None
                inference_cache.pop(cache_key, None)

        if data is None:
            data = _prepare_file_data(
                payload,
                entries,
                embedder=embedder,
                sentiment_clf=sentiment_clf,
                sentiment_le=sentiment_le,
                negation_clf=negation_clf,
                subject_clf=subject_clf,
                subject_le=subject_le,
                min_sent_len=int(cfg.min_sent_len),
                config=cfg,
            )
            if inference_cache is not None:
                inference_cache[cache_key] = data
        indices = list(range(len(entries)))

    results: List[Dict[str, Any]] = []
    stats = {"total_targets": 0, "empty_targets": 0}

    for i, entry in enumerate(entries):
        stats["total_targets"] += 1
        data_idx = indices[i]
        target_emb = data.emb_entries[data_idx]
        if target_emb is None or target_emb.shape[0] != data.emb_sents.shape[1]:
            stats["empty_targets"] += 1
            continue

        speaker = entry.get("speaker")
        speaker_norm = _normalize_speaker_name(speaker)
        target_name_tokens = _speaker_name_parts(speaker)

        target_block = data.block_ids[data_idx] if data.block_ids else None

        target_clusters = (
            data.entry_cluster_sets[data_idx]
            if data_idx < len(data.entry_cluster_sets)
            else set()
        )
        prev_clusters = (
            data.prev_clusters[data_idx]
            if data_idx < len(data.prev_clusters)
            else set()
        )

        max_j = min(len(entries), i + 1 + window)
        future_idxs: List[int] = []
        for j in range(i + 1, max_j):
            data_j = indices[j]
            if data.block_ids and data.block_ids[data_j] != target_block:
                break
            if (
                speaker_norm is not None
                and _normalize_speaker_name(entries[j].get("speaker")) == speaker_norm
            ):
                break
            future_idxs.append(j)

        all_scores: List[float] = []
        all_weights: List[float] = []
        all_details: List[Dict[str, Any]] = []

        for j in future_idxs:
            offset = j - i
            if offset <= 0:
                continue
            dist_w = 1.0 / (float(offset) ** float(cfg.decay_p))

            data_j = indices[j]
            sents = data.entry_sentences[data_j]
            if not sents:
                continue
            m = len(sents)

            flat_idxs = data.entry_to_flat[data_j]
            if not flat_idxs:
                continue
            if len(flat_idxs) != m:
                m = min(m, len(flat_idxs))

            sent_tokens_list = data.entry_sentence_tokens[data_j]
            sent_cluster_list = (
                data.entry_sentence_clusters[data_j]
                if data_j < len(data.entry_sentence_clusters)
                else []
            )

            has_target_name = [False] * m
            has_other_member = [False] * m
            has_target_name_any = False

            for si in range(m):
                toks = sent_tokens_list[si] if si < len(sent_tokens_list) else set()
                name_hit = _sentence_has_partial_name(target_name_tokens, toks)
                has_target_name[si] = name_hit
                has_target_name_any = has_target_name_any or name_hit
                has_other_member[si] = _contains_other_member(
                    data.member_token_sets, target_name_tokens, toks
                )

            subj_probs = np.array(
                [
                    _subject_prob_score(
                        data.sent_subj_probs[flat_idxs[si]], group_coeff=float(cfg.group_coeff)
                    )
                    for si in range(m)
                ],
                dtype=np.float32,
            )
            neg_probs = np.array(
                [data.sent_neg_prob[flat_idxs[si]] for si in range(m)], dtype=np.float32
            )
            scores = np.array(
                [data.sent_sentiment_score[flat_idxs[si]] for si in range(m)],
                dtype=np.float32,
            )

            for si in range(m):
                if float(neg_probs[si]) >= float(cfg.neg_thresh):
                    best_adj = float(subj_probs[si])
                    if si - 1 >= 0:
                        best_adj = max(best_adj, float(subj_probs[si - 1]))
                    if si + 1 < m:
                        best_adj = max(best_adj, float(subj_probs[si + 1]))
                    if best_adj > float(subj_probs[si]):
                        subj_probs[si] = float(best_adj)

            addr_key = (data_idx, data_j)
            if addr_key in data.addr_cache:
                addr_probs = data.addr_cache[addr_key]
            else:
                addr_probs = np.zeros((m,), dtype=np.float32)
                for si in range(m):
                    emb_sent = data.emb_sents[flat_idxs[si]]
                    X_addr = np.concatenate([emb_sent, emb_sent * target_emb], axis=0).reshape(1, -1)
                    addr_probs[si] = float(_prob_true_binary_logit(addressed_clf, X_addr))
                data.addr_cache[addr_key] = addr_probs

            cons_key = (data_idx, data_j)
            if cons_key in data.cons_cache:
                cons_probs, cons_prob_maps, cons_label_preds = data.cons_cache[cons_key]
            else:
                cons_probs = np.zeros((m,), dtype=np.float32)
                cons_prob_maps = []
                cons_label_preds = []
                for si in range(m):
                    emb_sent = data.emb_sents[flat_idxs[si]]
                    cons_prod = emb_sent * target_emb
                    X_cons = np.concatenate([emb_sent, cons_prod], axis=0).reshape(1, -1)
                    cons_prob_map = _predict_label_probabilities(
                        constructiveness_clf, constructiveness_le, X_cons
                    )
                    cons_prob_maps.append(cons_prob_map)
                    cons_prob_true = float(cons_prob_map.get(CONSTRUCTIVE_LABEL, 0.0))
                    non_cons_weighted = 0.0
                    for label in NON_CONSTRUCTIVE_LABELS:
                        weight = float(getattr(cfg, f"cons_{label}_weight", 0.0))
                        prob = float(cons_prob_map.get(label, 0.0))
                        non_cons_weighted += float(weight * prob)
                    weighted_cons = cons_prob_true + non_cons_weighted
                    cons_probs[si] = float(np.clip(weighted_cons, 0.0, 1.0))
                    cons_label_preds.append(
                        max(cons_prob_map.items(), key=lambda kv: kv[1])[0] if cons_prob_map else ""
                    )
                data.cons_cache[cons_key] = (cons_probs, cons_prob_maps, cons_label_preds)

            cons_sentiment_scores = (cons_probs * float(cfg.cons_scale)) + float(cfg.cons_shift)
            final_scores = np.array(scores, dtype=np.float32)
            for si in range(m):
                cons_score = float(cons_sentiment_scores[si])
                final_scores[si] = float(
                    (1.0 - float(cfg.cons_beta)) * float(final_scores[si])
                    + float(cfg.cons_beta) * cons_score
                )

            weights = np.zeros((m,), dtype=np.float32)

            if has_target_name_any:
                retain = np.array(has_target_name, dtype=bool)

                if int(cfg.name_retain_k) > 0:
                    for si in range(m):
                        if not has_target_name[si]:
                            continue
                        start = max(0, si - int(cfg.name_retain_k))
                        end = min(m, si + int(cfg.name_retain_k) + 1)
                        retain[start:end] = True

                for si in range(m):
                    if not has_target_name[si]:
                        continue
                    if si - 1 >= 0 and float(neg_probs[si - 1]) >= float(cfg.neg_thresh):
                        retain[si - 1] = True
                    if si + 1 < m and float(neg_probs[si + 1]) >= float(cfg.neg_thresh):
                        retain[si + 1] = True

                n = retain.sum()
                if n <= 0:
                    continue
                retention_mult = float(cfg.name_passage_retention_mult) * (m / max(1, n))
                for si in range(m):
                    if not retain[si]:
                        continue
                    weights[si] = float(retention_mult * dist_w)
            else:
                for si in range(m):
                    w = (float(addr_probs[si]) ** float(cfg.addr_gamma)) * float(subj_probs[si])
                    if has_other_member[si]:
                        w *= float(cfg.other_member_penalty)
                    weights[si] = float(w * dist_w)

            for si in range(m):
                if float(neg_probs[si]) < float(cfg.neg_thresh):
                    continue
                if si - 1 >= 0:
                    if subj_probs[si] < subj_probs[si - 1]:
                        subj_probs[si] = float(subj_probs[si - 1])
                        weights[si] = float(weights[si] * float(cfg.name_passage_retention_mult))
                if si + 1 < m:
                    if subj_probs[si] < subj_probs[si + 1]:
                        subj_probs[si] = float(subj_probs[si + 1])
                        weights[si] = float(weights[si] * float(cfg.name_passage_retention_mult))

            for si in range(m):
                if has_other_member[si]:
                    weights[si] = float(weights[si] * float(cfg.other_member_penalty))

            rare_threshold = (
                0.05 * float(data.total_sentences) if data.total_sentences else 0.0
            )

            for si in range(m):
                w = float(weights[si])
                if rare_threshold > 0.0:
                    sentence_tokens = (
                        sent_tokens_list[si] if si < len(sent_tokens_list) else set()
                    )
                    rare_word_count = sum(
                        1
                        for tok in sentence_tokens
                        if data.sentence_word_counts.get(tok, 0) < rare_threshold
                    )
                    if rare_word_count > 0:
                        w = float(w * (1.1 ** rare_word_count))

                if target_clusters and data_j < len(data.entry_sentence_clusters):
                    clusters_for_entry = sent_cluster_list
                    if si < len(clusters_for_entry):
                        cluster_label = clusters_for_entry[si]
                        if (
                            cluster_label is not None
                            and cluster_label in target_clusters
                            and cluster_label not in prev_clusters
                        ):
                            w = float(w * 1.5)

                if w <= 0.0:
                    continue

                all_scores.append(float(final_scores[si]))
                all_weights.append(w)

                all_details.append(
                    {
                        "future_entry_index": int(j),
                        "offset": int(offset),
                        "sentence_index": int(si),
                        "sentence": sents[si],
                        "sentence_sentiment_score_raw": float(scores[si]),
                        "constructiveness_sentiment_score": float(cons_sentiment_scores[si]),
                        "sentence_sentiment_score": float(final_scores[si]),
                        "sentence_sentiment_probs": data.sent_sentiment_probs[flat_idxs[si]],
                        "negation_prob_true": float(neg_probs[si]),
                        "subject_prob_score": float(subj_probs[si]),
                        "subject_probs": data.sent_subj_probs[flat_idxs[si]],
                        "addressed_previous_prob_true": float(addr_probs[si]),
                        "constructiveness_prob_true": float(cons_probs[si]),
                        "constructiveness_label_pred": cons_label_preds[si] if cons_label_preds else "",
                        "constructiveness_label_probs": cons_prob_maps[si] if si < len(cons_prob_maps) else {},
                        "has_target_name": bool(has_target_name[si]),
                        "has_other_member_name": bool(has_other_member[si]),
                        "raw_weight": float(w),
                    }
                )

        if not all_weights:
            stats["empty_targets"] += 1
            continue

        w_arr = np.asarray(all_weights, dtype=np.float64)
        s_arr = np.asarray(all_scores, dtype=np.float64)

        w_sum = float(w_arr.sum())
        if w_sum <= 0.0:
            stats["empty_targets"] += 1
            continue

        w_norm = w_arr / w_sum
        wfs = float(np.sum(w_norm * s_arr))

        for d_idx, d in enumerate(all_details):
            d["weight_norm"] = float(w_norm[d_idx])

        results.append(
            {
                "file": str(payload.get("source_file") or payload.get("generated_at") or ""),
                "board": payload.get("board"),
                "agenda_index": payload.get("agenda_index"),
                "entry_index": int(i),
                "speaker": entry.get("speaker"),
                "importance": entry.get("importance"),
                "valence": entry.get("response_valence_triggered"),
                "target_content": data.entry_texts[data_idx],
                "sentence_clusters": data.entry_sentence_clusters[data_idx]
                if data_idx < len(data.entry_sentence_clusters)
                else [],
                "sentence_weighted_wfs": wfs,
                "num_sentences_used": int(len(all_details)),
                "details": all_details,
            }
        )

    return results, stats

# ----------------------------
# Histogram output
# ----------------------------

def save_valence_histogram(rows: List[Dict[str, Any]], out_path: Path) -> None:
    """
    Plot WFS histograms grouped by response_valence_triggered:
    unpopular, neutral, mixed_response, popular
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # collect per-bin values
    for label in VALENCE_BINS:
        vals = [
            float(r["sentence_weighted_wfs"])
            for r in rows
            if r.get("valence") == label and r.get("sentence_weighted_wfs") is not None
        ]
        if vals:
            ax.hist(vals, bins=25, alpha=0.5, label=label)

    ax.set_title("Sentence-weighted WFS by response_valence_triggered")
    ax.set_xlabel("sentence_weighted_wfs")
    ax.set_ylabel("count")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


# ----------------------------
# CLI
# ----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute sentence-weighted WFS for raw transcripts.")
    p.add_argument("files", nargs="*", help="Optional explicit raw transcript JSON paths. Otherwise uses --raw-dir.")
    p.add_argument("--raw-dir", type=Path, default=RAW_TRANSCRIPTS_DIR, help="Directory of raw transcript JSON files.")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_JSONL, help="Output JSONL path.")
    p.add_argument("--hist", type=Path, default=DEFAULT_HIST_PNG, help="Output histogram PNG path.")
    p.add_argument("--window", type=int, default=FUTURE_WINDOW, help="Future window size (entries).")
    p.add_argument("--config", type=Path, help="Optional JSON file with WFSConfig fields.")
    p.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Print flagged entries where valence and sentence_weighted_wfs diverge "
            "(popular<0, neutral<-0.2 or >0.4, unpopular>0)."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    files = list_json_files(args.files, args.raw_dir)
    if not files:
        raise SystemExit("No raw transcript files found.")

    # load embedding + models
    embedder = SentenceTransformer(EMBED_MODEL_NAME, trust_remote_code=True)

    sentiment_clf = _load_or_die(SENTIMENT_MODEL_PATH)
    sentiment_le = _load_or_die(SENTIMENT_ENCODER_PATH)
    negation_clf = _load_or_die(NEGATION_MODEL_PATH)
    subject_clf = _load_or_die(SUBJECT_MODEL_PATH)
    subject_le = _load_or_die(SUBJECT_ENCODER_PATH)
    addressed_clf = _load_or_die(ADDRESSED_MODEL_PATH)
    constructiveness_clf = _load_or_die(CONSTRUCTIVENESS_MODEL_PATH)
    constructiveness_le = _load_or_die(CONSTRUCTIVENESS_ENCODER_PATH)

    cfg = WFSConfig()
    if args.config:
        cfg_data = json.loads(args.config.read_text())
        cfg = WFSConfig(**cfg_data)

    payload_entries: List[Tuple[Path, Dict[str, Any], List[Dict[str, Any]]]] = []
    for path in files:
        for payload, entries in load_payloads_for_path(path):
            payload = dict(payload)
            payload.setdefault("source_file", path.name)
            payload_entries.append((path, payload, entries))

    aggregated_entries: List[Dict[str, Any]] = []
    payload_entry_indices: List[
        Tuple[Path, Dict[str, Any], List[Dict[str, Any]], List[int]]
    ] = []
    for path, payload, entries in payload_entries:
        start = len(aggregated_entries)
        aggregated_entries.extend(entries)
        entry_idxs = list(range(start, start + len(entries)))
        payload_entry_indices.append((path, payload, entries, entry_idxs))

    if not aggregated_entries:
        raise SystemExit("No transcript entries found in provided files.")

    aggregated_data = _prepare_file_data(
        {"source_file": "__all__"},
        aggregated_entries,
        embedder=embedder,
        sentiment_clf=sentiment_clf,
        sentiment_le=sentiment_le,
        negation_clf=negation_clf,
        subject_clf=subject_clf,
        subject_le=subject_le,
        min_sent_len=int(cfg.min_sent_len),
        config=cfg,
    )

    all_rows: List[Dict[str, Any]] = []
    empty_total = 0
    targets_total = 0

    for path, payload, entries, entry_idxs in payload_entry_indices:
        rows, stats = compute_sentence_weighted_wfs_for_file(
            payload,
            entries,
            embedder=embedder,
            sentiment_clf=sentiment_clf,
            sentiment_le=sentiment_le,
            negation_clf=negation_clf,
            subject_clf=subject_clf,
            subject_le=subject_le,
            addressed_clf=addressed_clf,
            constructiveness_clf=constructiveness_clf,
            constructiveness_le=constructiveness_le,
            window=int(args.window),
            config=cfg,
            prepared_data=aggregated_data,
            entry_indices=entry_idxs,
        )
        all_rows.extend(rows)
        empty_total += int(stats.get("empty_targets", 0))
        targets_total += int(stats.get("total_targets", 0))
        print(
            f"{path.name}: computed {len(rows)} target entries (empty: {stats.get('empty_targets', 0)})"
        )

    _write_jsonl(args.out, all_rows)
    print(f"\nWrote {len(all_rows)} rows -> {args.out}")
    if targets_total:
        print(f"Empty rate: {empty_total}/{targets_total} ({empty_total/targets_total:.3f})")

    # histogram by response_valence_triggered
    save_valence_histogram(all_rows, args.hist)
    print(f"Saved histogram -> {args.hist}")

    if args.debug:
        def _flagged(row: Dict[str, Any]) -> str | None:
            wfs = row.get("sentence_weighted_wfs")
            if not isinstance(wfs, (int, float)):
                return None
            valence = row.get("valence")
            if valence == "popular" and wfs < 0:
                return "popular wfs<0"
            if valence == "neutral" and (wfs < -0.2 or wfs > 0.4):
                return "neutral wfs outside [-0.2, 0.4]"
            if valence == "unpopular" and wfs > 0:
                return "unpopular wfs>0"
            return None

        flagged = []
        for row in all_rows:
            tag = _flagged(row)
            if not tag:
                continue
            flagged.append(
                {
                    "reason": tag,
                    "file": row.get("file"),
                    "entry_index": row.get("entry_index"),
                    "speaker": row.get("speaker"),
                    "wfs": row.get("sentence_weighted_wfs"),
                    "content": row.get("target_content", "").strip(),
                }
            )

        if flagged:
            print("\n[debug] Flagged entries (valence vs. WFS):")
            for item in flagged:
                print(
                    f"- {item['reason']}: file={item['file']}, "
                    f"entry={item['entry_index']}, speaker={item['speaker']}, "
                    f"wfs={item['wfs']:.3f}\n  {item['content']}\n"
                )
        else:
            print("\n[debug] No entries met the debug thresholds.")


if __name__ == "__main__":
    main()

