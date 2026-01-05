#!/usr/bin/env python3
"""
Simplified embedding pass for merged transcripts/minutes.

This script focuses solely on computing ``embed_sim_raw``/``embed_sim`` for
``target`` entries. It now relies on the sentence embeddings already attached to
merged transcripts by ``merge_annotations.py`` instead of loading the parquet
output from ``genembeds.py``. Additional annotation fields mirror the richer
``embed_merged.py`` pipeline where possible, including:

- ``cum_sentences``: cumulative sentence count at each target.
- ``sentence_clusters``/``new_sentence_clusters``: cluster coverage provided by
  upstream annotation runs.
- ``topic_novelty``/``variety``/``uniqueness``: novelty metrics derived from
  cluster frequencies.
- ``rehash``: similarity to earlier entries beyond a fixed gap.
"""

import argparse
import json
import math
import os
import pickle
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

DEFAULT_INPUT_DIR = Path("generated_transcripts") / "merged_transcripts"
DEFAULT_MINUTES_INPUT_DIR = Path("generated_transcripts") / "merged_minutes"
DEFAULT_RAW_TRANSCRIPTS_DIR = Path("generated_transcripts") / "raw_transcripts"
DEFAULT_MINUTES_TRANSCRIPTS_DIR = Path("generated_transcripts") / "minutes_transcripts"
DEFAULT_OUTPUT_DIR = Path("generated_transcripts_with_predictions")
DEFAULT_CLUSTER_FREQ = Path("cluster_label_frequencies.json")
DEFAULT_PARQUET = Path("sentence_embeddings_with_clusters.parquet")
DEFAULT_SENTIMENT_MODEL_PATH = Path("logit_sentence_sentiment_multiclass.joblib")
DEFAULT_SENTIMENT_ENCODER_PATH = Path(
    "logit_sentence_sentiment_multiclass_label_encoder.joblib"
)
RAW_SENTIMENT_PRED_PATH = Path("pred_sentence_sentiment_multiclass.jsonl")
MINUTES_SENTIMENT_MODEL_PATH = Path("logit_minute_sentiment_multiclass.joblib")
MINUTES_SENTIMENT_ENCODER_PATH = Path(
    "logit_minute_sentiment_multiclass_label_encoder.joblib"
)

RAW_SENTIMENT_SCORE_MODE = "pos_neg_difference"
MINUTES_SENTIMENT_SCORE_MODE = "prob_weighted_average"
SENTIMENT_SCORE_MODE = RAW_SENTIMENT_SCORE_MODE

NEGATION_MODEL_PATH = Path("logit_sentence_negation.joblib")
NEGATION_THRESHOLD = 0.55
NEGATION_PREV_SENTENCE_PENALTY = 0.75
NEGATION_FOLLOWUP_BOOST = 2.0

DEFAULT_CONSTRUCTIVENESS_MODEL_PATH = Path("logit_sentence_constructiveness.joblib")
DEFAULT_CONSTRUCTIVENESS_ENCODER_PATH = Path(
    "logit_sentence_constructiveness_label_encoder.joblib"
)
CONSTRUCTIVENESS_MODEL_PATH = DEFAULT_CONSTRUCTIVENESS_MODEL_PATH
CONSTRUCTIVENESS_ENCODER_PATH = DEFAULT_CONSTRUCTIVENESS_ENCODER_PATH
MINUTES_CONSTRUCTIVENESS_MODEL_PATH = Path(
    "logit_sentence_constructiveness_minutes_multiclass.joblib"
)
MINUTES_CONSTRUCTIVENESS_ENCODER_PATH = Path(
    "logit_sentence_constructiveness_minutes_multiclass_label_encoder.joblib"
)
CONSTRUCTIVE_LABEL = "constructive_neutral"
# Active target for computing a single constructiveness score. Minutes models
# omit the "constructive_neutral" class, so fall back to None when running in
# minutes mode.
TARGET_CONSTRUCTIVE_LABEL: Optional[str] = CONSTRUCTIVE_LABEL
DEFAULT_VAGUENESS_MODEL_PATH = Path("vagueness_logit.joblib")
DEFAULT_VAGUENESS_META_PATH = Path("vagueness_meta.joblib")
VAGUENESS_MODEL_PATH = DEFAULT_VAGUENESS_MODEL_PATH
VAGUENESS_META_PATH = DEFAULT_VAGUENESS_META_PATH
MINUTES_VAGUENESS_MODEL_PATH = Path("vagueness_logit_minutes.joblib")
MINUTES_VAGUENESS_META_PATH = Path("vagueness_meta_minutes.joblib")
DEFAULT_SUBSTANTIVENESS_MODEL_PATH = Path("substantiveness_logit.joblib")
DEFAULT_SUBSTANTIVENESS_META_PATH = Path("substantiveness_meta.joblib")
SUBSTANTIVENESS_MODEL_PATH = DEFAULT_SUBSTANTIVENESS_MODEL_PATH
SUBSTANTIVENESS_META_PATH = DEFAULT_SUBSTANTIVENESS_META_PATH
MINUTES_SUBSTANTIVENESS_MODEL_PATH = Path("substantiveness_logit_minutes.joblib")
MINUTES_SUBSTANTIVENESS_META_PATH = Path("substantiveness_meta_minutes.joblib")
SUBSTANTIVENESS_THRESHOLD = 0.55

SENTIMENT_MODEL_PATH = DEFAULT_SENTIMENT_MODEL_PATH
SENTIMENT_ENCODER_PATH = DEFAULT_SENTIMENT_ENCODER_PATH
SENTENCE_MODEL_NAME = os.getenv(
    "SENTIMENT_SENTENCE_MODEL", "Alibaba-NLP/gte-multilingual-base"
)
DBPEDIA_INDEX_PATH = Path(os.getenv("DBPEDIA_INDEX_PATH", "dbpedia_terms_index.pkl"))
MERGED_EVAL_RE = re.compile(r"merged_eval(\d+)\.json$")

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

FUTURE_SENTIMENT_WINDOW = 5
NAME_PRESENT_WEIGHT = 1.5
NAME_ABSENT_WEIGHT = 0.5
PREVIOUS_PASSAGES_WINDOW = 8

POSITIVE_RESPONSE_MARKERS = [
    "agree",
    "concur",
    "endorse",
    "support",
    "align",
    "aligned",
    "reinforce",
    "echo",
    "affirm",
    "validate",
    "appreciate",
    "welcome",
    "acknowledge",
    "recognize",
    "build",
    "builds",
    "strengthen",
    "strengthens",
    "advance",
    "advances",
    "helpful",
    "useful",
    "constructive",
    "sound",
    "sensible",
    "reasonable",
    "appropriate",
    "right",
    "correct",
    "fair",
    "compelling",
    "persuasive",
    "important",
    "valuable",
    "clear",
    "clarifying",
]

NEGATIVE_RESPONSE_MARKERS = [
    "however",
    "but",
    "though",
    "although",
    "yet",
    "still",
    "nevertheless",
    "nonetheless",
    "disagree",
    "reject",
    "oppose",
    "challenge",
    "contest",
    "object",
    "pushback",
    "resist",
    "refute",
    "dismiss",
    "doubt",
    "question",
    "skeptical",
    "unconvinced",
    "unclear",
    "problematic",
    "flawed",
    "weak",
    "thin",
    "naive",
    "concern",
    "concerned",
    "risk",
    "risky",
    "exposed",
    "fragile",
    "unsound",
    "unproven",
    "premature",
    "insufficient",
    "inadequate",
    "incomplete",
    "unsupported",
    "untested",
    "overstated",
    "optimistic",
    "aspirational",
    "unrealistic",
    "impractical",
    "infeasible",
    "misaligned",
    "inconsistent",
    "counterproductive",
    "unacceptable",
    "noncompliant",
    "misguided",
    "irresponsible",
    "unsafe",
]

MISTAKE_RESPONSE_MARKERS = [
    "actually",
    "correction",
    "correcting",
    "clarify",
    "clarifying",
    "clarification",
    "amend",
    "amended",
    "revise",
    "revised",
    "rectify",
    "error",
    "mistake",
    "misstated",
    "misstating",
    "misread",
    "misreading",
    "misheard",
    "misunderstood",
    "misunderstand",
    "misremembered",
    "misinterpreted",
    "misinterpretation",
    "inaccurate",
    "incorrect",
    "wrong",

    "recheck",
    "verify",
    "double-check",
    "fact-check",
    "typo",
    "override",

]

VAGUENESS_MARKERS = [
    "maybe",
    "perhaps",
    "possibly",
    "potentially",
    "conceivably",
    "arguably",
    "presumably",
    "apparently",
    "seemingly",
    "likely",
    "probably",
    "roughly",
    "approximately",
    "about",
    "around",
    "somewhat",
    "sorta",
    "kinda",
    "sort",
]

REDUNDANCY_REFERENCE_MARKERS = [
    "earlier",
    "previously",
    "prior",
    "above",
    "already",
    "again",
    "reiterate",
    "reiterating",
    "reiteration",
    "repeat",
    "repeating",
    "restate",
    "restating",
    "echo",
    "echoing",
    "overlap",
    "overlapping",
    "duplicate",
    "duplicative",
    "redundant",
    "redundancy",

    "similar",
    "as noted",
    "as mentioned",
    "as discussed",
    "as stated",
    "as outlined",
    "as noted earlier",
    "following",
    "carry over",
    "continuation",
    "building on",
]

DEBUG_MODE = False
PROCESS_ALL_AS_TARGETS = False

_SENTENCE_MODEL: Optional[Any] = None
_SENTENCE_MODEL_CACHE: Dict[str, Any] = {}
_SENTIMENT_CLASSIFIER = None
_SENTIMENT_ENCODER = None
_CONSTRUCTIVENESS_CLASSIFIER = None
_CONSTRUCTIVENESS_ENCODER = None
_VAGUENESS_CLASSIFIER: Optional[Any] = None
_VAGUENESS_META: Optional[Dict[str, Any]] = None
_SUBSTANTIVENESS_CLASSIFIER: Optional[Any] = None
_SUBSTANTIVENESS_META: Optional[Dict[str, Any]] = None
_FINANCE_AUTOMATON = None
_FINANCE_METADATA: Optional[list] = None
_EXPERTISE_PRED_MAP: Dict[str, int] = {}
_WFSTESTB_RESOURCE_CACHE: Optional[Dict[str, Any]] = None
_WFSTESTB_INFERENCE_CACHE: Dict[Tuple[str, int], Any] = {}
USE_NEGATION = True

WORD_RE = re.compile(r"[A-Za-z0-9]+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute embed_sim metrics for merged transcripts/minutes."
    )
    parser.add_argument("files", nargs="*", help="Optional specific files to process.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing merged transcript JSON files.",
    )
    parser.add_argument(
        "--input-dir-minutes",
        type=Path,
        default=DEFAULT_MINUTES_INPUT_DIR,
        help="Directory containing merged minutes JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Where to write the enriched JSON files.",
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
        help="Process merged_minutes instead of merged_transcripts.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help=(
            "Process both merged transcripts and minutes in one run using the"
            " default (non-minutes) models."
        ),
    )
    parser.add_argument(
        "--minutes-use-default-models",
        action="store_true",
        help=(
            "When processing minutes, reuse the transcript sentiment/constructiveness/"
            "vagueness/substantiveness models instead of the minutes-specific artifacts."
        ),
    )
    parser.add_argument(
        "--minutes-use-substantiveness",
        action="store_true",
        help="Enable substantiveness-based weighting when processing minutes.",
    )
    parser.add_argument(
        "--training",
        action="store_true",
        help="Use merged minutes/transcripts that already contain embeddings.",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help=(
            "Fully standardize length_score, speaker_words, key_words, "
            "dbpedia_coverage_strict, weighted_future_sentiment, and influence "
            "(x-mean/std)."
        ),
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=DEFAULT_PARQUET,
        help="Parquet file containing sentence embeddings for raw transcripts.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Write weighted future sentiment and influence sidecars.",
    )
    parser.add_argument(
        "--wfs",
        action="store_true",
        help=(
            "Print weighted future sentiment scores and the calculation components "
            "(similarity cubes, sentence scores, negation probabilities, etc.)."
        ),
    )
    parser.add_argument(
        "--use-wfstestb",
        action="store_true",
        help=(
            "Enable sentence-weighted WFS via wfstestb resources instead of the "
            "lighter logistic regression path that uses pregenerated embeddings."
        ),
    )
    return parser.parse_args()


def _get_entry_text(entry: Dict[str, Any], text_field: str) -> Optional[str]:
    value = entry.get(text_field)
    return value if isinstance(value, str) else None


def _resolve_entry_text(entry: Dict[str, Any], text_field: str) -> Optional[str]:
    primary_text = _get_entry_text(entry, text_field)
    if primary_text is not None:
        return primary_text

    if text_field != "content":
        fallback_text = _get_entry_text(entry, "content")
        if fallback_text is not None:
            return fallback_text

    if text_field != "minute":
        fallback_text = _get_entry_text(entry, "minute")
        if fallback_text is not None:
            return fallback_text

    return None


def _get_entry_idx_value(entry: Dict[str, Any], fallback: int) -> Any:
    value = entry.get("index", entry.get("entry_idx", fallback))
    try:
        return int(value)
    except (TypeError, ValueError):
        return value if value is not None else fallback


def _resolve_and_set_entry_index(
    entry: Dict[str, Any], fallback: int
) -> Tuple[Any, Optional[int]]:
    entry_idx_value = _get_entry_idx_value(entry, fallback)
    if entry.get("index") is None and entry.get("entry_idx") is None:
        entry["index"] = entry_idx_value

    entry_idx_int: Optional[int]
    if isinstance(entry_idx_value, (int, float)) and not isinstance(entry_idx_value, bool):
        entry_idx_int = int(entry_idx_value)
    else:
        entry_idx_int = None

    return entry_idx_value, entry_idx_int


def _get_entry_speaker(entry: Dict[str, Any]) -> Optional[str]:
    for key in ("speaker", "speaker_name"):
        value = entry.get(key)
        if isinstance(value, str):
            stripped = value.strip()
            if stripped:
                return stripped

    return _normalize_speaker_name(entry.get("speaker"))


def _extract_neighbor_passages(
    entries: Sequence[Dict[str, Any]], pos: int, text_field: str, window: int = 4
) -> Dict[str, List[Dict[str, Any]]]:
    def _neighbor_text(entry: Dict[str, Any]) -> Optional[str]:
        return _resolve_entry_text(entry, text_field)

    before: List[Dict[str, Any]] = []
    after: List[Dict[str, Any]] = []

    for offset in range(1, window + 1):
        before_idx = pos - offset
        if before_idx >= 0:
            neighbor = entries[before_idx]
            before.append(
                {
                    "entry_idx": _get_entry_idx_value(neighbor, before_idx),
                    "speaker": _get_entry_speaker(neighbor),
                    "text": _neighbor_text(neighbor),
                }
            )

        after_idx = pos + offset
        if after_idx < len(entries):
            neighbor = entries[after_idx]
            after.append(
                {
                    "entry_idx": _get_entry_idx_value(neighbor, after_idx),
                    "speaker": _get_entry_speaker(neighbor),
                    "text": _neighbor_text(neighbor),
                }
            )

    return {"before": before, "after": after}


def _neighbor_gap_explanation(
    idx: int, total: int, passages: Dict[str, List[Dict[str, Any]]]
) -> Optional[str]:
    missing_before = not any(p.get("text") for p in passages.get("before", []))
    missing_after = not any(p.get("text") for p in passages.get("after", []))

    if not (missing_before or missing_after):
        return None

    reasons: List[str] = []
    if missing_before:
        if idx == 0:
            reasons.append("No prior entries available before the first item in the transcript.")
        elif not passages.get("before"):
            reasons.append("Window contained no prior entries.")
        else:
            reasons.append("Windowed prior entries lacked usable text fields.")

    if missing_after:
        if idx >= total - 1:
            reasons.append("No subsequent entries available after the last item in the transcript.")
        elif not passages.get("after"):
            reasons.append("Window contained no subsequent entries.")
        else:
            reasons.append("Windowed subsequent entries lacked usable text fields.")

    return " ".join(reasons)


def debug_print(message: str) -> None:
    if DEBUG_MODE:
        print(f"[debug] {message}")


def _tokenize_words(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    return [match.group(0).lower() for match in WORD_RE.finditer(text)]


def _normalize_marker_set(markers: Sequence[str]) -> Set[str]:
    normalized: Set[str] = set()
    for marker in markers:
        normalized.update(_tokenize_words(marker))
    return normalized


POSITIVE_RESPONSE_MARKER_SET = _normalize_marker_set(POSITIVE_RESPONSE_MARKERS)
NEGATIVE_RESPONSE_MARKER_SET = _normalize_marker_set(NEGATIVE_RESPONSE_MARKERS)
MISTAKE_RESPONSE_MARKER_SET = _normalize_marker_set(MISTAKE_RESPONSE_MARKERS)
VAGUENESS_MARKER_SET = _normalize_marker_set(VAGUENESS_MARKERS)
REDUNDANCY_REFERENCE_MARKER_SET = _normalize_marker_set(
    REDUNDANCY_REFERENCE_MARKERS
)


def compute_document_word_frequencies(
    entries: Sequence[Dict[str, Any]], text_field: str = "content"
) -> Counter:
    freqs: Counter = Counter()
    for entry in entries:
        content = _resolve_entry_text(entry, text_field)
        if not isinstance(content, str):
            continue

        freqs.update(_tokenize_words(content))

    return freqs


def _normalize_speaker_name(value: Any) -> Optional[str]:
    tokens = _tokenize_words(value) if isinstance(value, str) else []
    if not tokens:
        return None
    return " ".join(tokens)


def _normalize_speaker_value(value: Any) -> Optional[str]:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped.lower() if stripped else None
    return None


def _compute_member_token_sets(entries: Sequence[Dict[str, Any]]) -> List[Set[str]]:
    member_token_sets: List[Set[str]] = []
    seen_members: Set[frozenset] = set()

    for entry in entries:
        speaker_tokens = set(_tokenize_words(entry.get("speaker", "")))
        if not speaker_tokens:
            continue

        frozen = frozenset(speaker_tokens)
        if frozen in seen_members:
            continue
        seen_members.add(frozen)
        member_token_sets.append(speaker_tokens)

    return member_token_sets


def _extract_block_ids_safe(entries: Sequence[Dict[str, Any]]) -> Optional[List[Any]]:
    try:
        import wfstestb as wfs_mod  # type: ignore
    except Exception:
        try:
            import wfstest as wfs_mod  # type: ignore
        except Exception:
            return None

    try:
        block_ids = wfs_mod._extract_block_ids(entries)
    except Exception:
        return None

    if not isinstance(block_ids, list) or len(block_ids) != len(entries):
        return None
    return block_ids


def _name_weight(
    token_set: Set[str],
    speaker_tokens: Set[str],
    member_token_sets: Sequence[Set[str]],
) -> float:
    weight = 1.0
    if speaker_tokens and speaker_tokens.issubset(token_set):
        weight *= 3.0
    for member_tokens in member_token_sets:
        if not member_tokens or member_tokens == speaker_tokens:
            continue
        if member_tokens.issubset(token_set):
            weight *= 0.5
            break
    return weight


def _compute_future_marker_ratio(
    entries: Sequence[Dict[str, Any]],
    idx: int,
    text_field: str,
    *,
    positive_markers: Set[str],
    negative_markers: Optional[Set[str]] = None,
    window: int = 5,
    member_token_sets: Optional[List[Set[str]]] = None,
    block_ids: Optional[List[Any]] = None,
    normalized_speakers: Optional[List[Optional[str]]] = None,
) -> Optional[float]:
    current_speaker_norm = None
    if normalized_speakers and idx < len(normalized_speakers):
        current_speaker_norm = normalized_speakers[idx]
    else:
        current_speaker_norm = _normalize_speaker_value(entries[idx].get("speaker"))

    speaker_tokens = set(_tokenize_words(entries[idx].get("speaker", "")))
    member_tokens = member_token_sets or []
    working_block_ids = block_ids if block_ids and len(block_ids) == len(entries) else None

    total_words = 0
    score = 0.0
    max_idx = min(len(entries), idx + window + 1)

    for future_idx in range(idx + 1, max_idx):
        if working_block_ids and working_block_ids[future_idx] != working_block_ids[idx]:
            break

        future_speaker_norm = None
        if normalized_speakers and future_idx < len(normalized_speakers):
            future_speaker_norm = normalized_speakers[future_idx]
        else:
            future_speaker_norm = _normalize_speaker_value(entries[future_idx].get("speaker"))

        if future_speaker_norm == current_speaker_norm:
            break

        future_content = _resolve_entry_text(entries[future_idx], text_field)
        if not isinstance(future_content, str):
            continue

        token_set = set(_tokenize_words(future_content))
        passage_weight = _name_weight(token_set, speaker_tokens, member_tokens)

        substantiveness_scores = _parse_substantiveness_scores(entries[future_idx])
        sentences = _split_into_sentences(future_content)

        if not sentences:
            continue

        for sent_idx, sentence in enumerate(sentences):
            tokens = _tokenize_words(sentence)
            if not tokens:
                continue

            subst_weight = 1.0
            if substantiveness_scores and sent_idx < len(substantiveness_scores):
                subst_score = substantiveness_scores[sent_idx]
                if isinstance(subst_score, (int, float)) and not isinstance(
                    subst_score, bool
                ):
                    subst_weight = max(0.0, 1.0 - float(subst_score))

            token_weight = passage_weight * subst_weight
            pos_hits = sum(1 for tok in tokens if tok in positive_markers)
            neg_hits = (
                sum(1 for tok in tokens if tok in negative_markers)
                if negative_markers
                else 0
            )

            score += (pos_hits - neg_hits) * token_weight
            total_words += len(tokens) * token_weight

    if total_words <= 0:
        return None
    return float(score / float(total_words))


def _compute_passage_marker_ratio(text: str, markers: Set[str]) -> Optional[float]:
    tokens = _tokenize_words(text)
    if not tokens:
        return None

    matches = sum(1 for tok in tokens if tok in markers)
    return float(matches / float(len(tokens)))


def _compute_weighted_sentence_marker_ratio(
    entry: Dict[str, Any],
    text_field: str,
    markers: Set[str],
    weight_fn: Callable[[Dict[str, Any], int], Optional[float]],
) -> Optional[float]:
    content = _get_entry_text(entry, text_field)
    if not isinstance(content, str):
        return None

    sentences = _split_into_sentences(content)
    if not sentences:
        return None

    weighted_sum = 0.0
    total_weight = 0.0
    for sent_idx, sentence in enumerate(sentences):
        ratio = _compute_passage_marker_ratio(sentence, markers)
        if ratio is None:
            continue

        weight = _resolve_weight(weight_fn(entry, sent_idx))
        weighted_sum += ratio * weight
        total_weight += weight

    if total_weight <= 0.0:
        return None

    return float(weighted_sum / total_weight)


def _coerce_float(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if math.isfinite(numeric):
            return numeric
    return None


def _mean_score(values: Sequence[Any]) -> Optional[float]:
    numeric_values = [
        float(val)
        for val in values
        if isinstance(val, (int, float)) and not isinstance(val, bool)
        and math.isfinite(float(val))
    ]
    if not numeric_values:
        return None
    return float(np.mean(numeric_values))


def _apply_entry_weight(value: float, weight: Optional[float]) -> float:
    if weight is None:
        return value
    clamped_weight = max(0.0, float(weight))
    return float(value * clamped_weight)


def _parse_vagueness_scores(entry: Dict[str, Any]) -> Optional[List[Optional[float]]]:
    values = entry.get("sentence_vagueness")
    if not isinstance(values, list):
        return None

    parsed: List[Optional[float]] = []
    for value in values:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            parsed.append(float(value))
        else:
            parsed.append(None)
    return parsed


def _normalize_weight(weight: Optional[float]) -> Optional[float]:
    numeric = _coerce_float(weight)
    if numeric is None:
        return None

    clamped = max(0.0, min(1.0, float(numeric)))
    return clamped if math.isfinite(clamped) else None


def _combine_substantiveness_and_vagueness(
    substantiveness_score: Any, vagueness_score: Any
) -> Optional[float]:
    substantive = _coerce_float(substantiveness_score)
    vague = _coerce_float(vagueness_score)
    if substantive is None and vague is None:
        return None

    if vague is None:
        weight = substantive
    elif substantive is None:
        weight = 1.0 - vague
    else:
        weight = substantive * (1.0 - vague)

    return _normalize_weight(weight)


def _substantiveness_weight(
    entry: Dict[str, Any], sentence_idx: Optional[int] = None
) -> Optional[float]:
    if sentence_idx is not None:
        subst_scores = _parse_substantiveness_scores(entry) or []
        vag_scores = _parse_vagueness_scores(entry) or []
        if sentence_idx < max(len(subst_scores), len(vag_scores)):
            subst_value = subst_scores[sentence_idx] if sentence_idx < len(subst_scores) else None
            vag_value = vag_scores[sentence_idx] if sentence_idx < len(vag_scores) else None
            weight = _combine_substantiveness_and_vagueness(subst_value, vag_value)
            if weight is not None:
                return weight

    return _combine_substantiveness_and_vagueness(
        entry.get("substantiveness_score"), entry.get("vagueness_score")
    )


def _vagueness_weight(entry: Dict[str, Any], sentence_idx: Optional[int] = None) -> Optional[float]:
    if sentence_idx is not None:
        scores = _parse_vagueness_scores(entry) or []
        if sentence_idx < len(scores):
            weight = _normalize_weight(scores[sentence_idx])
            if weight is not None:
                return weight

    return _normalize_weight(entry.get("vagueness_score"))


def _redundancy_weight(entry: Dict[str, Any], sentence_idx: Optional[int] = None) -> Optional[float]:
    substantiveness_score = None
    if sentence_idx is not None:
        substantiveness_scores = _parse_substantiveness_scores(entry) or []
        if sentence_idx < len(substantiveness_scores):
            substantiveness_score = substantiveness_scores[sentence_idx]

    if substantiveness_score is None:
        substantiveness_score = entry.get("substantiveness_score")

    substantiveness_numeric = _coerce_float(substantiveness_score)
    if substantiveness_numeric is None:
        return None

    weight = 1.0 - substantiveness_numeric
    if not math.isfinite(weight):
        return None
    return max(0.0, min(1.0, float(weight)))


def _resolve_weight(weight: Optional[float]) -> float:
    normalized = _normalize_weight(weight)
    return 1.0 if normalized is None else normalized


def encode_expertise_str(label: Any) -> Optional[int]:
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
    return encode_expertise_str(label)


def _try_load_dbpedia_finance_index(path: Path) -> Tuple[Optional[Any], Optional[list]]:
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


def _dbpedia_word_proportion_for_text(text: str) -> float:
    total_tokens, matches = _dbpedia_match_token_counts(text)
    if total_tokens <= 0:
        return 0.0

    covered_tokens = min(sum(count for _, count in matches), total_tokens)
    return float(covered_tokens)


def dbpedia_word_proportion(
    text: str, weight: Optional[Sequence[Optional[float]]] = None
) -> float:
    if isinstance(weight, Sequence) and not isinstance(weight, (str, bytes)):
        sentences = _split_into_sentences(text)
        if not sentences:
            return 0.0

        weighted_sum = 0.0
        for idx, sentence in enumerate(sentences):
            proportion = _dbpedia_word_proportion_for_text(sentence)
            sent_weight = _resolve_weight(weight[idx] if idx < len(weight) else None)
            weighted_sum += proportion * sent_weight
        return float(weighted_sum)

    proportion = _dbpedia_word_proportion_for_text(text)
    scalar_weight = None
    if isinstance(weight, (int, float)) and not isinstance(weight, bool):
        scalar_weight = float(weight)
    return _apply_entry_weight(proportion, scalar_weight)


def _dbpedia_strict_word_proportion_for_text(
    text: str,
    label_first_speaker: Dict[str, Optional[str]],
    speaker_first_labels: Dict[str, Set[str]],
    current_speaker: Optional[str],
) -> Tuple[float, Set[str]]:
    total_tokens, matches = _dbpedia_match_token_counts(text)
    if total_tokens <= 0:
        return 0.0, set()

    labels_in_text = {label for label, _ in matches}
    new_token_total = 0
    speaker_key = current_speaker or "_UNKNOWN_"
    used_labels = speaker_first_labels.setdefault(speaker_key, set())
    for label, count in matches:
        first_speaker = label_first_speaker.setdefault(label, current_speaker)
        if first_speaker != current_speaker or label in used_labels:
            continue

        new_token_total += count
        used_labels.add(label)

    covered_tokens = min(new_token_total, total_tokens)
    return float(covered_tokens), labels_in_text


def dbpedia_strict_word_proportion(
    text: str,
    label_first_speaker: Dict[str, Optional[str]],
    speaker_first_labels: Dict[str, Set[str]],
    current_speaker: Optional[str],
    weight: Optional[Sequence[Optional[float]]] = None,
) -> Tuple[float, Set[str]]:
    if isinstance(weight, Sequence) and not isinstance(weight, (str, bytes)):
        sentences = _split_into_sentences(text)
        if not sentences:
            return 0.0, set()

        weighted_sum = 0.0
        labels_in_text: Set[str] = set()
        for idx, sentence in enumerate(sentences):
            proportion, sentence_labels = _dbpedia_strict_word_proportion_for_text(
                sentence, label_first_speaker, speaker_first_labels, current_speaker
            )
            labels_in_text.update(sentence_labels)
            sent_weight = _resolve_weight(weight[idx] if idx < len(weight) else None)
            weighted_sum += proportion * sent_weight
        return float(weighted_sum), labels_in_text

    proportion, labels_in_text = _dbpedia_strict_word_proportion_for_text(
        text, label_first_speaker, speaker_first_labels, current_speaker
    )
    scalar_weight = None
    if isinstance(weight, (int, float)) and not isinstance(weight, bool):
        scalar_weight = float(weight)
    return _apply_entry_weight(proportion, scalar_weight), labels_in_text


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


_FINANCE_AUTOMATON, _FINANCE_METADATA = _try_load_dbpedia_finance_index(DBPEDIA_INDEX_PATH)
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

    avail_sorted = sorted(avail, key=lambda x: x[2], reverse=True)
    lab1, val1, prob1 = avail_sorted[0]

    if SENTIMENT_SCORE_MODE == "pos_neg_difference":
        pos_prob = label_probs.get("positive", 0.0)
        neg_prob = label_probs.get("negative", 0.0)
        score = max(-1.0, min(1.0, pos_prob - neg_prob))
        return lab1, int(val1), score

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
    global SENTIMENT_SCORE_MODE

    SENTIMENT_MODEL_PATH = (
        MINUTES_SENTIMENT_MODEL_PATH if use_minutes else DEFAULT_SENTIMENT_MODEL_PATH
    )
    SENTIMENT_ENCODER_PATH = (
        MINUTES_SENTIMENT_ENCODER_PATH
        if use_minutes
        else DEFAULT_SENTIMENT_ENCODER_PATH
    )
    SENTIMENT_SCORE_MODE = (
        MINUTES_SENTIMENT_SCORE_MODE if use_minutes else RAW_SENTIMENT_SCORE_MODE
    )

    _SENTENCE_MODEL = None
    _SENTIMENT_CLASSIFIER = None
    _SENTIMENT_ENCODER = None


def select_minutes_artifacts(use_minutes: bool) -> None:
    """Switch auxiliary model artifacts for minutes vs. transcripts."""

    global CONSTRUCTIVENESS_MODEL_PATH, CONSTRUCTIVENESS_ENCODER_PATH
    global TARGET_CONSTRUCTIVE_LABEL
    global VAGUENESS_MODEL_PATH, VAGUENESS_META_PATH
    global SUBSTANTIVENESS_MODEL_PATH, SUBSTANTIVENESS_META_PATH
    global USE_NEGATION
    global _CONSTRUCTIVENESS_CLASSIFIER, _CONSTRUCTIVENESS_ENCODER
    global _VAGUENESS_CLASSIFIER, _VAGUENESS_META
    global _SUBSTANTIVENESS_CLASSIFIER, _SUBSTANTIVENESS_META

    if use_minutes:
        CONSTRUCTIVENESS_MODEL_PATH = MINUTES_CONSTRUCTIVENESS_MODEL_PATH
        CONSTRUCTIVENESS_ENCODER_PATH = MINUTES_CONSTRUCTIVENESS_ENCODER_PATH
        TARGET_CONSTRUCTIVE_LABEL = None
        VAGUENESS_MODEL_PATH = MINUTES_VAGUENESS_MODEL_PATH
        VAGUENESS_META_PATH = MINUTES_VAGUENESS_META_PATH
        SUBSTANTIVENESS_MODEL_PATH = MINUTES_SUBSTANTIVENESS_MODEL_PATH
        SUBSTANTIVENESS_META_PATH = MINUTES_SUBSTANTIVENESS_META_PATH
        USE_NEGATION = False
    else:
        CONSTRUCTIVENESS_MODEL_PATH = DEFAULT_CONSTRUCTIVENESS_MODEL_PATH
        CONSTRUCTIVENESS_ENCODER_PATH = DEFAULT_CONSTRUCTIVENESS_ENCODER_PATH
        TARGET_CONSTRUCTIVE_LABEL = CONSTRUCTIVE_LABEL
        VAGUENESS_MODEL_PATH = DEFAULT_VAGUENESS_MODEL_PATH
        VAGUENESS_META_PATH = DEFAULT_VAGUENESS_META_PATH
        SUBSTANTIVENESS_MODEL_PATH = DEFAULT_SUBSTANTIVENESS_MODEL_PATH
        SUBSTANTIVENESS_META_PATH = DEFAULT_SUBSTANTIVENESS_META_PATH
        USE_NEGATION = True

    _CONSTRUCTIVENESS_CLASSIFIER = None
    _CONSTRUCTIVENESS_ENCODER = None
    _VAGUENESS_CLASSIFIER = None
    _VAGUENESS_META = None
    _SUBSTANTIVENESS_CLASSIFIER = None
    _SUBSTANTIVENESS_META = None


ABBREVIATION_ENDINGS = {"dr.", "mr.", "ms.", "mrs.", "prof.", "ts."}


def _is_abbreviation(segment: str) -> bool:
    trimmed = segment.rstrip('"\'”’)]}').rstrip()
    if not trimmed:
        return False
    last_token = trimmed.split()[-1]
    return last_token.lower() in ABBREVIATION_ENDINGS


def _split_into_sentences(text: str) -> List[str]:
    if not isinstance(text, str):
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


def load_sentiment_resources() -> Tuple[Any, Any, Any]:
    global _SENTENCE_MODEL, _SENTIMENT_CLASSIFIER, _SENTIMENT_ENCODER

    from sentence_transformers import SentenceTransformer
    import joblib

    if _SENTENCE_MODEL is None:
        debug_print(f"Loading sentence transformer model: {SENTENCE_MODEL_NAME}")
        _SENTENCE_MODEL = SentenceTransformer(
            SENTENCE_MODEL_NAME, trust_remote_code=True
        )
    if _SENTIMENT_CLASSIFIER is None:
        debug_print(f"Loading sentiment classifier: {SENTIMENT_MODEL_PATH}")
        _SENTIMENT_CLASSIFIER = joblib.load(SENTIMENT_MODEL_PATH)
    if _SENTIMENT_ENCODER is None:
        debug_print(f"Loading sentiment encoder: {SENTIMENT_ENCODER_PATH}")
        _SENTIMENT_ENCODER = joblib.load(SENTIMENT_ENCODER_PATH)
    return _SENTENCE_MODEL, _SENTIMENT_CLASSIFIER, _SENTIMENT_ENCODER


def load_constructiveness_resources() -> Tuple[Any, Any, Any]:
    global _SENTENCE_MODEL, _CONSTRUCTIVENESS_CLASSIFIER, _CONSTRUCTIVENESS_ENCODER

    from sentence_transformers import SentenceTransformer
    import joblib

    if _SENTENCE_MODEL is None:
        debug_print(f"Loading sentence transformer model: {SENTENCE_MODEL_NAME}")
        _SENTENCE_MODEL = SentenceTransformer(
            SENTENCE_MODEL_NAME, trust_remote_code=True
        )
    if _CONSTRUCTIVENESS_CLASSIFIER is None:
        debug_print(
            f"Loading constructiveness classifier: {CONSTRUCTIVENESS_MODEL_PATH}"
        )
        _CONSTRUCTIVENESS_CLASSIFIER = joblib.load(CONSTRUCTIVENESS_MODEL_PATH)
    if _CONSTRUCTIVENESS_ENCODER is None:
        debug_print(
            f"Loading constructiveness encoder: {CONSTRUCTIVENESS_ENCODER_PATH}"
        )
        _CONSTRUCTIVENESS_ENCODER = joblib.load(CONSTRUCTIVENESS_ENCODER_PATH)
    return _SENTENCE_MODEL, _CONSTRUCTIVENESS_CLASSIFIER, _CONSTRUCTIVENESS_ENCODER


def _load_sentence_model_cached(model_name: str) -> Any:
    model = _SENTENCE_MODEL_CACHE.get(model_name)
    if model is not None:
        return model

    from sentence_transformers import SentenceTransformer

    debug_print(f"Loading sentence transformer model: {model_name}")
    model = SentenceTransformer(model_name, trust_remote_code=True)
    _SENTENCE_MODEL_CACHE[model_name] = model
    return model


def _load_vagueness_resources() -> Tuple[Any, Dict[str, Any]]:
    global _VAGUENESS_CLASSIFIER, _VAGUENESS_META

    import joblib

    if _VAGUENESS_CLASSIFIER is None and VAGUENESS_MODEL_PATH.is_file():
        debug_print(f"Loading vagueness classifier: {VAGUENESS_MODEL_PATH}")
        _VAGUENESS_CLASSIFIER = joblib.load(VAGUENESS_MODEL_PATH)
    if _VAGUENESS_META is None:
        if VAGUENESS_META_PATH.is_file():
            _VAGUENESS_META = joblib.load(VAGUENESS_META_PATH)
        else:
            _VAGUENESS_META = {}

    return _VAGUENESS_CLASSIFIER, (_VAGUENESS_META or {})


def _load_substantiveness_resources() -> Tuple[Any, Dict[str, Any]]:
    global _SUBSTANTIVENESS_CLASSIFIER, _SUBSTANTIVENESS_META

    import joblib

    if _SUBSTANTIVENESS_CLASSIFIER is None and SUBSTANTIVENESS_MODEL_PATH.is_file():
        debug_print(
            f"Loading substantiveness classifier: {SUBSTANTIVENESS_MODEL_PATH}"
        )
        _SUBSTANTIVENESS_CLASSIFIER = joblib.load(SUBSTANTIVENESS_MODEL_PATH)
    if _SUBSTANTIVENESS_META is None:
        if SUBSTANTIVENESS_META_PATH.is_file():
            _SUBSTANTIVENESS_META = joblib.load(SUBSTANTIVENESS_META_PATH)
        else:
            _SUBSTANTIVENESS_META = {}

    return _SUBSTANTIVENESS_CLASSIFIER, (_SUBSTANTIVENESS_META or {})


def _resolve_embed_model_name(meta: Dict[str, Any]) -> str:
    name = meta.get("embed_model_name") or meta.get("embed_model")
    if name:
        return str(name)
    return "Alibaba-NLP/gte-multilingual-base"


def predict_vagueness_and_substantiveness(
    entries: List[Dict[str, Any]], *, text_field: str = "content"
) -> None:
    sentence_texts: List[str] = []
    entry_indices: List[int] = []

    for idx, entry in enumerate(entries):
        entry["sentence_vagueness"] = []
        entry["sentence_substantiveness"] = []

        content = _get_entry_text(entry, text_field)
        if not isinstance(content, str) or not content.strip():
            continue

        for sent in _split_into_sentences(content):
            sentence_texts.append(sent)
            entry_indices.append(idx)

    if not sentence_texts:
        return

    embeddings_cache: Dict[str, np.ndarray] = {}

    def _get_embeddings(model_name: str) -> Optional[np.ndarray]:
        if model_name in embeddings_cache:
            return embeddings_cache[model_name]

        try:
            model = _load_sentence_model_cached(model_name)
            embeddings = model.encode(
                sentence_texts,
                batch_size=32,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:  # pragma: no cover - defensive
            debug_print(f"Sentence encoding failed for {model_name}: {exc}")
            return None

        embeddings_cache[model_name] = embeddings
        return embeddings

    vagueness_scores_by_entry: Dict[int, List[float]] = {}
    vagueness_classifier, vagueness_meta = _load_vagueness_resources()
    if vagueness_classifier is not None:
        vag_model_name = _resolve_embed_model_name(vagueness_meta)
        vag_embeddings = _get_embeddings(vag_model_name)
        if vag_embeddings is not None:
            try:
                probas = vagueness_classifier.predict_proba(vag_embeddings)
                if probas.ndim == 2 and probas.shape[1] > 1:
                    vag_scores = probas[:, 1].astype(float)
                    for score, entry_idx in zip(vag_scores, entry_indices):
                        vagueness_scores_by_entry.setdefault(entry_idx, []).append(
                            float(score)
                        )
            except Exception as exc:  # pragma: no cover - defensive
                debug_print(f"Vagueness prediction failed: {exc}")

    substantiveness_scores_by_entry: Dict[int, List[float]] = {}
    substantiveness_classifier, substantiveness_meta = _load_substantiveness_resources()
    if substantiveness_classifier is not None:
        substantive_model_name = _resolve_embed_model_name(substantiveness_meta)
        substantive_embeddings = _get_embeddings(substantive_model_name)
        if substantive_embeddings is not None:
            try:
                probas = substantiveness_classifier.predict_proba(
                    substantive_embeddings
                )
                if probas.ndim == 2 and probas.shape[1] > 1:
                    substantive_scores = probas[:, 1].astype(float)
                    for score, entry_idx in zip(substantive_scores, entry_indices):
                        substantiveness_scores_by_entry.setdefault(entry_idx, []).append(
                            float(score)
                        )
            except Exception as exc:  # pragma: no cover - defensive
                debug_print(f"Substantiveness prediction failed: {exc}")

    for idx, entry in enumerate(entries):
        vagueness_scores = vagueness_scores_by_entry.get(idx, [])
        substantiveness_scores = substantiveness_scores_by_entry.get(idx, [])

        entry["sentence_vagueness"] = vagueness_scores
        entry["vagueness_score"] = _mean_score(vagueness_scores)
        entry["sentence_substantiveness"] = substantiveness_scores
        entry["substantiveness_score"] = _mean_score(substantiveness_scores)

def predict_entry_sentiments(
    entries: List[Dict[str, Any]],
    text_field: str = "content",
    *,
    predicate: Optional[Callable[[Dict[str, Any]], bool]] = None,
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
        entry["predicted_sentiment_label"] = None
        entry["predicted_sentiment_score"] = None
        entry["predicted_sentiment_probs"] = None
        if predicate is not None and not predicate(entry):
            continue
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

        top_label, _, score = _compute_sentiment_score(label_probs)
        entries[entry_idx]["predicted_sentiment_label"] = top_label
        entries[entry_idx]["predicted_sentiment_score"] = score
        entries[entry_idx]["predicted_sentiment_probs"] = label_probs

        passage_embeddings[entry_idx] = embeddings[row_idx]

    if sentence_embeddings.size and sentence_entry_indices:
        for emb, entry_idx, tokens in zip(
            sentence_embeddings, sentence_entry_indices, sentence_tokens
        ):
            entry_sents = sentence_embedding_map.setdefault(entry_idx, [])
            entry_sents.append((emb, tokens))

    return tokens_per_entry, passage_embeddings, sentence_embedding_map


def _constructiveness_artifacts_available() -> bool:
    return CONSTRUCTIVENESS_MODEL_PATH.is_file() and CONSTRUCTIVENESS_ENCODER_PATH.is_file()


def predict_constructiveness_scores(
    entries: List[Dict[str, Any]],
    *,
    text_field: str = "content",
    minutes_constructiveness: bool = False,
) -> None:
    if not _constructiveness_artifacts_available():
        return

    sentences: List[str] = []
    entry_indices: List[int] = []
    prev_indices: List[Optional[int]] = []
    prev_for_entry: Dict[int, Optional[int]] = {}

    for entry_idx, entry in enumerate(entries):
        entry["constructiveness_score"] = None
        entry["constructiveness_scores"] = None
        content = _get_entry_text(entry, text_field)
        if not isinstance(content, str) or not content.strip():
            continue

        sents = _split_into_sentences(content)
        for sent in sents:
            prev_idx = prev_for_entry.get(entry_idx)
            prev_indices.append(prev_idx)
            sentence_position = len(sentences)
            entry_indices.append(entry_idx)
            sentences.append(sent)
            prev_for_entry[entry_idx] = sentence_position

    if not sentences:
        return

    try:
        sentence_model, clf, encoder = load_constructiveness_resources()
        embeddings = sentence_model.encode(
            sentences,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    except Exception as exc:  # pragma: no cover - defensive
        debug_print(f"Constructiveness prediction failed: {exc}")
        return

    zeros = np.zeros((embeddings.shape[1],), dtype=np.float32)
    class_labels = [str(c) for c in encoder.classes_]
    constructive_idx = (
        next(
            (i for i, label in enumerate(class_labels) if label == TARGET_CONSTRUCTIVE_LABEL),
            -1,
        )
        if TARGET_CONSTRUCTIVE_LABEL
        else -1
    )

    sentence_probs: List[np.ndarray] = []
    expected_width = getattr(clf, "n_features_in_", None)
    if expected_width is None and hasattr(clf, "coef_"):
        expected_width = int(clf.coef_.shape[1])

    for idx, emb in enumerate(embeddings):
        prev_idx = prev_indices[idx]
        prev_emb = embeddings[prev_idx] if prev_idx is not None else zeros
        features = (
            np.concatenate([emb, emb * prev_emb], axis=0)
            if not minutes_constructiveness
            else emb
        ).reshape(1, -1)

        if expected_width is not None and features.shape[1] != expected_width:
            raise ValueError(
                "Constructiveness feature width mismatch: runtime features have "
                f"{features.shape[1]} dims but classifier expects {expected_width}. "
                "Retrain minutes constructiveness artifacts with the same feature "
                "template used during inference."
            )
        prob_row = clf.predict_proba(features)[0]
        sentence_probs.append(prob_row.astype(float))

    per_entry_probs: Dict[int, List[np.ndarray]] = {}
    for prob_vec, entry_idx in zip(sentence_probs, entry_indices):
        per_entry_probs.setdefault(entry_idx, []).append(prob_vec)

    for entry_idx, prob_rows in per_entry_probs.items():
        if not prob_rows:
            continue

        stacked = np.vstack(prob_rows)
        mean_probs = stacked.mean(axis=0)

        if not len(mean_probs):
            continue

        scores = {
            label: float(mean_probs[i])
            for i, label in enumerate(class_labels)
            if i < len(mean_probs)
        }
        entries[entry_idx]["constructiveness_scores"] = scores

        if constructive_idx >= 0 and constructive_idx < len(mean_probs):
            entries[entry_idx]["constructiveness_score"] = float(
                mean_probs[constructive_idx]
            )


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


def predicted_one_minus_sim(k: int) -> float:
    """Scaling law used by earlier embed pipeline."""

    if k <= 0:
        return 0.0
    fit_n = 22.529
    fit_a = 4.926e-01
    volume = math.pi ** (fit_n / 2.0) / math.gamma(1.0 + fit_n / 2.0)
    numerator = math.gamma(1.0 + 2.0 / fit_n)
    denominator = (k * volume) ** (2.0 / fit_n)
    return fit_a * (numerator / denominator)


def list_json_files(paths: Sequence[str], fallback: Path) -> List[Path]:
    if paths:
        return [Path(p) for p in paths]
    if not fallback.exists():
        return []
    return sorted(p for p in fallback.glob("*.json") if p.is_file())


def load_simple_parquet_embeddings(parquet_path: Path) -> Dict[str, Dict[int, Dict[str, Any]]]:
    import pandas as pd

    if not parquet_path.is_file():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    required = {"transcript", "entry_idx", "sent_idx", "embedding"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Parquet is missing required columns: {missing}")

    has_cluster = "cluster" in df.columns

    lookup: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for transcript, transcript_df in df.groupby("transcript"):
        transcript_key = Path(str(transcript)).name
        entry_lookup = lookup.setdefault(transcript_key, {})
        for entry_idx, entry_df in transcript_df.groupby("entry_idx"):
            ordered = entry_df.sort_values("sent_idx")
            embeddings: List[List[float]] = []
            clusters: List[int] = []
            for emb_val in ordered["embedding"]:
                arr = np.asarray(emb_val, dtype=float)
                if arr.ndim != 1:
                    arr = arr.reshape(-1)
                embeddings.append(arr.tolist())
            if has_cluster:
                for cluster_val in ordered["cluster"]:
                    if pd.isna(cluster_val):
                        continue
                    try:
                        clusters.append(int(cluster_val))
                    except (TypeError, ValueError):
                        continue

            try:
                idx_int = int(entry_idx)
            except (TypeError, ValueError):
                continue

            entry_lookup[idx_int] = {
                "sentence_embeddings": embeddings,
                "sentence_clusters": clusters,
            }

    return lookup


def apply_simple_embeddings(
    entries: List[Dict[str, Any]],
    transcript_key: str,
    parquet_lookup: Dict[str, Dict[int, Dict[str, Any]]],
) -> None:
    transcript_name = Path(str(transcript_key)).name
    entry_lookup = parquet_lookup.get(transcript_name)
    if not entry_lookup:
        debug_print(f"No parquet rows found for transcript {transcript_name}")
        return

    for idx, entry in enumerate(entries):
        entry_idx_value = entry.get("entry_idx", entry.get("index", idx))
        try:
            entry_idx_int = int(entry_idx_value)
        except (TypeError, ValueError):
            entry_idx_int = idx

        entry.setdefault("entry_idx", entry_idx_int)
        entry.setdefault("index", entry_idx_int)
        entry.setdefault("base_file", transcript_name)
        entry.setdefault("source_file", transcript_name)

        parquet_entry = entry_lookup.get(entry_idx_int)
        if parquet_entry is None:
            continue

        entry.setdefault(
            "sentence_embeddings", parquet_entry.get("sentence_embeddings", [])
        )
        clusters = parquet_entry.get("sentence_clusters", [])
        entry.setdefault("sentence_clusters", clusters)
        entry.setdefault("clusters_present", clusters)


def get_entries(payload: Dict[str, Any], *, minutes: bool) -> Optional[List[Dict[str, Any]]]:
    if minutes:
        for key in ("minutes", "minute_entries"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                return [value]
        # Some minutes-style payloads still store entries under "transcript".
        for key in ("transcript", "entries"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                return [value]
        return None

    for key in ("transcript", "entries"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            return [value]
    return None


def set_entries(payload: Dict[str, Any], entries: List[Dict[str, Any]], *, minutes: bool) -> None:
    if minutes:
        payload["minutes"] = entries
    else:
        payload["transcript"] = entries


def _clamp_sim(values: np.ndarray) -> np.ndarray:
    return np.clip(values, -1.0, 1.0)


def _recent_prev_sentence_count(
    entries: Iterable[Dict[str, Any]],
    sentence_counts: Dict[int, int],
    target_idx: int,
    window: int = PREVIOUS_PASSAGES_WINDOW,
) -> int:
    previous_indices: List[int] = []
    for pos, entry in enumerate(entries):
        entry_idx = _get_entry_idx_value(entry, pos)
        try:
            idx_value = int(entry_idx)
        except (TypeError, ValueError):
            continue

        if idx_value < target_idx:
            previous_indices.append(idx_value)

    recent_indices = previous_indices[-window:]
    return sum(sentence_counts.get(idx_value, 0) for idx_value in recent_indices)


def _compute_sim_from_embeddings(
    target_idx: int,
    base_file: str,
    entries: Iterable[Dict[str, Any]],
    embeddings_by_idx: Dict[int, np.ndarray],
) -> Tuple[Optional[float], Optional[float], List[float], int, int]:
    if not base_file:
        return None, None, [], 0, 0

    base_name = Path(str(base_file)).name

    prev_records: List[Tuple[int, np.ndarray]] = []
    target_vectors: List[np.ndarray] = []
    for entry in entries:
        entry_base = entry.get("base_file")
        if entry_base and Path(str(entry_base)).name != base_name:
            continue

        try:
            entry_idx = int(entry.get("index", entry.get("entry_idx")))
        except (TypeError, ValueError):
            continue

        emb = embeddings_by_idx.get(entry_idx)
        if emb is None:
            emb = np.empty((0, 0))
        if emb.size == 0:
            continue

        if entry_idx < target_idx:
            prev_records.append((entry_idx, emb))
        elif entry_idx == target_idx:
            target_vectors.append(emb)

    if not target_vectors:
        return None, None, [], 0, 0

    recent_prev_records = prev_records[-PREVIOUS_PASSAGES_WINDOW:]
    recent_prev_vectors = [emb for _, emb in recent_prev_records]

    prev_emb = (
        normalize_rows(np.vstack(recent_prev_vectors))
        if recent_prev_vectors
        else np.empty((0, 0))
    )
    target_emb = normalize_rows(np.vstack(target_vectors))

    if target_emb.size == 0:
        return None, None, [], 0, 0

    if prev_emb.size == 0:
        max_prev = np.zeros(target_emb.shape[0], dtype=float)
    else:
        sims = target_emb.dot(prev_emb.T)
        max_prev = _clamp_sim(np.max(sims, axis=1))

    embed_sim_raw = float(np.mean(max_prev)) if max_prev.size else None

    prev_sentence_count = prev_emb.shape[0]
    target_sentence_count = target_emb.shape[0]
    k = max(1, prev_sentence_count + max(0, target_sentence_count - 1))
    denom = 1.0 - predicted_one_minus_sim(k)
    if embed_sim_raw is None or denom <= 0.0 or not math.isfinite(denom):
        embed_sim = embed_sim_raw
    else:
        embed_sim = max(min(embed_sim_raw / (denom * 2.2), 1), -1.0)

    return embed_sim_raw, embed_sim, max_prev.tolist(), prev_sentence_count, target_sentence_count


def _compute_sim_for_target(
    target: Dict[str, Any],
    entries: Iterable[Dict[str, Any]],
    embeddings_by_idx: Dict[int, np.ndarray],
    sentence_counts: Dict[int, int],
    cum_sentences_map: Dict[int, int],
) -> Tuple[Optional[float], Optional[float], List[float]]:
    base_file = target.get("base_file")
    try:
        target_idx = int(target.get("index", target.get("entry_idx")))
    except (TypeError, ValueError):
        return None, None, []

    stored_max_prev = target.get("max_prev_sim")
    target_sentence_count = sentence_counts.get(target_idx)
    cum_sentences = target.get("cum_sentences")
    if not isinstance(cum_sentences, (int, float)) or isinstance(cum_sentences, bool):
        cum_sentences = cum_sentences_map.get(target_idx)

    if isinstance(stored_max_prev, list):
        max_prev = [float(v) for v in stored_max_prev]
        embed_sim_raw = float(np.mean(max_prev)) if max_prev else target.get("embed_sim_raw")
        prev_sentence_count = _recent_prev_sentence_count(
            entries, sentence_counts, target_idx
        )

        k = max(1, prev_sentence_count + max(0, (target_sentence_count or len(max_prev)) - 1))
        denom = 1.0 - predicted_one_minus_sim(k)
        if embed_sim_raw is None or denom <= 0.0 or not math.isfinite(denom):
            embed_sim = embed_sim_raw
        else:
            embed_sim = max(min(embed_sim_raw / (denom *2.2), 1.0), -1.0)
        return embed_sim_raw, embed_sim, max_prev

    embed_sim_raw, embed_sim, max_prev, _, _ = _compute_sim_from_embeddings(
        target_idx, base_file, entries, embeddings_by_idx
    )
    return embed_sim_raw, embed_sim, max_prev


def _strip_embedding_vectors(obj: Any) -> None:
    """Remove embedding vector fields from nested dict/list structures."""

    if isinstance(obj, dict):
        for key in list(obj.keys()):
            if "embedding" in key:
                obj.pop(key, None)
        for value in obj.values():
            _strip_embedding_vectors(value)
    elif isinstance(obj, list):
        for item in obj:
            _strip_embedding_vectors(item)


def _extract_sentence_embeddings(entry: Dict[str, Any]) -> np.ndarray:
    raw_embeddings = entry.get("sentence_embeddings") or []
    if not isinstance(raw_embeddings, list):
        return np.empty((0, 0))
    vectors: List[np.ndarray] = []
    for vec in raw_embeddings:
        arr = np.asarray(vec, dtype=float)
        if arr.ndim != 1:
            arr = arr.reshape(-1)
        vectors.append(arr)
    return normalize_rows(np.vstack(vectors)) if vectors else np.empty((0, 0))


def _parse_substantiveness_scores(entry: Dict[str, Any]) -> Optional[List[Optional[float]]]:
    values = entry.get("sentence_substantiveness")
    if not isinstance(values, list):
        return None

    parsed: List[Optional[float]] = []
    for value in values:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            parsed.append(float(value))
        else:
            parsed.append(None)
    return parsed


def _filter_embeddings_by_substantiveness(
    embeddings: np.ndarray,
    scores: Optional[List[Optional[float]]],
    threshold: float = SUBSTANTIVENESS_THRESHOLD,
) -> Tuple[np.ndarray, Optional[List[Optional[float]]]]:
    if embeddings.size == 0:
        return embeddings, None

    if not scores:
        return embeddings, None

    aligned = np.full((embeddings.shape[0],), np.nan, dtype=float)
    for idx in range(min(len(scores), embeddings.shape[0])):
        score = scores[idx]
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            aligned[idx] = float(score)

    has_valid = np.any(~np.isnan(aligned))
    if has_valid and np.nanmax(aligned) >= threshold:
        keep_mask = aligned >= threshold
        keep_mask = np.where(np.isnan(aligned), False, keep_mask)
        filtered_embeddings = embeddings[keep_mask]
        filtered_scores = [
            None if np.isnan(value) else float(value)
            for value, keep in zip(aligned, keep_mask)
            if keep
        ]
        return filtered_embeddings, filtered_scores

    return embeddings, [None if np.isnan(value) else float(value) for value in aligned]


def _compute_mean_embedding(embeddings: np.ndarray) -> Optional[np.ndarray]:
    if embeddings.size == 0:
        return None
    mean_vec = np.mean(embeddings, axis=0)
    norm = np.linalg.norm(mean_vec)
    if norm == 0.0:
        return None
    return mean_vec / norm


def _compute_weighted_mean_embedding(
    embeddings: np.ndarray, weights: Optional[Sequence[Optional[float]]]
) -> Optional[np.ndarray]:
    if embeddings.size == 0:
        return None

    if not weights:
        return _compute_mean_embedding(embeddings)

    trimmed_weights: List[float] = []
    for idx in range(min(len(weights), embeddings.shape[0])):
        weight = weights[idx]
        if not isinstance(weight, (int, float)) or isinstance(weight, bool):
            trimmed_weights.append(0.0)
        else:
            trimmed_weights.append(float(weight))

    weight_arr = np.asarray(trimmed_weights, dtype=float)
    if weight_arr.size == 0:
        return _compute_mean_embedding(embeddings)

    aligned_embeddings = embeddings[: weight_arr.shape[0]]

    positive_mask = weight_arr > 0.0
    if not np.any(positive_mask):
        return _compute_mean_embedding(embeddings)

    weight_arr = weight_arr[positive_mask]
    trimmed_embeddings = aligned_embeddings[positive_mask]

    weight_sum = float(np.sum(weight_arr))
    if weight_sum <= 0.0 or not math.isfinite(weight_sum):
        return _compute_mean_embedding(embeddings)

    normalized_weights = weight_arr / weight_sum
    weighted_vec = np.sum(trimmed_embeddings * normalized_weights[:, None], axis=0)
    norm = np.linalg.norm(weighted_vec)
    if norm == 0.0:
        return None
    return weighted_vec / norm


def compute_focus_score_for_entry(
    current_embeddings: np.ndarray,
    previous_embeddings: List[Tuple[np.ndarray, Optional[List[Optional[float]]]]],
) -> Optional[float]:
    if current_embeddings.size == 0:
        return None

    valid_previous = [
        pair
        for pair in previous_embeddings
        if isinstance(pair[0], np.ndarray) and pair[0].size
    ]
    if not valid_previous:
        return None

    last_three = valid_previous[-3:]
    last_three_embeddings = [arr for arr, _ in last_three]
    emb_curr = normalized_mean(last_three_embeddings)
    if emb_curr is None:
        return None

    older_count = len(valid_previous) - len(last_three)
    emb_old: Optional[np.ndarray] = None
    if older_count > 0:
        emb_old = normalized_mean([arr for arr, _ in valid_previous[:older_count]])

    candidate_vectors: List[Tuple[np.ndarray, Optional[float]]] = []
    for arr, scores in last_three:
        for idx, vec in enumerate(arr):
            score_value: Optional[float] = None
            if scores is not None and idx < len(scores):
                candidate_score = scores[idx]
                if isinstance(candidate_score, (int, float)) and not isinstance(
                    candidate_score, bool
                ):
                    score_value = float(candidate_score)
            candidate_vectors.append((vec, score_value))
    if not candidate_vectors:
        return None

    scored_vectors: List[Tuple[float, np.ndarray]] = []
    for vec, subst_prob in candidate_vectors:
        cos_curr = float(vec.dot(emb_curr))
        score = cos_curr
        if emb_old is not None:
            score -= float(vec.dot(emb_old)) / 5.0
        weight = 1.0
        if isinstance(subst_prob, (int, float)) and not isinstance(subst_prob, bool):
            weight = math.sqrt(subst_prob) if subst_prob > 0.0 else 0.0
        scored_vectors.append((score * weight, vec))

    scored_vectors.sort(key=lambda x: x[0], reverse=True)
    top_vectors = [vec for _, vec in scored_vectors[:2]]
    if not top_vectors:
        return None

    top_matrix = np.vstack(top_vectors)
    sims = current_embeddings.dot(top_matrix.T)
    if sims.size == 0:
        return None

    max_sims = sims.max(axis=1)
    return float(max_sims.mean())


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


def compute_recent_similarity_ratio(
    idx: int,
    mean_embeddings_by_pos: Dict[int, Optional[np.ndarray]],
    window: int = PREVIOUS_PASSAGES_WINDOW,
) -> Optional[float]:
    """Compare current similarity to recent entries against the previous entry's."""

    if idx <= 0 or window <= 1:
        return None

    current = mean_embeddings_by_pos.get(idx)
    prev_embedding = mean_embeddings_by_pos.get(idx - 1)
    if current is None or prev_embedding is None:
        return None

    window_start = max(0, idx - window)
    recent_positions = list(range(window_start, idx))

    recent_candidates: List[np.ndarray] = [
        emb
        for pos in recent_positions
        for emb in [mean_embeddings_by_pos.get(pos)]
        if emb is not None
    ]
    if not recent_candidates:
        return None

    current_max = max(float(current.dot(candidate)) for candidate in recent_candidates)

    prev_recent_candidates: List[np.ndarray] = [
        emb
        for pos in recent_positions[:-1]
        for emb in [mean_embeddings_by_pos.get(pos)]
        if emb is not None
    ]
    if not prev_recent_candidates:
        return None

    prev_max = max(float(prev_embedding.dot(candidate)) for candidate in prev_recent_candidates)
    if prev_max == 0.0:
        return None

    return float(current_max / prev_max)


def compute_speaker_word_shares(
    entries: List[Dict[str, Any]],
    text_field: str = "content",
    weight_fn: Optional[Callable[[Dict[str, Any], int], Optional[float]]] = None,
) -> Dict[int, Optional[float]]:
    tokenized_entries: List[List[Tuple[List[str], float]]] = []
    speakers: List[Optional[str]] = []

    for entry in entries:
        content = _get_entry_text(entry, text_field) or ""
        sentences = _split_into_sentences(content)
        if not sentences:
            sentences = [content]

        weighted_sentences: List[Tuple[List[str], float]] = []
        for sent_idx, sentence in enumerate(sentences):
            tokens = _tokenize_words(sentence)
            weight = _resolve_weight(
                weight_fn(entry, sent_idx) if weight_fn is not None else None
            )
            weighted_sentences.append((tokens, weight))

        tokenized_entries.append(weighted_sentences)
        speakers.append(_normalize_speaker_name(entry.get("speaker")))

    freqs: Counter = Counter()
    for sentences in tokenized_entries:
        for tokens, weight in sentences:
            freqs.update({tok: weight for tok in tokens})

    first_speaker_by_word: Dict[str, Optional[str]] = {}
    for sentences, speaker in zip(tokenized_entries, speakers):
        for tokens, _ in sentences:
            for tok in tokens:
                if tok not in first_speaker_by_word:
                    first_speaker_by_word[tok] = speaker

    word_weights = {w: 1.0 / freq for w, freq in freqs.items() if freq > 0}

    shares: Dict[int, Optional[float]] = {}
    for idx, sentences in enumerate(tokenized_entries):
        denom = sum(
            word_weights.get(t, 0.0) * weight
            for tokens, weight in sentences
            for t in tokens
        )
        if denom <= 0:
            shares[idx] = None
            continue

        num = sum(
            word_weights.get(t, 0.0) * weight
            for tokens, weight in sentences
            for t in tokens
            if first_speaker_by_word.get(t) == speakers[idx]
        )

        shares[idx] = float(num / denom) if denom > 0 else None

    return shares


def compute_key_word_scores(
    entries: List[Dict[str, Any]],
    doc_word_freqs: Counter,
    text_field: str = "content",
) -> Dict[int, Optional[float]]:
    total_words = sum(doc_word_freqs.values())
    if total_words <= 0:
        return {}

    seen_words: Set[str] = set()
    scores: Dict[int, Optional[float]] = {}
    words_processed = 0

    for idx, entry in enumerate(entries):
        content = _resolve_entry_text(entry, text_field) or ""
        tokens = _tokenize_words(content)
        passage_length = len(tokens)

        if passage_length == 0:
            scores[idx] = None
            continue

        substantiveness_scores = _parse_substantiveness_scores(entry) or []

        def _sentence_weight(sent_idx: int) -> float:
            if sent_idx < len(substantiveness_scores):
                value = substantiveness_scores[sent_idx]
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    numeric = float(value)
                    if math.isfinite(numeric):
                        return numeric
            return 1.0

        sentences = _split_into_sentences(content)
        if not sentences:
            sentences = [content]

        new_words: List[Tuple[str, float]] = []
        for sent_idx, sentence in enumerate(sentences):
            weight = _sentence_weight(sent_idx)
            for tok in _tokenize_words(sentence):
                if tok not in seen_words:
                    new_words.append((tok, weight))
                    seen_words.add(tok)

        weighted_sum = 0.0
        total_weight = 0.0
        for tok, weight in new_words:
            freq = doc_word_freqs.get(tok, 0)
            if freq <= 0:
                continue

            proportion = float(freq) / float(total_words)
            if proportion <= 0.0 or proportion >= 1.0:
                continue

            base = 1.0 - proportion
            scaled_words_processed = (20.0 * words_processed) / float(
                words_processed + 20.0
            )
            term_before = base**scaled_words_processed
            term_passage = 1.0 - (base**passage_length)
            denom = term_before * term_passage
            if denom <= 0.0 or not math.isfinite(denom):
                continue

            prob = proportion / denom
            if math.isfinite(prob):
                weighted_sum += prob * weight
                total_weight += weight

        if total_weight > 0.0:
            scores[idx] = float(weighted_sum / total_weight)
        else:
            scores[idx] = 0.0

        words_processed += passage_length

    return scores


def _count_name_mentions_in_tokens(
    tokens: List[str],
    name_tokens: List[str],
    unique_name_tokens: Tuple[str, ...],
    unique_token_set: Optional[set] = None,
) -> int:
    if not tokens or not name_tokens:
        return 0

    total = 0
    i = 0
    m = len(unique_name_tokens)

    if unique_token_set is None:
        unique_token_set = set(unique_name_tokens)

    while i < len(tokens):
        if m > 1 and tokens[i : i + m] == list(unique_name_tokens):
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


def count_named_responses_in_window(
    entries: Sequence[Dict[str, Any]],
    idx: int,
    *,
    text_field: str = "content",
    window: int = 4,
) -> int:
    if idx < 0 or idx >= len(entries):
        return 0

    normalized_speaker = _normalize_speaker_name(entries[idx].get("speaker"))
    if not normalized_speaker:
        return 0

    name_tokens = set(normalized_speaker.split())
    if not name_tokens:
        return 0

    named_responses = 0
    for offset in range(1, window + 1):
        future_idx = idx + offset
        if future_idx >= len(entries):
            break

        future_entry = entries[future_idx]
        future_speaker = _normalize_speaker_name(future_entry.get("speaker"))
        if future_speaker is not None and future_speaker == normalized_speaker:
            continue

        content = _resolve_entry_text(future_entry, text_field)
        if not isinstance(content, str):
            continue

        content_tokens = set(_tokenize_words(content))
        if name_tokens & content_tokens:
            named_responses += 1

    return named_responses


def _wfstestb_required_paths(module: Any) -> List[Path]:
    return [
        Path(module.SENTIMENT_MODEL_PATH),
        Path(module.SENTIMENT_ENCODER_PATH),
        Path(module.NEGATION_MODEL_PATH),
        Path(module.SUBJECT_MODEL_PATH),
        Path(module.SUBJECT_ENCODER_PATH),
        Path(module.ADDRESSED_MODEL_PATH),
        Path(module.CONSTRUCTIVENESS_MODEL_PATH),
        Path(module.CONSTRUCTIVENESS_ENCODER_PATH),
    ]


def _wfstestb_resources_available() -> bool:
    if _WFSTESTB_RESOURCE_CACHE is not None:
        return True

    try:
        import wfstestb as wfs_mod
    except Exception:
        return False

    required_paths = _wfstestb_required_paths(wfs_mod)
    return all(path.is_file() for path in required_paths)


def _load_wfstestb_resources() -> Optional[Dict[str, Any]]:
    global _WFSTESTB_RESOURCE_CACHE

    if _WFSTESTB_RESOURCE_CACHE is not None:
        return _WFSTESTB_RESOURCE_CACHE

    try:
        import joblib
        import wfstestb as wfs_mod
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # pragma: no cover - defensive
        debug_print(f"Unable to import wfstestb resources: {exc}")
        return None

    required_paths = _wfstestb_required_paths(wfs_mod)
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        debug_print(
            "Skipping wfstestb sentence-weighted WFS; missing artifacts: "
            + ", ".join(missing)
        )
        return None

    try:
        embedder = SentenceTransformer(
            wfs_mod.EMBED_MODEL_NAME, trust_remote_code=True
        )
        resources = {
            "embedder": embedder,
            "sentiment_clf": joblib.load(wfs_mod.SENTIMENT_MODEL_PATH),
            "sentiment_le": joblib.load(wfs_mod.SENTIMENT_ENCODER_PATH),
            "negation_clf": joblib.load(wfs_mod.NEGATION_MODEL_PATH),
            "subject_clf": joblib.load(wfs_mod.SUBJECT_MODEL_PATH),
            "subject_le": joblib.load(wfs_mod.SUBJECT_ENCODER_PATH),
            "addressed_clf": joblib.load(wfs_mod.ADDRESSED_MODEL_PATH),
            "constructiveness_clf": joblib.load(wfs_mod.CONSTRUCTIVENESS_MODEL_PATH),
            "constructiveness_le": joblib.load(
                wfs_mod.CONSTRUCTIVENESS_ENCODER_PATH
            ),
            "config": wfs_mod.WFSConfig(),
            "window": int(getattr(wfs_mod, "FUTURE_WINDOW", FUTURE_SENTIMENT_WINDOW)),
        }
    except Exception as exc:  # pragma: no cover - defensive
        debug_print(f"Failed to load wfstestb resources: {exc}")
        return None

    _WFSTESTB_RESOURCE_CACHE = resources
    return _WFSTESTB_RESOURCE_CACHE


def _compute_wfstestb_sentence_weighted_wfs(
    entries: List[Dict[str, Any]],
    *,
    payload: Optional[Dict[str, Any]] = None,
    text_field: str,
    debug: bool,
    debug_first_entry_only: bool,
    use_wfstestb: bool = False,
) -> Optional[List[Dict[str, Any]]]:
    if not use_wfstestb:
        return None

    if not _wfstestb_resources_available():
        return None

    resources = _load_wfstestb_resources()
    if resources is None:
        return None

    try:
        import wfstestb as wfs_mod
    except Exception:  # pragma: no cover - defensive
        return None

    working_entries: List[Dict[str, Any]] = []
    sentence_word_counts: Counter = Counter()
    total_sentences = 0
    sentence_clusters_by_entry: List[List[Optional[int]]] = []
    for entry in entries:
        entry.pop("weighted_future_sentiment", None)
        entry_copy = dict(entry)
        resolved_text = _resolve_entry_text(entry, text_field)
        entry_copy["content"] = resolved_text if isinstance(resolved_text, str) else ""
        sentences = _split_into_sentences(entry_copy["content"])
        clusters_raw = _cluster_list(
            entry.get("sentence_clusters") or entry.get("clusters_present")
        )
        aligned_clusters: List[Optional[int]] = []
        for idx, sentence in enumerate(sentences):
            total_sentences += 1
            tokens = set(_tokenize_words(sentence))
            if tokens:
                sentence_word_counts.update(tokens)
            if idx < len(clusters_raw):
                aligned_clusters.append(clusters_raw[idx])
            elif clusters_raw:
                aligned_clusters.append(clusters_raw[-1])
            else:
                aligned_clusters.append(None)
        sentence_clusters_by_entry.append(aligned_clusters[: len(sentences)])
        working_entries.append(entry_copy)

    payload_for_wfs = dict(payload or {})
    payload_for_wfs.setdefault("source_file", (payload or {}).get("source_file"))

    rows, _ = wfs_mod.compute_sentence_weighted_wfs_for_file(
        payload_for_wfs,
        working_entries,
        embedder=resources["embedder"],
        sentiment_clf=resources["sentiment_clf"],
        sentiment_le=resources["sentiment_le"],
        negation_clf=resources["negation_clf"],
        subject_clf=resources["subject_clf"],
        subject_le=resources["subject_le"],
        addressed_clf=resources["addressed_clf"],
        constructiveness_clf=resources["constructiveness_clf"],
        constructiveness_le=resources["constructiveness_le"],
        window=resources["window"],
        config=resources["config"],
        inference_cache=_WFSTESTB_INFERENCE_CACHE,
    )

    rare_threshold = 0.05 * float(total_sentences) if total_sentences else 0.0

    def _forward_bonus_multiplier(sentence: Any) -> float:
        if rare_threshold <= 0.0:
            return 1.0

        tokens = set(_tokenize_words(sentence)) if isinstance(sentence, str) else set()
        if not tokens:
            return 1.0

        rare_count = sum(
            1 for tok in tokens if sentence_word_counts.get(tok, 0) < rare_threshold
        )
        return 1.1 ** rare_count if rare_count else 1.0

    def _cluster_multiplier(
        target_index: int, future_entry_index: Any, sentence_index: Any
    ) -> float:
        try:
            target_idx = int(target_index)
        except (TypeError, ValueError):
            return 1.0
        try:
            future_idx = int(future_entry_index)
        except (TypeError, ValueError):
            return 1.0
        try:
            sent_idx = int(sentence_index)
        except (TypeError, ValueError):
            return 1.0

        if target_idx < 0 or target_idx >= len(sentence_clusters_by_entry):
            return 1.0
        target_clusters = {
            c for c in sentence_clusters_by_entry[target_idx] if c is not None
        }
        if not target_clusters:
            return 1.0

        prev_clusters: Set[int] = set()
        for back in range(1, 4):
            prev_idx = target_idx - back
            if prev_idx < 0:
                break
            if prev_idx < len(sentence_clusters_by_entry):
                prev_clusters.update(
                    c
                    for c in sentence_clusters_by_entry[prev_idx]
                    if c is not None
                )

        if future_idx < 0 or future_idx >= len(sentence_clusters_by_entry):
            return 1.0
        clusters_for_entry = sentence_clusters_by_entry[future_idx]
        if sent_idx < 0 or sent_idx >= len(clusters_for_entry):
            return 1.0
        cluster_label = clusters_for_entry[sent_idx]
        if cluster_label is None:
            return 1.0
        if cluster_label not in target_clusters:
            return 1.0
        if cluster_label in prev_clusters:
            return 1.0
        return 1.5

    for row in rows:
        details = row.get("details")
        if not isinstance(details, list) or not details:
            continue

        try:
            target_entry_index = int(row.get("entry_index", -1))
        except (TypeError, ValueError):
            target_entry_index = -1

        adjusted: List[Tuple[Dict[str, Any], float, float]] = []
        for detail in details:
            weight_value = detail.get("raw_weight", detail.get("weight_norm"))
            sentiment_score = detail.get("sentence_sentiment_score")
            if not isinstance(weight_value, (int, float)) or isinstance(weight_value, bool):
                continue
            if not isinstance(sentiment_score, (int, float)) or isinstance(
                sentiment_score, bool
            ):
                continue

            multiplier = _forward_bonus_multiplier(detail.get("sentence"))
            cluster_mult = _cluster_multiplier(
                target_entry_index,
                detail.get("future_entry_index"),
                detail.get("sentence_index"),
            )
            adjusted_weight = float(weight_value) * multiplier * cluster_mult
            adjusted.append((detail, adjusted_weight, float(sentiment_score)))

        weight_sum = sum(item[1] for item in adjusted)
        if weight_sum <= 0.0:
            continue

        normalized_weights = [item[1] / weight_sum for item in adjusted]
        sentence_weighted_wfs = sum(
            norm_weight * score
            for norm_weight, (_, _, score) in zip(normalized_weights, adjusted)
        )
        row["sentence_weighted_wfs"] = sentence_weighted_wfs

        for (detail, adjusted_weight, _), norm_weight in zip(
            adjusted, normalized_weights
        ):
            detail["raw_weight"] = adjusted_weight
            detail["weight_norm"] = norm_weight

    block_ids = wfs_mod._extract_block_ids(working_entries)
    seen_debug_blocks: Set[Any] = set()
    debug_rows: List[Dict[str, Any]] = []

    for row in rows:
        try:
            entry_index = int(row.get("entry_index", -1))
        except (TypeError, ValueError):
            continue

        if entry_index < 0 or entry_index >= len(entries):
            continue

        wfs_value = row.get("sentence_weighted_wfs")
        if isinstance(wfs_value, (int, float)) and not isinstance(wfs_value, bool):
            entries[entry_index]["weighted_future_sentiment"] = float(wfs_value)
        else:
            entries[entry_index]["weighted_future_sentiment"] = None

        entries[entry_index]["wfs_num_sentences_used"] = row.get("num_sentences_used")

        if not debug:
            continue

        block_id = block_ids[entry_index] if block_ids else None
        if debug_first_entry_only and block_id in seen_debug_blocks:
            continue

        seen_debug_blocks.add(block_id)

        components: List[Dict[str, Any]] = []
        for detail in row.get("details", []):
            weight = detail.get("weight_norm", detail.get("raw_weight"))
            components.append(
                {
                    "future_index": detail.get("future_entry_index"),
                    "sentence_index": detail.get("sentence_index"),
                    "sentence": detail.get("sentence"),
                    "sentiment_score": detail.get("sentence_sentiment_score"),
                    "weight": weight,
                }
            )

        debug_rows.append(
            {
                "index": entry_index,
                "entry_idx": entries[entry_index].get(
                    "entry_idx", entries[entry_index].get("index")
                ),
                "original_idx": entries[entry_index].get(
                    "original_idx", entries[entry_index].get("original_index")
                ),
                text_field: _get_entry_text(entries[entry_index], text_field),
                "weighted_future_sentiment": entries[entry_index].get(
                    "weighted_future_sentiment"
                ),
                "components": components,
            }
        )

    return debug_rows


def compute_weighted_future_sentiment_for_targets(
    entries: List[Dict[str, Any]],
    content_tokens: List[Set[str]],
    passage_embeddings: Dict[int, np.ndarray],
    sentence_embeddings: Dict[int, List[Tuple[np.ndarray, Set[str]]]],
    *,
    payload: Optional[Dict[str, Any]] = None,
    block_ids: Optional[List[Any]] = None,
    text_field: str = "content",
    debug: bool = False,
    debug_first_entry_only: bool = False,
    use_wfstestb: bool = False,
    use_negation: bool = True,
    use_substantiveness: bool = True,
) -> List[Dict[str, Any]]:
    """Compute weighted future sentiment only for target entries."""

    debug_rows: List[Dict[str, Any]] = []

    wfs_debug_rows = _compute_wfstestb_sentence_weighted_wfs(
        entries,
        payload=payload,
        text_field=text_field,
        debug=debug,
        debug_first_entry_only=debug_first_entry_only,
        use_wfstestb=use_wfstestb,
    )
    if wfs_debug_rows is not None:
        return wfs_debug_rows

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

    negation_clf = None
    if use_negation and NEGATION_MODEL_PATH.is_file():
        import joblib

        try:
            negation_clf = joblib.load(NEGATION_MODEL_PATH)
        except Exception:  # pragma: no cover - defensive
            negation_clf = None

    member_token_sets: List[Set[str]] = []
    seen_member_tokens: Set[frozenset] = set()
    for entry in entries:
        member_tokens = set(_tokenize_words(entry.get("speaker", "")))
        if not member_tokens:
            continue
        frozen_tokens = frozenset(member_tokens)
        if frozen_tokens in seen_member_tokens:
            continue
        seen_member_tokens.add(frozen_tokens)
        member_token_sets.append(member_tokens)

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

    def _negation_probability(embedding: Optional[np.ndarray]) -> Optional[float]:
        if embedding is None or negation_clf is None:
            return None
        try:
            probs = negation_clf.predict_proba(embedding.reshape(1, -1))[0]
        except Exception:
            return None
        return float(probs[-1]) if probs.size else None

    def _mean_embedding_for_entry(entry_index: int) -> Optional[np.ndarray]:
        entry = entries[entry_index]
        raw_embeddings = _extract_sentence_embeddings(entry)
        if use_substantiveness:
            subst_scores = _parse_substantiveness_scores(entry)
            weighted_mean = _compute_weighted_mean_embedding(
                raw_embeddings, subst_scores
            )
            if weighted_mean is not None:
                return weighted_mean
        return _compute_mean_embedding(raw_embeddings)

    def _cosine_similarity(vec_a: Optional[np.ndarray], vec_b: Optional[np.ndarray]) -> Optional[float]:
        if vec_a is None or vec_b is None:
            return None

        denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
        if denom <= 0.0:
            return None

        similarity = float(vec_a.dot(vec_b) / denom)
        if not math.isfinite(similarity):
            return None

        return similarity

    def _substantiveness_factor(scores: Optional[List[Optional[float]]], idx: int) -> float:
        if not use_substantiveness:
            return 1.0
        if not scores or idx >= len(scores):
            return 1.0
        value = scores[idx]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return 1.0
        clamped = min(max(float(value), 0.0), 1.0)
        return 1.0 - clamped

    block_ids = block_ids if block_ids and len(block_ids) == len(entries) else None

    seen_debug_blocks: Set[Any] = set()
    position_weights = [1.0, 0.75, 0.5, 0.3, 0.2]

    for idx, entry in enumerate(entries):
        if not _is_target_entry(entry) or "importance" not in entry:
            entry.pop("weighted_future_sentiment", None)
            continue

        speaker_tokens = set(_tokenize_words(entry.get("speaker", "")))
        current_speaker_norm = _normalize_speaker(entry.get("speaker"))
        current_block = block_ids[idx] if block_ids else None
        target_mean_embedding = _mean_embedding_for_entry(idx)

        max_idx = min(len(entries), idx + FUTURE_SENTIMENT_WINDOW + 1)
        future_indices: List[int] = []
        for future_idx in range(idx + 1, max_idx):
            if block_ids and block_ids[future_idx] != current_block:
                break

            if _normalize_speaker(entries[future_idx].get("speaker")) == current_speaker_norm:
                break
            future_indices.append(future_idx)

        weighted_sum = 0.0
        total_weight = 0.0
        similarity_scales: List[float] = []
        components: List[Dict[str, Any]] = []
        sentences_used = 0

        for offset, future_idx in enumerate(future_indices, start=1):
            future_entry = entries[future_idx]
            passage_embedding = passage_embeddings.get(future_idx)
            similarity = _cosine_similarity(
                target_mean_embedding, _mean_embedding_for_entry(future_idx)
            )
            sim_multiplier = (max(similarity, 0.0) ** 3) if similarity is not None else 0.0

            offset_weight = (
                position_weights[offset - 1]
                if offset - 1 < len(position_weights)
                else position_weights[-1]
            )

            sentences = _split_into_sentences(_get_entry_text(future_entry, text_field) or "")
            if not sentences:
                continue

            embeddings_and_tokens = sentence_embeddings.get(future_idx) or []
            subst_scores = _parse_substantiveness_scores(future_entry)

            raw_weights: List[float] = []
            sentence_scores: List[Optional[float]] = []
            negation_probabilities: List[Optional[float]] = []
            contains_target: List[bool] = []

            for sent_idx, sentence in enumerate(sentences):
                emb = embeddings_and_tokens[sent_idx][0] if sent_idx < len(embeddings_and_tokens) else None
                sent_tokens = (
                    embeddings_and_tokens[sent_idx][1]
                    if sent_idx < len(embeddings_and_tokens)
                    else set(_tokenize_words(sentence))
                )
                contains_current_name = bool(
                    speaker_tokens and sent_tokens and speaker_tokens.issubset(sent_tokens)
                )
                contains_other_member = False
                if sent_tokens:
                    for member_tokens in member_token_sets:
                        if not member_tokens or member_tokens == speaker_tokens:
                            continue
                        if member_tokens.issubset(sent_tokens):
                            contains_other_member = True
                            break

                if contains_current_name and contains_other_member:
                    name_multiplier = 1.5
                elif contains_current_name:
                    name_multiplier = 3.0
                elif contains_other_member:
                    name_multiplier = 0.4
                else:
                    name_multiplier = 1.0

                substantiveness_multiplier = _substantiveness_factor(subst_scores, sent_idx)
                base_weight = offset_weight * name_multiplier * substantiveness_multiplier
                raw_weights.append(base_weight)
                negation_probabilities.append(None)
                contains_target.append(contains_current_name)

                sentiment_value = _score_embedding(emb)
                if sentiment_value is None:
                    sentiment_value = future_entry.get("predicted_sentiment_score")
                if sentiment_value is None:
                    sentiment_value = _score_embedding(passage_embedding)

                sentence_scores.append(sentiment_value if sentiment_value is None else float(sentiment_value))

            if negation_clf is not None:
                for sent_idx, has_name in enumerate(contains_target):
                    if not has_name or sent_idx + 1 >= len(raw_weights):
                        continue
                    next_emb = (
                        embeddings_and_tokens[sent_idx + 1][0]
                        if sent_idx + 1 < len(embeddings_and_tokens)
                        else None
                    )
                    neg_prob = _negation_probability(next_emb)
                    if neg_prob is not None and neg_prob > NEGATION_THRESHOLD:
                        raw_weights[sent_idx + 1] *= NEGATION_FOLLOWUP_BOOST
                        raw_weights[sent_idx] *= NEGATION_PREV_SENTENCE_PENALTY
                    negation_probabilities[sent_idx + 1] = neg_prob

            for sent_idx, (weight, sentiment_value) in enumerate(
                zip(raw_weights, sentence_scores)
            ):
                if sentiment_value is None:
                    continue
                final_weight = weight
                if final_weight <= 0.0:
                    continue

                weighted_sum += float(sentiment_value) * final_weight
                total_weight += final_weight
                similarity_scales.append(sim_multiplier)
                sentences_used += 1

                if debug:
                    components.append(
                        {
                            "future_index": future_idx,
                            "sentence_index": sent_idx,
                            "sentence": sentences[sent_idx],
                            "sentence_sentiment_score": sentiment_value,
                            "weight": final_weight,
                            "raw_weight": weight,
                            "similarity": similarity,
                            "similarity_weight": sim_multiplier,
                            "importance_similarity": similarity,
                            "importance_similarity_cubed": sim_multiplier,
                            "negation_probability": negation_probabilities[sent_idx],
                        }
                    )

        if total_weight > 0.0:
            averaged_sentiment = weighted_sum / total_weight
            if similarity_scales:
                avg_similarity = float(sum(similarity_scales) / len(similarity_scales))
                entry["weighted_future_sentiment"] = averaged_sentiment * avg_similarity
            else:
                entry["weighted_future_sentiment"] = averaged_sentiment
        else:
            entry["weighted_future_sentiment"] = 0.0

        entry["wfs_num_sentences_used"] = sentences_used

        if debug and (not debug_first_entry_only or current_block not in seen_debug_blocks):
            seen_debug_blocks.add(current_block)
            normalized_components = [
                {
                    **comp,
                    "relative_weight": comp["weight"] / total_weight if total_weight else None,
                }
                for comp in components
            ]
            debug_rows.append(
                {
                    "index": idx,
                    "entry_idx": entry.get("entry_idx", entry.get("index")),
                    "original_idx": entry.get("original_idx", entry.get("original_index")),
                    text_field: _get_entry_text(entry, text_field),
                    "weighted_future_sentiment": entry["weighted_future_sentiment"],
                    "components": normalized_components,
                }
            )

    return debug_rows


def load_cluster_frequency_map(path: Path) -> Dict[int, float]:
    if not path.is_file():
        return {}

    data = json.loads(path.read_text(encoding="utf-8"))
    stats = data.get("label_statistics", []) if isinstance(data, dict) else []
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


def _normalize_index(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_target_entry(entry: Dict[str, Any]) -> bool:
    if PROCESS_ALL_AS_TARGETS:
        return True
    return (entry.get("type") or "").lower() == "target"


def _is_followup_entry(entry: Dict[str, Any]) -> bool:
    return (entry.get("type") or "").lower() == "followup"


def compute_influence_for_entry(
    entry_idx: int,
    mean_embeddings: Dict[int, Optional[np.ndarray]],
    entry_sources: Optional[Dict[int, Any]] = None,
    *,
    return_details: bool = False,
) -> Any:
    detail: Dict[str, Any] = {
        "future_indices": [],
        "current_to_future": [],
        "baseline_to_future": [],
    }

    current_source = entry_sources.get(entry_idx) if entry_sources else None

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

        normalized_base = Path(str(base_file)).name if base_file is not None else None
        normalized_transcript = Path(str(transcript)).name if transcript is not None else None
        return (normalized_transcript, normalized_base, original_idx)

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
        if entry_sources is None:
            return True
        current_orig = None
        candidate_orig = None
        current_source_meta = _normalized_entry_source(entry_idx)
        candidate_source_meta = _normalized_entry_source(candidate_idx)
        if current_source_meta:
            current_orig = current_source_meta[2]
        if candidate_source_meta:
            candidate_orig = candidate_source_meta[2]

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
        return _finalize(None)

    detail["future_indices"] = [idx for idx, _ in future_vectors]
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

    if influence is not None and entry_idx == 0:
        influence *= 0.04

    return _finalize(influence)


def process_file(
    path: Path,
    *,
    minutes: bool,
    minutes_constructiveness: bool,
    training: bool,
    normalize: bool,
    cluster_freq_map: Dict[int, float],
    debug: bool,
    use_substantiveness: bool,
    use_wfstestb: bool = False,
    parquet_lookup: Optional[Dict[str, Dict[int, Dict[str, Any]]]] = None,
) -> Tuple[
    Dict[str, Any],
    Path,
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = get_entries(payload, minutes=minutes)
    if entries is None:
        payload["_embed_note"] = "No entries list found"
        return payload, path, [], [], []

    if not training and parquet_lookup is not None:
        apply_simple_embeddings(entries, path.name, parquet_lookup)

    targets = [e for e in entries if _is_target_entry(e)]
    if not targets:
        payload["_embed_note"] = "No target entry present"
        return payload, path, [], [], []

    text_field = "minute" if minutes else "content"
    if minutes and all(_get_entry_text(entry, text_field) is None for entry in entries):
        text_field = "content"
    file_requested_expertise = payload.get("requested_expertise")
    use_substantiveness = use_substantiveness or not minutes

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

    doc_word_freqs = compute_document_word_frequencies(entries, text_field)
    normalized_speakers = [_normalize_speaker_name(e.get("speaker")) for e in entries]
    normalized_speakers_simple = [_normalize_speaker_value(e.get("speaker")) for e in entries]
    member_token_sets = _compute_member_token_sets(entries)
    block_ids = _extract_block_ids_safe(entries)
    predict_vagueness_and_substantiveness(entries, text_field=text_field)
    predict_constructiveness_scores(
        entries,
        text_field=text_field,
        minutes_constructiveness=minutes_constructiveness,
    )
    speaker_word_shares = (
        compute_speaker_word_shares(
            entries,
            text_field,
            weight_fn=(
                (lambda e, i: _substantiveness_weight(e, i)) if use_substantiveness else None
            ),
        )
        if has_expertise_targets
        else {}
    )
    key_word_scores = compute_key_word_scores(entries, doc_word_freqs, text_field)
    label_first_speaker: Dict[str, Optional[str]] = {}
    speaker_first_labels: Dict[str, Set[str]] = {}
    sentiment_filter = _is_followup_entry if training else None
    if minutes:
        sentiment_filter = _is_target_entry
    content_tokens, passage_embeddings, sentence_embedding_map = predict_entry_sentiments(
        entries, text_field=text_field, predicate=sentiment_filter
    )
    wfs_debug_rows = compute_weighted_future_sentiment_for_targets(
        entries,
        content_tokens,
        passage_embeddings,
        sentence_embedding_map,
        payload=payload,
        text_field=text_field,
        debug=debug,
        debug_first_entry_only=minutes,
        use_wfstestb=use_wfstestb and not minutes,
        use_negation=USE_NEGATION,
        use_substantiveness=use_substantiveness,
    )
    embeddings_by_idx: Dict[int, np.ndarray] = {}
    sentence_counts: Dict[int, int] = {}
    mean_embeddings_map: Dict[int, Optional[np.ndarray]] = {}
    mean_embeddings_by_pos: Dict[int, Optional[np.ndarray]] = {}
    entry_source_map: Dict[int, Tuple[Optional[str], Optional[str], Optional[int]]] = {}
    clusters_present: Dict[int, List[int]] = {}
    cum_sentences_map: Dict[int, int] = {}
    influence_details: List[Dict[str, Any]] = []
    entry_idx_values_by_pos: List[int] = []
    sentence_substantiveness_map: Dict[int, Optional[List[Optional[float]]]] = {}

    rolling_cum = 0
    computed_new_sentence_clusters: Dict[int, List[int]] = {}
    seen_clusters: Set[int] = set()
    for idx, entry in enumerate(entries):
        try:
            entry_idx_value = int(entry.get("index", entry.get("entry_idx")))
        except (TypeError, ValueError):
            entry_idx_value = idx

        raw_embeddings = _extract_sentence_embeddings(entry)
        subst_scores = _parse_substantiveness_scores(entry)
        if use_substantiveness:
            embeddings, filtered_subst_scores = _filter_embeddings_by_substantiveness(
                raw_embeddings, subst_scores
            )
            weighted_mean_embedding = _compute_weighted_mean_embedding(
                raw_embeddings, subst_scores
            )
        else:
            embeddings = raw_embeddings
            filtered_subst_scores = None
            weighted_mean_embedding = None
        embeddings_by_idx[entry_idx_value] = embeddings
        sentence_counts[entry_idx_value] = embeddings.shape[0]
        fallback_mean_embedding = _compute_mean_embedding(embeddings)
        resolved_mean_embedding = (
            weighted_mean_embedding
            if weighted_mean_embedding is not None
            else fallback_mean_embedding
        )
        mean_embeddings_map[entry_idx_value] = resolved_mean_embedding
        mean_embeddings_by_pos[idx] = resolved_mean_embedding
        sentence_substantiveness_map[entry_idx_value] = subst_scores
        clusters_present[entry_idx_value] = _cluster_list(
            entry.get("sentence_clusters") or entry.get("clusters_present") or []
        )

        entry_idx_values_by_pos.append(entry_idx_value)

        if not training:
            new_clusters = [
                cluster
                for cluster in clusters_present[entry_idx_value]
                if cluster not in seen_clusters
            ]
            seen_clusters.update(clusters_present[entry_idx_value])
            computed_new_sentence_clusters[entry_idx_value] = new_clusters

        source_file = entry.get("source_file") or path.name
        base_file = entry.get("base_file")
        normalized_source = Path(str(source_file)).name if source_file is not None else None
        normalized_base = Path(str(base_file)).name if base_file is not None else None
        original_idx = _normalize_index(entry.get("original_idx") or entry.get("original_index"))
        entry_source_map[idx] = (normalized_source, normalized_base, original_idx)

        provided_cum = entry.get("cum_sentences")
        if isinstance(provided_cum, (int, float)) and not isinstance(provided_cum, bool):
            rolling_cum = int(provided_cum)
        else:
            rolling_cum += sentence_counts[entry_idx_value]
        cum_sentences_map[entry_idx_value] = rolling_cum

    target_results: Dict[int, Tuple[Optional[float], Optional[float], List[float]]] = {}
    for target in targets:
        try:
            target_idx = int(target.get("index", target.get("entry_idx")))
        except (TypeError, ValueError):
            continue
        target_results[target_idx] = _compute_sim_for_target(
            target, entries, embeddings_by_idx, sentence_counts, cum_sentences_map
        )

    processed_targets: List[Dict[str, Any]] = []
    previous_sentence_embeddings: List[
        Tuple[np.ndarray, Optional[List[Optional[float]]]]
    ] = []
    cluster_occurrences: Dict[int, int] = {}
    length_scores: List[float] = []
    embed_sims: List[float] = []
    speaker_word_values: List[float] = []
    key_word_values: List[float] = []
    strict_expertise_values: List[float] = []
    dbpedia_coverage_strict_values: List[float] = []
    influence_values: List[float] = []
    weighted_future_sentiment_values: List[float] = []

    def _numeric(value: Any) -> Optional[float]:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None
    for idx, entry in enumerate(entries):
        content_value = _get_entry_text(entry, text_field)
        content_key = content_value.strip() if isinstance(content_value, str) else None
        expertise_gt = _resolve_expertise(entry)
        expertise_pred_model = _EXPERTISE_PRED_MAP.get(content_key) if content_key else None
        entry_idx_value, entry_idx = _resolve_and_set_entry_index(entry, idx)
        sentence_embeddings = embeddings_by_idx.get(
            entry_idx if entry_idx is not None else entry_idx_value,
            np.empty((0, 0)),
        )

        sentence_clusters_current = clusters_present.get(
            entry_idx if entry_idx is not None else entry_idx_value, []
        )
        substantiveness_scores = _parse_substantiveness_scores(entry)

        if _is_target_entry(entry):
            embed_sim_raw: Optional[float] = None
            embed_sim: Optional[float] = None
            max_prev: List[float] = []
            if entry_idx is not None and entry_idx in target_results:
                embed_sim_raw, embed_sim, max_prev = target_results[entry_idx]

            cum_sentences = entry.get("cum_sentences")
            if not isinstance(cum_sentences, (int, float)) or isinstance(cum_sentences, bool):
                cum_sentences = cum_sentences_map.get(
                    entry_idx if entry_idx is not None else entry_idx_value, 0
                )

            target_copy = deepcopy(entry)
            neighbor_passages = _extract_neighbor_passages(entries, idx, text_field)
            target_copy["neighbor_passages"] = neighbor_passages

            target_copy["max_prev_sim"] = max_prev
            target_copy["embed_sim_raw"] = embed_sim_raw
            target_copy["embed_sim"] = embed_sim

            similarity_ratio = compute_recent_similarity_ratio(
                idx, mean_embeddings_by_pos, window=PREVIOUS_PASSAGES_WINDOW
            )
            target_copy["recent_similarity_ratio"] = (
                None if similarity_ratio is None else float(similarity_ratio)
            )
            target_copy["cum_sentences"] = cum_sentences

            resolved_content = _resolve_entry_text(entry, text_field) or ""
            sentence_weights_for_entry = None
            if use_substantiveness:
                sentence_weights_for_entry = [
                    _substantiveness_weight(entry, sent_idx)
                    for sent_idx, _ in enumerate(_split_into_sentences(resolved_content))
                ]

            valence_words_score = _compute_future_marker_ratio(
                entries,
                idx,
                text_field,
                positive_markers=POSITIVE_RESPONSE_MARKER_SET,
                negative_markers=NEGATIVE_RESPONSE_MARKER_SET,
                member_token_sets=member_token_sets,
                block_ids=block_ids,
                normalized_speakers=normalized_speakers_simple,
            )
            target_copy["valence_words"] = (
                None if valence_words_score is None else float(valence_words_score)
            )

            mistake_words_score = _compute_future_marker_ratio(
                entries,
                idx,
                text_field,
                positive_markers=MISTAKE_RESPONSE_MARKER_SET,
                negative_markers=None,
                window=1,
                member_token_sets=member_token_sets,
                block_ids=block_ids,
                normalized_speakers=normalized_speakers_simple,
            )
            target_copy["mistake_words"] = (
                None if mistake_words_score is None else float(mistake_words_score)
            )

            vagueness_score = _compute_weighted_sentence_marker_ratio(
                entry,
                text_field,
                VAGUENESS_MARKER_SET,
                lambda e, i: _vagueness_weight(e, i),
            )
            target_copy["vagueness_words"] = (
                None if vagueness_score is None else float(vagueness_score)
            )
            redundant_score = _compute_weighted_sentence_marker_ratio(
                entry,
                text_field,
                REDUNDANCY_REFERENCE_MARKER_SET,
                lambda e, i: _redundancy_weight(e, i),
            )
            target_copy["redundant_words"] = (
                None if redundant_score is None else float(redundant_score)
            )

            wfs_value = _numeric(target_copy.get("weighted_future_sentiment"))
            if wfs_value is not None:
                weighted_future_sentiment_values.append(wfs_value)

            length_score_value = _numeric(target_copy.get("length_score"))
            if length_score_value is None or length_score_value < 0.0:
                tokenized_length = float(
                    len(_tokenize_words(_get_entry_text(entry, text_field) or ""))
                )
                length_score_value = tokenized_length
                target_copy["length_score"] = length_score_value

            if length_score_value is not None and length_score_value >= 0.0:
                length_scores.append(length_score_value)

            sentence_clusters = sentence_clusters_current
            new_sentence_clusters = _cluster_list(entry.get("new_sentence_clusters"))
            if not training:
                try:
                    idx_key = int(entry_idx_value)
                except (TypeError, ValueError):
                    idx_key = entry_idx_value
                fallback_new = computed_new_sentence_clusters.get(idx_key, [])
                if not new_sentence_clusters:
                    new_sentence_clusters = fallback_new
            target_copy["sentence_clusters"] = sentence_clusters
            target_copy["new_sentence_clusters"] = new_sentence_clusters

            rehash_value = compute_rehash_for_entry(int(entry_idx_value), mean_embeddings_map)
            target_copy["rehash"] = None if rehash_value is None else float(rehash_value)

            topic_novelty = 0.0

            def _sentence_weight(idx: int) -> float:
                if substantiveness_scores and idx < len(substantiveness_scores):
                    score = substantiveness_scores[idx]
                    if isinstance(score, (int, float)) and not isinstance(score, bool):
                        return float(score)
                return 1.0

            for cluster_idx, cluster in enumerate(sentence_clusters):
                occurrences = cluster_occurrences.get(cluster, 0)
                freq = float(cluster_freq_map.get(cluster, 0.0))
                topic_novelty += (1.0 / float(occurrences + 1)) * freq * _sentence_weight(
                    cluster_idx
                )

            target_copy["topic_novelty"] = float(topic_novelty)

            sentence_count = sentence_counts.get(int(entry_idx_value), 0)
            if not isinstance(sentence_count, (int, float)) or isinstance(
                sentence_count, bool
            ):
                sentence_count = 0
            sentence_count = int(sentence_count)
            if sentence_count <= 0:
                sentence_count = int(sentence_embeddings.shape[0]) if sentence_embeddings.size else 0
            sentence_count = max(1, sentence_count)
            unique_sentence_clusters = set(sentence_clusters)
            target_copy["variety"] = len(unique_sentence_clusters) / float(
                sentence_count
            )

            forward_clusters_score: Optional[float] = None
            forward_words_score: Optional[float] = None
            future_clusters: List[Tuple[int, float]] = []

            def _cluster_substantiveness_weight(entry_key: Any, cluster_idx: int) -> float:
                if not use_substantiveness:
                    return 1.0
                scores = sentence_substantiveness_map.get(entry_key)
                if scores and cluster_idx < len(scores):
                    score = scores[cluster_idx]
                    if isinstance(score, (int, float)) and not isinstance(score, bool):
                        return float(score)
                return 1.0

            for future_pos in range(idx + 1, min(len(entries), idx + 5)):
                future_idx_value = entry_idx_values_by_pos[future_pos]
                clusters_for_entry = clusters_present.get(future_idx_value, [])
                for cluster_idx, cluster in enumerate(clusters_for_entry):
                    future_clusters.append(
                        (
                            cluster,
                            _cluster_substantiveness_weight(
                                future_idx_value, cluster_idx
                            ),
                        )
                    )

            if future_clusters:
                target_cluster_set = set(sentence_clusters)
                prev_clusters_1 = (
                    set(
                        clusters_present.get(
                            entry_idx_values_by_pos[idx - 1], []
                        )
                    )
                    if idx - 1 >= 0
                    else set()
                )
                prev_clusters_2 = (
                    set(
                        clusters_present.get(
                            entry_idx_values_by_pos[idx - 2], []
                        )
                    )
                    if idx - 2 >= 0
                    else set()
                )
                weighted_total = 0.0
                weighted_hits = 0.0
                for cluster, subst_weight in future_clusters:
                    freq = cluster_freq_map.get(cluster)
                    weight = 1.0 / float(freq) if freq and freq > 0.0 else 1.0
                    if cluster in prev_clusters_1:
                        weight *= 0.5
                    elif cluster in prev_clusters_2:
                        weight *= 0.75
                    if isinstance(subst_weight, (int, float)) and not isinstance(
                        subst_weight, bool
                    ):
                        weight *= float(subst_weight)
                    weighted_total += weight
                    if cluster in target_cluster_set:
                        weighted_hits += weight

                if weighted_total > 0:
                    forward_clusters_score = float(weighted_hits / weighted_total)

            target_copy["forward_clusters"] = forward_clusters_score

            target_tokens = set(_tokenize_words(content_value or ""))
            prev_tokens: Set[str] = set()
            for offset in range(1, 4):
                prev_idx = idx - offset
                if prev_idx < 0:
                    break
                prev_content = _resolve_entry_text(entries[prev_idx], text_field)
                if isinstance(prev_content, str):
                    prev_tokens.update(_tokenize_words(prev_content))

            future_tokens: List[str] = []
            target_speaker = entry.get("speaker")
            for offset in range(1, 5):
                future_idx = idx + offset
                if future_idx >= len(entries):
                    break
                future_entry = entries[future_idx]
                if target_speaker is not None and future_entry.get("speaker") == target_speaker:
                    break
                future_content = _resolve_entry_text(future_entry, text_field)
                if isinstance(future_content, str):
                    future_tokens.extend(_tokenize_words(future_content))

            weighted_future_total = 0.0
            weighted_future_hits = 0.0
            for tok in future_tokens:
                freq = doc_word_freqs.get(tok, 0)
                if freq <= 0:
                    continue
                weight = 1.0 / float(freq)
                weighted_future_total += weight
                if tok in target_tokens and tok not in prev_tokens:
                    weighted_future_hits += weight

            if weighted_future_total > 0.0:
                forward_words_score = float(weighted_future_hits / weighted_future_total)

            target_copy["forward_words"] = forward_words_score
            target_copy["key_words"] = key_word_scores.get(idx)

            key_word_value = _numeric(target_copy.get("key_words"))
            if key_word_value is not None and key_word_value >= 0.0:
                key_word_values.append(key_word_value)

            inv_freqs: List[float] = []
            for cluster_idx, cluster in enumerate(sentence_clusters):
                freq = cluster_freq_map.get(cluster)
                if freq is None or freq <= 0.0:
                    continue
                inv_freqs.append((1.0 / float(freq)) * _sentence_weight(cluster_idx))
            target_copy["uniqueness"] = (
                float(sum(inv_freqs) / len(inv_freqs)) if inv_freqs else None
            )

            focus_score = compute_focus_score_for_entry(
                sentence_embeddings, previous_sentence_embeddings
            )
            target_copy["focus_score"] = None if focus_score is None else float(focus_score)

            embed_sim_value = _numeric(embed_sim)
            if embed_sim_value is not None and embed_sim_value >= 0.0:
                embed_sims.append(embed_sim_value)

            if has_expertise_targets and expertise_gt is not None:
                dbpedia_coverage = (
                    dbpedia_word_proportion(
                        content_value, sentence_weights_for_entry
                    )
                    if content_value
                    else 0.0
                )
                dbpedia_coverage_strict = 0.0
                if content_value:
                    dbpedia_coverage_strict, _ = dbpedia_strict_word_proportion(
                        content_value,
                        label_first_speaker,
                        speaker_first_labels,
                        normalized_speakers[idx],
                        sentence_weights_for_entry,
                    )

                target_copy["expertise_gt"] = expertise_gt
                target_copy["expertise_pred_model"] = expertise_pred_model
                target_copy["dbpedia_coverage"] = dbpedia_coverage
                target_copy["dbpedia_coverage_strict"] = dbpedia_coverage_strict
                target_copy["speaker_words"] = speaker_word_shares.get(idx)

                speaker_word_value = _numeric(target_copy.get("speaker_words"))
                if speaker_word_value is not None and speaker_word_value >= 0.0:
                    speaker_word_values.append(speaker_word_value)

                strict_expertise_value = _numeric(target_copy.get("strict_expertise"))
                if strict_expertise_value is not None and strict_expertise_value >= 0.0:
                    strict_expertise_values.append(strict_expertise_value)

                dbpedia_coverage_strict_value = _numeric(
                    target_copy.get("dbpedia_coverage_strict")
                )
                if (
                    dbpedia_coverage_strict_value is not None
                    and dbpedia_coverage_strict_value >= 0.0
                ):
                    dbpedia_coverage_strict_values.append(dbpedia_coverage_strict_value)

            influence_value = None
            influence_calc = None
            if "importance" in entry:
                if debug:
                    influence_value, influence_calc = compute_influence_for_entry(
                        idx,
                        mean_embeddings_by_pos,
                        entry_source_map,
                        return_details=True,
                    )
                else:
                    influence_value = compute_influence_for_entry(
                        idx, mean_embeddings_by_pos, entry_source_map
                    )
            target_copy["influence"] = None if influence_value is None else float(influence_value)

            influence_value_numeric = _numeric(target_copy.get("influence"))
            if influence_value_numeric is not None:
                influence_values.append(influence_value_numeric)

            named_count = count_named_responses_in_window(
                entries, idx, text_field=text_field
            )
            target_copy["named_count"] = named_count

            future_name_mentions = count_name_mentions_in_future_entries(
                entries, idx, text_field
            )
            target_copy["future_name_mentions"] = future_name_mentions

            if debug:
                influence_details.append(
                    {
                        "index": idx,
                        "entry_idx": entry.get("entry_idx", entry.get("index")),
                        "original_idx": entry.get("original_idx", entry.get("original_index")),
                        text_field: _get_entry_text(entry, text_field),
                        "importance": entry.get("importance"),
                        "influence": target_copy.get("influence"),
                        "calculations": influence_calc,
                    }
                )

            _strip_embedding_vectors(target_copy)
            processed_targets.append(target_copy)

        for cluster in sentence_clusters_current:
            cluster_occurrences[cluster] = cluster_occurrences.get(cluster, 0) + 1

        if isinstance(sentence_embeddings, np.ndarray) and sentence_embeddings.size:
            previous_sentence_embeddings.append(
                (sentence_embeddings, filtered_subst_scores)
            )

    def _apply_mean_sqrt_scaling(
        entries_list: List[Dict[str, Any]], key: str, values: List[float]
    ) -> None:
        if not values:
            return

        mean_sqrt = float(np.mean(np.sqrt(values)))
        if mean_sqrt <= 0.0 or not math.isfinite(mean_sqrt):
            return

        for entry in entries_list:
            entry_value = _numeric(entry.get(key))
            if entry_value is None:
                continue
            entry[key] = float(entry_value / mean_sqrt)

    def _apply_standardization(
        entries_list: List[Dict[str, Any]], key: str, values: List[float]
    ) -> Optional[Tuple[float, float]]:
        if not normalize or not values:
            return None

        mean_value = float(np.mean(values))
        std_value = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        if std_value <= 0.0 or not math.isfinite(std_value):
            return None

        for entry in entries_list:
            entry_value = _numeric(entry.get(key))
            if entry_value is None:
                continue
            entry[key] = float((entry_value - mean_value) / std_value)

        return (mean_value, std_value)

    _apply_standardization(processed_targets, "length_score", length_scores)
    _apply_mean_sqrt_scaling(processed_targets, "embed_sim", embed_sims)
    _apply_standardization(processed_targets, "speaker_words", speaker_word_values)
    _apply_standardization(processed_targets, "key_words", key_word_values)
    _apply_mean_sqrt_scaling(
        processed_targets, "strict_expertise", strict_expertise_values
    )
    _apply_standardization(
        processed_targets,
        "dbpedia_coverage_strict",
        dbpedia_coverage_strict_values,
    )

    wfs_params = _apply_standardization(
        processed_targets, "weighted_future_sentiment", weighted_future_sentiment_values
    )
    influence_params = _apply_standardization(
        processed_targets, "influence", influence_values
    )

    if wfs_params:
        wfs_mean_offset, wfs_scale = wfs_params
        for row in wfs_debug_rows:
            value = row.get("weighted_future_sentiment")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                row["weighted_future_sentiment"] = float(
                    (value - wfs_mean_offset) / wfs_scale
                )

    if influence_params:
        influence_mean_offset, influence_scale = influence_params
        for detail in influence_details:
            value = detail.get("influence")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                detail["influence"] = float((value - influence_mean_offset) / influence_scale)

    grouped_payload = {
        "source_file": Path(str(processed_targets[0].get("source_file") or path.name)).name,
        "text_field": "minute" if minutes else "content",
    }
    set_entries(grouped_payload, processed_targets, minutes=minutes)
    return (
        grouped_payload,
        path,
        wfs_debug_rows,
        influence_details,
    )


def main() -> None:
    args = parse_args()
    global DEBUG_MODE, PROCESS_ALL_AS_TARGETS
    DEBUG_MODE = args.debug or args.wfs
    PROCESS_ALL_AS_TARGETS = not args.training
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.all and args.minutes:
        raise ValueError("Use --all or --minutes, not both.")

    cluster_freq_map = load_cluster_frequency_map(args.cluster_frequencies)
    parquet_lookup: Optional[Dict[str, Dict[int, Dict[str, Any]]]] = None
    if not args.training:
        parquet_lookup = load_simple_parquet_embeddings(args.parquet)

    def run_for_mode(minutes_mode: bool) -> None:
        use_minutes_models = (
            minutes_mode and not args.minutes_use_default_models and not args.all
        )
        select_sentiment_artifacts(use_minutes_models)
        select_minutes_artifacts(use_minutes_models)

        if args.training:
            input_dir = args.input_dir_minutes if minutes_mode else args.input_dir
        else:
            input_dir = (
                DEFAULT_MINUTES_TRANSCRIPTS_DIR
                if minutes_mode
                else DEFAULT_RAW_TRANSCRIPTS_DIR
            )
        files = list_json_files(args.files, input_dir)
        if not files:
            print(f"No JSON files found in {input_dir}")
            return

        grouped_payloads: Dict[str, Dict[str, Any]] = {}
        grouped_wfs_debug: Dict[str, List[Dict[str, Any]]] = {}
        grouped_influence_debug: Dict[str, List[Dict[str, Any]]] = {}
        collect_wfs_debug = args.debug or args.wfs
        for path in files:
            (
                payload,
                original_path,
                wfs_debug_rows,
                influence_details,
            ) = process_file(
                path,
                minutes=minutes_mode,
                minutes_constructiveness=use_minutes_models,
                training=args.training,
                normalize=args.normalize,
                cluster_freq_map=cluster_freq_map,
                debug=collect_wfs_debug,
                use_substantiveness=args.minutes_use_substantiveness,
                use_wfstestb=args.use_wfstestb,
                parquet_lookup=parquet_lookup,
            )
            entries = get_entries(payload, minutes=minutes_mode)
            if not entries:
                out_path = args.output_dir / (original_path.stem + ".with_sims.json")
                out_path.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(
                    f"⚠️  {original_path.name}: no target entries; wrote {out_path.name}"
                )
                continue

            source_file = str(payload.get("source_file") or original_path.name)
            grouped_payload = grouped_payloads.setdefault(
                source_file,
                {
                    "source_file": Path(source_file).name,
                    "text_field": payload.get("text_field"),
                },
            )
            grouped_entries = get_entries(grouped_payload, minutes=minutes_mode)
            if grouped_entries is None:
                grouped_entries = []
                set_entries(grouped_payload, grouped_entries, minutes=minutes_mode)
            grouped_entries.extend(entries)

            if collect_wfs_debug and wfs_debug_rows:
                grouped_wfs_debug.setdefault(Path(source_file).name, []).extend(
                    wfs_debug_rows
                )

            if args.debug and influence_details:
                grouped_influence_debug.setdefault(Path(source_file).name, []).extend(
                    influence_details
                )

        for source_file, payload in sorted(grouped_payloads.items()):
            _strip_embedding_vectors(payload)
            out_path = args.output_dir / (Path(source_file).stem + ".with_sims.json")
            out_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"✅ {source_file} → {out_path.name}")

        if args.wfs:
            report = {
                "text_field": "minute" if minutes_mode else "content",
                "files": [],
            }
            for source_file in sorted(grouped_payloads):
                report["files"].append(
                    {
                        "source_file": Path(source_file).name,
                        "entries": grouped_wfs_debug.get(Path(source_file).name, []),
                    }
                )
            print(json.dumps(report, indent=2, ensure_ascii=False))

        if args.debug:
            for source_file, debug_rows in sorted(grouped_wfs_debug.items()):
                debug_out = args.output_dir / (Path(source_file).stem + ".wfsdebug.json")
                debug_payload = {
                    "source_file": source_file,
                    "text_field": "minute" if minutes_mode else "content",
                    "entries": debug_rows,
                }
                debug_out.write_text(
                    json.dumps(debug_payload, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                print(f"📝 Wrote weighted future sentiment debug to {debug_out.name}")

            for source_file, details in sorted(grouped_influence_debug.items()):
                sidecar_out = args.output_dir / (Path(source_file).stem + ".influence.json")
                payload = {
                    "source_file": source_file,
                    "text_field": "minute" if minutes_mode else "content",
                    "entries": details,
                }
                sidecar_out.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(f"📝 Wrote influence calculations to {sidecar_out.name}")

    if args.all:
        for minutes_mode in (False, True):
            run_for_mode(minutes_mode)
    else:
        run_for_mode(args.minutes)


if __name__ == "__main__":
    main()
