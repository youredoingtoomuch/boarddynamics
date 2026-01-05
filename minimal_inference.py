#!/usr/bin/env python3
"""
Minimal evaluation script that trains lightweight NLP-only classifiers
against transcript ground truths. Unlike ``unified_inference.py`` this script:

* Loads examples exclusively from ``generated_transcripts_with_predictions``.
* Ignores any external LLM predictions (no alignment step).
* Runs only the feature-based small models (XGBoost by default, optionally
  multinomial logistic regression via ``--logit``).
* Skips entries without ground-truth labels so segmented or partially
  annotated transcripts are handled gracefully.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

PREDICTED_TRANSCRIPTS_DIR = Path("generated_transcripts_with_predictions")

DEFAULT_SENTIMENT_MODEL_PATH = Path("xgb_target_sentiment_model.joblib")
DEFAULT_SENTIMENT_MODEL_PATH_MINUTES = Path("xgb_target_sentiment_model_minutes.joblib")
SENTIMENT_MODEL_ENV = "SENTIMENT_MODEL_PATH"
SENTIMENT_MODEL_ENV_MINUTES = "SENTIMENT_MODEL_PATH_MINUTES"
DEFAULT_MODEL_DIR = Path("trained_models")
DEFAULT_MODEL_DIR_LOGIT = Path("trained_models_logit")

LABEL_SETS: Dict[str, List[str]] = {
    "redundancy": ["topic_novel", "perspective_novel", "incremental", "redundant"],
    "focus": ["on_topic", "sidetracked", "tangent", "callback"],
    "importance": ["ignored", "medium", "high"],
    "response_valence_triggered": ["unpopular", "mixed_response", "neutral", "popular"],
    "expertise": ["mistake", "vague", "reasonable", "incisive", "domain_expert"],
}

# Alternate field names that may carry labels for the same construct.
CONSTRUCT_KEY_ALIASES: Dict[str, List[str]] = {
    # Historical payloads and downstream minutes conversions sometimes carry
    # ``response_valence`` instead of ``response_valence_triggered``.
    "response_valence_triggered": ["response_valence"],
}

# Backward-compatible keys for requested label fields that have changed name.
REQUESTED_KEY_ALIASES: Dict[str, List[str]] = {
    # Historical transcript payloads used "requested_response_valence" instead
    # of the current "requested_response_valence_triggered". Mapping both
    # keeps older minutes-compatible JSON usable with minimal inference.
    "response_valence_triggered": ["requested_response_valence"],
}

ORDER_MAP: Dict[str, Dict[str, int]] = {
    "redundancy": {
        "topic_novel": 2,
        "perspective_novel": 2,
        "incremental": 1,
        "redundant": 0,
    },
    "focus": {
        "on_topic": 1,
        "sidetracked": 0,
        "tangent": 0,
        "callback": 0,
    },
    "importance": {"ignored": 0, "medium": 1, "high": 2},
    "expertise": {
        "mistake": 0,
        "vague": 0,
        "reasonable": 1,
        "incisive": 2,
        "domain_expert": 2,
    },
    "response_valence_triggered": {
        "popular": 2,
        "mixed_response": 1,
        "neutral": 1,
        "unpopular": 0,
    },
}

FEATURE_COLUMNS: Dict[str, List[str]] = {
    "redundancy": [
        "embed_sim",
        "has_new_clusters",
        "rehash",
        "variety",
        "uniqueness",
        "topic_novelty",
        "recent_similarity_ratio",
        "length_chars",
        "insert_index",
        "constructiveness_score",
        "redundant_words",
        "substantiveness_score",
        "vagueness_score",
    ],
    "focus": [
        "focus_score",
        "rehash",
        "variety",
        "uniqueness",
        "topic_novelty",
        "recent_similarity_ratio",
        "length_chars",
        "insert_index",
        "constructiveness_score",
        "vagueness_words",
        "substantiveness_score",
        "vagueness_score",
    ],
    "importance": [
        "influence",
        "weighted_future_sentiment",
        "variety",
        "uniqueness",
        "topic_novelty",
        "insert_index",
        "forward_clusters",
        "forward_words",
        "key_words",
        "valence_words",
    ],
    "response_valence_triggered": [
        "weighted_future_sentiment",
        "length_chars",
        "influence",
        "insert_index",
        "forward_clusters",
        "forward_words",
        "key_words",
        "valence_words",
    ],
    "expertise": [
        "dbpedia_coverage",
        "dbpedia_coverage_strict",
        "variety",
        "uniqueness",
        "length_chars",
        "insert_index",
        "speaker_words",
        "constructiveness_score",
        "key_words",
        "mistake_words",
        "vagueness_words",
        "substantiveness_score",
        "vagueness_score",
    ],
}

DOCUMENT_PERCENTILE_FEATURES: Tuple[str, ...] = (
    "embed_sim",
    "influence",
    "future_name_mentions",
    "future_mentions",
    "forward_words",
    "forward_clusters",
    "weighted_future_sentiment",
    "wfs",
    "topic_novelty",
    "valence_words",
    "rehash",
    "dbpedia_coverage",
    "dbpedia_coverage_strict",
    "speaker_words",
    "mistake_words",
    "vagueness_words",
    "redundant_words",
    "focus_score",
)

CONSTRUCTIVENESS_FEATURE_PREFIX = "constructiveness_score_"
CONSTRUCTIVENESS_CONSTRUCTS = ("redundancy", "focus", "expertise")


def remove_constructiveness_base_feature_for_minutes(minutes_mode: bool) -> None:
    """Omit the aggregate constructiveness feature when operating in minutes mode.

    Minutes-mode payloads may only contain per-class constructiveness probabilities
    without an overall ``constructiveness_score``. To avoid relying on the missing
    aggregate and to emphasize the richer class probabilities, drop the base feature
    from construct feature lists when minutes mode is enabled.
    """

    if not minutes_mode:
        return

    for construct in CONSTRUCTIVENESS_CONSTRUCTS:
        cols = FEATURE_COLUMNS.get(construct, [])
        FEATURE_COLUMNS[construct] = [
            col for col in cols if col != "constructiveness_score"
        ]


FEATURE_WEIGHTS: Dict[str, Dict[str, float]] = {
    "redundancy": {"length_chars": 1},
    "focus": {"length_chars": 1},
    "importance": {"length_chars": 1},
    "response_valence_triggered": {"length_chars": 1},
    "expertise": {"length_chars": 1},
}

logger = logging.getLogger(__name__)


def sentiment_model_path(minutes_mode: bool) -> Path:
    """Resolve the XGBoost sentiment model path based on minutes mode and env vars."""

    env_key = SENTIMENT_MODEL_ENV_MINUTES if minutes_mode else SENTIMENT_MODEL_ENV
    env_value = os.getenv(env_key)
    if env_value:
        return Path(env_value)

    fallback = os.getenv(SENTIMENT_MODEL_ENV)
    if minutes_mode and fallback:
        return Path(fallback)

    return (
        DEFAULT_SENTIMENT_MODEL_PATH_MINUTES if minutes_mode else DEFAULT_SENTIMENT_MODEL_PATH
    )


def _jsonish_loads(value: Any) -> Any:
    """Attempt to parse JSON-like strings without raising on failure."""

    if isinstance(value, str):
        text = value.strip()
        if text and text[0] in "[{":
            try:
                return json.loads(text)
            except Exception:
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug("Failed to parse JSON-ish string; returning raw value: %r", value)
                return value
    return value


def coerce_numeric(value: Any) -> Optional[float]:
    """Best-effort numeric coercion that treats blanks/NaN as missing."""

    if value is None:
        return None

    if isinstance(value, bool):
        return int(value)

    if isinstance(value, (int, np.integer)):
        return int(value)

    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else float(value)

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("%"):
            try:
                return float(text.rstrip("% ")) / 100
            except ValueError:
                return None
        try:
            return float(text)
        except ValueError:
            return None

    if isinstance(value, dict):
        # Common patterns include wrapper dictionaries like {"value": 0.1}
        # or nested structures that carry numeric values under keys such as
        # "score" or "coverage". Fall back to the mean of any numeric values
        # present to keep loosely structured telemetry usable.
        if "value" in value:
            return coerce_numeric(value.get("value"))

        numeric_values = [coerce_numeric(v) for v in value.values()]
        numeric_values = [v for v in numeric_values if v is not None and not np.isnan(v)]
        if numeric_values:
            return float(np.mean(numeric_values))

        return float(len(value)) if value else None

    if isinstance(value, (list, tuple)):
        if not value:
            return None
        numeric_items = [coerce_numeric(v) for v in value]
        numeric_items = [v for v in numeric_items if v is not None and not np.isnan(v)]
        if numeric_items:
            mean = float(np.mean(numeric_items))
            if not np.isnan(mean):
                return mean
        return float(len(value))

    return None


def constructiveness_feature_name(label: Any) -> str:
    text = re.sub(r"[^0-9A-Za-z]+", "_", str(label)).strip("_").lower()
    safe_label = text or "unknown"
    return f"{CONSTRUCTIVENESS_FEATURE_PREFIX}{safe_label}"


def register_constructiveness_feature(column_name: str, feature_names: Set[str]) -> None:
    feature_names.add(column_name)
    for construct in CONSTRUCTIVENESS_CONSTRUCTS:
        cols = FEATURE_COLUMNS.setdefault(construct, [])
        if column_name not in cols:
            cols.append(column_name)


def normalize_feature_values(
    features: Dict[str, Any],
    content: str,
    entry_index: Any,
    embed_sim_document_mean: Optional[float] = None,
) -> Dict[str, Any]:
    """Fill common feature columns with numeric fallbacks."""

    normalized = dict(features)

    embed_sim = coerce_numeric(normalized.get("embed_sim"))
    if embed_sim_document_mean is not None and embed_sim == 0.0:
        embed_sim = embed_sim_document_mean
    normalized["embed_sim"] = embed_sim

    length_chars = coerce_numeric(normalized.get("length_chars"))
    if length_chars is None and isinstance(content, str):
        length_chars = len(content)
    normalized["length_chars"] = length_chars

    insert_index = coerce_numeric(normalized.get("insert_index"))
    if insert_index is None:
        insert_index = coerce_numeric(entry_index)
    normalized["insert_index"] = insert_index

    normalized["forward_words"] = coerce_numeric(normalized.get("forward_words"))

    for score_key in ("vagueness_score", "substantiveness_score"):
        normalized[score_key] = coerce_numeric(normalized.get(score_key))

    def _count_tokens(obj: Any) -> Optional[float]:
        raw_obj = obj
        obj = _jsonish_loads(obj)

        if obj is None:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("Token count missing; received %r", raw_obj)
            return None

        if isinstance(obj, (int, float, np.integer, np.floating)):
            numeric = coerce_numeric(obj)
            if numeric is None and logger.isEnabledFor(logging.DEBUG):
                logger.debug("Token count coercion failed for %r", raw_obj)
            return numeric

        if isinstance(obj, str):
            words = obj.strip().split()
            if not words and logger.isEnabledFor(logging.DEBUG):
                logger.debug("Token count falling back to empty string length for %r", raw_obj)
            return len(words) if words else None

        if isinstance(obj, dict):
            for key in ("count", "token_count", "word_count"):
                if key in obj:
                    return coerce_numeric(obj.get(key))
            for key in ("tokens", "words", "word_tokens"):
                if isinstance(obj.get(key), (list, tuple)):
                    return float(len(obj.get(key)))
            numeric_values = [coerce_numeric(v) for v in obj.values()]
            numeric_values = [v for v in numeric_values if v is not None]
            if numeric_values:
                return float(np.mean(numeric_values))
            counts = [_count_tokens(v) for v in obj.values()]
            counts = [c for c in counts if c is not None]
            if counts:
                return float(np.mean(counts))
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Token count falling back to dict length for %r", raw_obj
                )
            return float(len(obj)) if obj else None

        if isinstance(obj, (list, tuple)):
            if not obj:
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug("Token count missing for empty iterable: %r", raw_obj)
                return None
            counts = [_count_tokens(v) for v in obj]
            counts = [c for c in counts if c is not None]
            if counts:
                return float(np.mean(counts))
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Token count falling back to iterable length for %r", raw_obj
                )
            return float(len(obj))

        return None

    speaker_words_numeric = _count_tokens(normalized.get("speaker_words"))
    normalized["speaker_words"] = speaker_words_numeric

    def _extract_coverage(value: Any) -> Optional[float]:
        raw_value = value
        value = _jsonish_loads(value)
        coverage_numeric = coerce_numeric(value)
        if coverage_numeric is not None:
            return coverage_numeric

        if isinstance(value, dict):
            for nested_key in ("coverage", "strict", "score", "fraction", "value"):
                coverage_numeric = coerce_numeric(value.get(nested_key))
                if coverage_numeric is not None:
                    return coverage_numeric
            nested_values = [coerce_numeric(v) for v in value.values()]
            nested_values = [v for v in nested_values if v is not None]
            if nested_values:
                return float(np.mean(nested_values))
            fallback_counts = [
                _extract_coverage(v)
                for v in value.values()
                if isinstance(v, (dict, list, tuple, str))
            ]
            fallback_counts = [v for v in fallback_counts if v is not None]
            if fallback_counts:
                return float(np.mean(fallback_counts))
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Coverage falling back to dict length for %r", raw_value
                )
            return float(len(value)) if value else None

        if isinstance(value, (list, tuple)):
            if not value:
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug("Coverage missing for empty iterable: %r", raw_value)
                return None
            numeric_items = [coerce_numeric(v) for v in value]
            numeric_items = [v for v in numeric_items if v is not None]
            if numeric_items:
                return float(np.mean(numeric_items))
            nested_items = [_extract_coverage(v) for v in value]
            nested_items = [v for v in nested_items if v is not None]
            if nested_items:
                return float(np.mean(nested_items))
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Coverage falling back to iterable length for %r", raw_value
                )
            return float(len(value))

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Coverage coercion failed for %r", raw_value)
        return None

    for coverage_key in ("dbpedia_coverage", "dbpedia_coverage_strict"):
        normalized[coverage_key] = _extract_coverage(normalized.get(coverage_key))

    if logger.isEnabledFor(logging.DEBUG):
        for key in ("speaker_words", "dbpedia_coverage", "dbpedia_coverage_strict"):
            val = normalized.get(key)
            raw_val = features.get(key)
            is_numeric = isinstance(val, (int, float, np.integer, np.floating)) and not (
                isinstance(val, float) and np.isnan(val)
            )
            if val is None or not is_numeric:
                logger.debug(
                    "Entry %s normalized %s is non-numeric or missing (normalized=%r, raw=%r)",
                    entry_index,
                    key,
                    val,
                    raw_val,
                )

    return normalized


def normalize_file_base(filename: str) -> str:
    if not filename:
        return ""
    name = Path(filename).name
    return name.split(".", 1)[0]


def apply_document_percentiles(
    rows: List[Dict[str, Any]], features: Iterable[str]
) -> List[Dict[str, Any]]:
    """Scale selected feature values to within-document percentile ranks."""

    if not rows:
        return rows

    df = pd.DataFrame(rows)
    if df.empty or "file_base" not in df.columns:
        logging.warning(
            "Cannot compute document percentiles because file_base is missing"
        )
        return rows

    df["file_base"] = df["file_base"].fillna("")
    percentile_df = df.copy()
    applied: List[str] = []

    for feature in features:
        if feature not in percentile_df.columns:
            continue

        series = pd.to_numeric(percentile_df[feature], errors="coerce")
        if series.notna().sum() == 0:
            continue

        percentile_values = series.groupby(percentile_df["file_base"]).transform(
            lambda s: s.rank(pct=True, method="average")
        )
        percentile_df[feature] = percentile_values
        applied.append(feature)

    if applied:
        logging.info(
            "Converted %d feature(s) to within-document percentiles: %s",
            len(applied),
            ", ".join(applied),
        )

    cleaned_df = percentile_df.where(pd.notna(percentile_df), None)
    return cleaned_df.to_dict(orient="records")


def resolve_label_value(
    construct: str, entry_obj: Dict[str, Any], ann_meta: Optional[Dict[str, Any]]
) -> Any:
    """Best-effort lookup for a construct label from entry or annotation metadata."""

    ann_meta = ann_meta or {}

    # 1) Direct construct value on the entry.
    if entry_obj.get(construct) is not None:
        return entry_obj.get(construct)

    # 2) Alternate construct names that may have been emitted by generators.
    for alias in CONSTRUCT_KEY_ALIASES.get(construct, []):
        if entry_obj.get(alias) is not None:
            return entry_obj.get(alias)
        if ann_meta.get(alias) is not None:
            return ann_meta.get(alias)

    # 3) Requested labels on either the entry or the annotation block.
    candidate_keys = [f"requested_{construct}", *REQUESTED_KEY_ALIASES.get(construct, [])]
    for key in candidate_keys:
        if entry_obj.get(key) is not None:
            return entry_obj.get(key)
        if ann_meta.get(key) is not None:
            return ann_meta.get(key)

    return None


def map_label(construct: str, value: Any) -> Optional[str]:
    if value is None:
        return None

    allowed = LABEL_SETS[construct]
    lower_allowed = {lbl.lower(): lbl for lbl in allowed}

    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in lower_allowed:
            return lower_allowed[norm]

    try:
        num = float(value)
        if construct == "importance":
            bins = [0.5, 1.5]
            labels = ["ignored", "medium", "high"]
            return labels[np.digitize(num, bins)]
        if construct in {"redundancy", "expertise", "response_valence_triggered"}:
            bins = [0.5, 1.5]
            labels = [allowed[0], allowed[2], allowed[-1]]
            idx = min(len(labels) - 1, np.digitize(num, bins))
            return labels[idx]
        if construct == "focus":
            return "on_topic" if num >= 0.5 else "sidetracked"
    except Exception:
        return None

    return None


def encode_label(construct: str, value: Any) -> Optional[int]:
    label = map_label(construct, value)
    if label is None:
        return None
    return ORDER_MAP[construct][label]


def _iter_entries(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Yield entry-like dictionaries from different annotation formats."""

    if "annotations" in data:
        for ann in data.get("annotations", []):
            minute_entries = ann.get("minute_entries")
            if minute_entries is None and ann.get("minute_entry") is not None:
                minute_entries = [ann.get("minute_entry")]

            if minute_entries:
                for minute_entry in minute_entries or []:
                    if isinstance(minute_entry, dict) and minute_entry.get(
                        "is_annotated"
                    ) is False:
                        continue

                    if isinstance(minute_entry, dict):
                        entry_obj = dict(minute_entry)
                    else:
                        entry_obj = {"minute": minute_entry}

                    if "content" not in entry_obj:
                        minute_text = entry_obj.get("minute")
                        if isinstance(minute_text, str):
                            entry_obj["content"] = minute_text

                    yield entry_obj, ann
                continue

            # Annotation payloads can either include "entry" or "entries".
            if "entries" in ann:
                for nested in ann.get("entries", []) or []:
                    if isinstance(nested, dict) and nested.get("is_annotated") is False:
                        continue

                    entry_obj = nested.get("entry") if isinstance(nested, dict) else None
                    if entry_obj:
                        yield entry_obj, ann
            elif "entry" in ann:
                entry_obj = ann.get("entry")
                if entry_obj:
                    yield entry_obj, ann
        return

    entries = (
        data.get("transcript")
        or data.get("entries")
        or data.get("minutes")
        or []
    )
    for entry in entries:
        yield entry, None


def list_transcript_files(
    dir_path: Path,
    minutes: bool = False,
    training: bool = False,
    allowed_files: Optional[Iterable[str]] = None,
) -> List[Path]:
    """Return candidate transcript files honoring minutes/training filters."""

    json_paths = sorted(dir_path.glob("*.json"))
    py_paths = sorted(dir_path.glob("*.py"))
    paths = json_paths + py_paths

    if minutes:
        minute_paths = [p for p in paths if "minutes" in p.stem]
        if minute_paths:
            paths = minute_paths

    if training and paths:
        paths = paths

    if allowed_files:
        allowed_set = set(allowed_files)
        allowed_names = {Path(item).name for item in allowed_set}
        paths = [
            p for p in paths if p.name in allowed_names or str(p) in allowed_set
        ]

    return paths


def load_transcripts(
    dir_path: Path,
    minutes: bool = False,
    training: bool = False,
    allowed_files: Optional[Iterable[str]] = None,
    skip_invalid: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Path]]:
    rows: List[Dict[str, Any]] = []
    logging.info("Loading transcripts from %s", dir_path)
    feature_names = {f for feats in FEATURE_COLUMNS.values() for f in feats}
    include_base_constructiveness = "constructiveness_score" in feature_names
    candidate_paths = list_transcript_files(
        dir_path,
        minutes=minutes,
        training=training,
        allowed_files=allowed_files,
    )
    paths: List[Path] = []
    for path in candidate_paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logging.error(
                "Failed to load transcript from %s; set skip_invalid=True to continue past corrupt files.",
                path,
                exc_info=exc,
            )
            if skip_invalid:
                logging.info("Skipping invalid transcript: %s", path)
                continue
            raise
        paths.append(path)
        rows_before = len(rows)
        top_level_keys = sorted(data.keys()) if isinstance(data, dict) else []

        entries_meta = list(_iter_entries(data))

        embed_sim_values: List[float] = []
        for entry_meta in entries_meta:
            # entries_meta tuples may include annotation metadata only; avoid assuming
            # a fixed arity and extract the entry dict defensively.
            entry = entry_meta[0]
            embed_sim_value = coerce_numeric(entry.get("embed_sim"))
            if embed_sim_value is None or (
                isinstance(embed_sim_value, float) and np.isnan(embed_sim_value)
            ):
                continue
            if embed_sim_value == 0.0:
                continue
            embed_sim_values.append(float(embed_sim_value))
        embed_sim_document_mean = (
            float(np.mean(embed_sim_values)) if embed_sim_values else None
        )

        for idx, (entry, ann_meta) in enumerate(entries_meta):
            base_hint = None
            if ann_meta:
                base_hint = ann_meta.get("base_file") or ann_meta.get("file_base")
            entry_base_hint = entry.get("source_file") or entry.get("base_file")
            file_base = normalize_file_base(
                base_hint or entry_base_hint or path.name
            )

            entry_index = determine_entry_index(entry, ann_meta, idx)
            features = {feat: entry.get(feat) for feat in feature_names}

            constructiveness_scores = entry.get("constructiveness_scores")
            if isinstance(constructiveness_scores, dict):
                for label, score in constructiveness_scores.items():
                    if minutes and str(label) == "constructive_neutral":
                        continue
                    feature_name = constructiveness_feature_name(label)
                    numeric_score = coerce_numeric(score)
                    if numeric_score is None or (
                        isinstance(numeric_score, float) and np.isnan(numeric_score)
                    ):
                        continue
                    register_constructiveness_feature(feature_name, feature_names)
                    features[feature_name] = numeric_score

            if include_base_constructiveness and features.get("constructiveness_score") is None:
                features["constructiveness_score"] = entry.get("constructiveness_score")

            expertise_sources: List[Dict[str, Any]] = []
            dict_expertise = entry.get("dict_expertise")
            if isinstance(dict_expertise, dict):
                expertise_sources.append(dict_expertise)

            # Collect any other embedded expertise dictionaries defensively.
            for key, value in entry.items():
                if key == "dict_expertise":
                    continue
                if "expertise" in str(key).lower() and isinstance(value, dict):
                    expertise_sources.append(value)

            if ann_meta and isinstance(ann_meta, dict):
                for key, value in ann_meta.items():
                    if "expertise" in str(key).lower() and isinstance(value, dict):
                        expertise_sources.append(value)

            if expertise_sources:
                for feat in FEATURE_COLUMNS.get("expertise", []):
                    if features.get(feat) is not None:
                        continue
                    for src in expertise_sources:
                        try:
                            candidate = src.get(feat)
                        except AttributeError:
                            candidate = None
                        if candidate is not None:
                            features[feat] = candidate
                            break

            content_value = entry.get("content")
            if not isinstance(content_value, str):
                content_value = entry.get("minute") or ""

            features = normalize_feature_values(
                features,
                content_value,
                entry_index,
                embed_sim_document_mean=embed_sim_document_mean,
            )
            row = {
                "content": content_value,
                "file_base": file_base,
                "source_file": path.name,
                "entry_index": entry_index,
                "row_idx": len(rows),
                **features,
            }
            for construct in LABEL_SETS:
                gt_value = resolve_label_value(construct, entry, ann_meta)
                row[f"{construct}_raw"] = gt_value
                row[f"{construct}_gt_label"] = map_label(construct, gt_value)
                row[f"{construct}_gt"] = encode_label(construct, gt_value)
            rows.append(row)

        new_rows = len(rows) - rows_before
        if new_rows == 0:
            logging.warning(
                "No transcript rows extracted from %s; top-level keys present: %s",
                path.name,
                top_level_keys,
            )
    logging.info("Loaded %d transcript rows", len(rows))
    return rows, paths


def determine_entry_index(
    entry_obj: Dict[str, Any], ann_meta: Optional[Dict[str, Any]], fallback_idx: int
) -> Any:
    """Compute a stable entry index used for alignment and persistence."""

    for key in (
        "insert_index",
        "entry_index",
        "entry_idx",
        "index",
        "minute_index",
    ):
        if entry_obj.get(key) is not None:
            return entry_obj.get(key)

    for key in ("insert_index", "entry_index", "entry_idx", "index", "minute_index"):
        if ann_meta and ann_meta.get(key) is not None:
            return ann_meta.get(key)
    return fallback_idx


def iter_entry_references(
    data: Dict[str, Any],
) -> Iterable[Tuple[Dict[str, Any], Optional[Dict[str, Any]], int]]:
    """Yield mutable entry references from transcript or annotation payloads."""

    idx_counter = 0

    if "annotations" in data:
        for ann in data.get("annotations", []) or []:
            minute_entries = ann.get("minute_entries")
            if minute_entries is None and ann.get("minute_entry") is not None:
                minute_entries = [ann.get("minute_entry")]

            if minute_entries:
                for minute_entry in minute_entries:
                    if isinstance(minute_entry, dict):
                        if minute_entry.get("is_annotated") is False:
                            continue
                        yield minute_entry, ann, idx_counter
                        idx_counter += 1
                continue

            if "entries" in ann:
                for nested in ann.get("entries", []) or []:
                    if isinstance(nested, dict) and nested.get("is_annotated") is False:
                        continue

                    entry_obj = nested.get("entry") if isinstance(nested, dict) else None
                    if isinstance(entry_obj, dict):
                        yield entry_obj, ann, idx_counter
                        idx_counter += 1
            elif isinstance(ann.get("entry"), dict):
                yield ann.get("entry"), ann, idx_counter
                idx_counter += 1
        return

    transcript = (
        data.get("transcript")
        or data.get("entries")
        or data.get("minutes")
        or []
    )
    for idx, entry in enumerate(transcript):
        if isinstance(entry, dict):
            yield entry, None, idx


def coerce_features_for_construct(
    construct: str, X_raw: pd.DataFrame, allow_fallback: bool = True
) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """Normalize feature frame to numeric values for model consumption."""

    removed_columns: List[str] = []
    processed: Dict[str, pd.Series] = {}

    for col in X_raw.columns:
        series = X_raw[col]
        working = series
        removal_reason = ""

        if series.dtype == object:
            coerced = pd.to_numeric(series, errors="coerce")
            if coerced.isna().all():
                surrogate = None
                if col == "speaker_words":
                    surrogate = series.apply(
                        lambda v: len(v)
                        if isinstance(v, (list, tuple))
                        else (len(v.split()) if isinstance(v, str) and v.strip() else np.nan)
                    )
                    coerced = pd.to_numeric(surrogate, errors="coerce")
                    removal_reason = (
                        "non-numeric object; derived length from speaker_words values"
                    )
                elif col == "length_chars":
                    surrogate = series.apply(
                        lambda v: len(v) if isinstance(v, str) else np.nan
                    )
                    coerced = pd.to_numeric(surrogate, errors="coerce")
                    removal_reason = (
                        "non-numeric object; derived length from string length_chars values"
                    )
                if coerced.isna().all():
                    removal_reason = removal_reason or "non-numeric object column"
                    removed_columns.append(f"{col} ({removal_reason})")
                    continue
                working = coerced
            else:
                working = coerced

        if working.isna().all():
            removal_reason = removal_reason or "all values missing after coercion"
            removed_columns.append(f"{col} ({removal_reason})")
            continue

        processed[col] = working

    if not processed:
        if allow_fallback and X_raw.notna().any().any():
            fallback = X_raw.applymap(lambda v: 1.0 if pd.notna(v) else 0.0).sum(axis=1)
            processed = {"fallback_feature_count": fallback}
            logging.warning(
                "Construct %s: all feature columns removed (%s); using fallback feature presence counts",
                construct,
                "; ".join(removed_columns) if removed_columns else "no columns kept",
            )
        elif allow_fallback:
            logging.warning(
                "Construct %s: no usable feature data available; removed columns: %s",
                construct,
                "; ".join(removed_columns) if removed_columns else "(none)",
            )
            return None, removed_columns

    if removed_columns:
        logging.warning(
            "Construct %s: dropped non-numeric or empty columns after coercion: %s",
            construct,
            "; ".join(removed_columns),
        )

    return pd.DataFrame(processed, index=X_raw.index), removed_columns


def small_model_predict(
    construct: str, y_labels: pd.Series, X: pd.DataFrame, use_logit: bool = False
) -> Tuple[
    Optional[pd.Series],
    Optional[float],
    Optional[str],
    Optional[Any],
    Optional[LabelEncoder],
    Optional[pd.Index],
    Optional[pd.Series],
]:
    label_series = y_labels.dropna()
    if label_series.empty:
        return None, None, None, None, None, None, None

    X_raw = X.drop(columns=["gt_label"], errors="ignore").copy()
    X_processed, _ = coerce_features_for_construct(construct, X_raw)
    if X_processed is None:
        return None, None, None, None, None, None, None

    feature_means = X_processed.loc[label_series.index].mean().fillna(0.0)
    X_train = X_processed.loc[label_series.index].fillna(feature_means)
    if X_train.empty:
        logging.warning(
            "Construct %s: no training rows available after processing features", construct
        )
        return None, None, None, None, None, None, None

    if label_series.nunique() < 2:
        logging.warning(
            "Construct %s: not enough label variety to compute κ", construct
        )
        return None, None, None, None, None, None, None

    construct_weights = FEATURE_WEIGHTS.get(construct, {})
    feature_weights = np.array(
        [construct_weights.get(col, 1.0) for col in X_train.columns], dtype=float
    )

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(label_series)

    if use_logit:
        model = LogisticRegression(
            max_iter=1000,
            multi_class="auto",
            class_weight="balanced",
        )
        model.fit(X_train, y_encoded)
    else:
        model = XGBClassifier(
            n_estimators=300,          # big upper bound
            learning_rate=0.05,       # smaller step size
            max_depth=3,
            min_child_weight=5,       # see below
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
            tree_method="hist",
            feature_weights=feature_weights,
            reg_lambda=2.0,           # L2
            reg_alpha=0.1,            # L1
        )

        model.fit(X_train, y_encoded, eval_set=[(X_train, y_encoded)], verbose=False)

    encoded_preds = model.predict(X_train)
    pred_labels = pd.Series(
        encoder.inverse_transform(encoded_preds), index=label_series.index
    )

    mapping = ORDER_MAP[construct]
    y_true_codes = label_series.map(mapping)
    y_pred_codes = pred_labels.map(mapping)
    kappa = cohen_kappa_score(y_true_codes, y_pred_codes)

    summary_lines = [
        "Small XGBoost classifier" if not use_logit else "Multinomial logistic regression",
        f"  Classes: {list(encoder.classes_)}",
        f"  Features used: {list(X_train.columns)}",
    ]
    if not use_logit:
        feature_importance = model.feature_importances_
        if feature_importance.size:
            importance_pairs = sorted(
                zip(X_train.columns, feature_importance), key=lambda p: p[1], reverse=True
            )
            top_pairs = importance_pairs[: min(5, len(importance_pairs))]
            formatted = ", ".join(f"{name}={weight:.3f}" for name, weight in top_pairs)
            summary_lines.append(f"  Top feature importance: {formatted}")

    return (
        pred_labels,
        kappa,
        "\n".join(summary_lines),
        model,
        encoder,
        X_train.columns,
        feature_means,
    )


def plot_feature_histograms(
    construct: str,
    label_series: pd.Series,
    feature_frame: pd.DataFrame,
    features_used: Iterable[str],
    output_dir: Path,
) -> None:
    """Generate overlaid histograms by label for each feature used by a construct."""

    if label_series.empty:
        return

    output_dir = output_dir / construct
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = sorted(label_series.dropna().unique())
    aligned_labels = label_series.reindex(feature_frame.index)
    available_mask = aligned_labels.notna()
    if not available_mask.any():
        return

    for feature in features_used:
        if feature not in feature_frame.columns:
            continue

        combined_values = feature_frame.loc[available_mask, feature].dropna()
        if combined_values.empty:
            continue

        bins = np.histogram_bin_edges(combined_values, bins=30)
        has_values = False

        plt.figure(figsize=(8, 6))
        for label in labels:
            mask = (aligned_labels == label).fillna(False)
            if not mask.any():
                continue
            series = feature_frame.loc[mask, feature].dropna()
            if series.empty:
                continue
            has_values = True
            weights = np.full(len(series), 200.0 / len(series))
            plt.hist(series, bins=bins, alpha=0.4, label=str(label), weights=weights)

        if not has_values:
            plt.close()
            continue

        plt.title(f"{construct}: {feature} by label")
        plt.xlabel(feature)
        plt.ylabel("Count")
        plt.legend()
        plt.tight_layout()

        output_path = output_dir / f"{feature}.png"
        plt.savefig(output_path)
        plt.close()



def construct_confusion_matrix(
    construct: str, true_labels: pd.Series, pred_labels: pd.Series
) -> Optional[Dict[str, Any]]:
    if true_labels is None or pred_labels is None:
        return None

    mask = true_labels.notna() & pred_labels.notna()
    if not mask.any():
        return None

    labels = LABEL_SETS[construct]
    matrix = confusion_matrix(
        true_labels[mask], pred_labels[mask], labels=labels, normalize=None
    )
    return {"labels": labels, "matrix": matrix.tolist()}


def format_confusion_lines(conf: Optional[Dict[str, Any]]) -> List[str]:
    if conf is None:
        return ["    (no data)"]

    labels = conf.get("labels", [])
    matrix = conf.get("matrix", [])
    if not labels or not matrix:
        return ["    (no data)"]

    matrix_arr = np.asarray(matrix)

    lines: List[str] = []
    for pred_idx, pred_label in enumerate(labels):
        true_counts = {
            true_label: int(matrix_arr[true_idx, pred_idx])
            for true_idx, true_label in enumerate(labels)
            if matrix_arr[true_idx, pred_idx] != 0
        }
        counts_display = ", ".join(
            f"{true_label}: {count}" for true_label, count in true_counts.items()
        )
        counts_display = counts_display or "(no true labels)"
        lines.append(f"    {pred_label}: {{{counts_display}}}")

    return lines


def save_confusion_matrix_json(
    construct: str,
    conf: Optional[Dict[str, Any]],
    output_dir: Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist a confusion matrix payload to ``output_dir`` as JSON."""

    output_dir.mkdir(parents=True, exist_ok=True)

    labels = (conf or {}).get("labels", [])
    matrix = (conf or {}).get("matrix", [])

    by_prediction: Dict[str, Dict[str, int]] = {}
    if labels and matrix:
        matrix_arr = np.asarray(matrix)
        if matrix_arr.shape == (len(labels), len(labels)):
            for pred_idx, pred_label in enumerate(labels):
                true_counts = {
                    true_label: int(matrix_arr[true_idx, pred_idx])
                    for true_idx, true_label in enumerate(labels)
                    if matrix_arr[true_idx, pred_idx] != 0
                }
                by_prediction[pred_label] = true_counts

    payload: Dict[str, Any] = {
        "construct": construct,
        "confusion": {
            "labels": labels,
            "matrix": matrix,
            "by_prediction": by_prediction,
        },
    }
    if metadata:
        payload.update(metadata)

    output_path = output_dir / f"{construct}_confusion.json"
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logging.info("Wrote %s confusion matrix JSON to %s", construct, output_path)
    return output_path


def save_model_artifacts(
    construct: str,
    model: Any,
    encoder: LabelEncoder,
    features_used: Iterable[str],
    feature_fill_values: Optional[pd.Series],
    output_dir: Path,
    minutes_mode: bool,
    training_mode: bool,
    model_type: str,
    use_document_percentiles: bool,
) -> Path:
    """Persist the trained model, label encoder, and feature metadata."""

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "construct": construct,
        "model": model,
        "label_encoder": encoder,
        "feature_columns": list(features_used),
        "feature_fill_values": feature_fill_values.to_dict() if feature_fill_values is not None else None,
        "minutes_mode": minutes_mode,
        "training_mode": training_mode,
        "model_type": model_type,
        "use_document_percentiles": use_document_percentiles,
    }
    output_path = output_dir / f"{construct}_model.joblib"
    joblib.dump(artifact, output_path)
    logging.info("Saved %s model artifacts to %s", construct, output_path)
    return output_path


def evaluate_construct(
    construct: str,
    rows: List[Dict[str, Any]],
    model_output_dir: Optional[Path],
    minutes_mode: bool,
    training_mode: bool,
    use_logit: bool,
    histogram_output_dir: Optional[Path],
    use_document_percentiles: bool,
) -> Dict[str, Any]:
    feature_cols = FEATURE_COLUMNS[construct]
    records: List[Dict[str, Any]] = []
    source_files = set()

    for row in rows:
        gt_label = row.get(f"{construct}_gt_label")
        record = {"gt_label": gt_label, "row_idx": row.get("row_idx")}
        for feat in feature_cols:
            record[feat] = row.get(feat)
        records.append(record)
        source_file = row.get("source_file") or row.get("file_base")
        if source_file:
            source_files.add(str(source_file))

    df_all = pd.DataFrame(records)
    if not df_all.empty and "row_idx" in df_all:
        df_all = df_all.set_index("row_idx")
    df_labeled = df_all[df_all["gt_label"].notna()] if not df_all.empty else pd.DataFrame()

    result: Dict[str, Any] = {"construct": construct, "n": len(df_labeled)}
    result["use_document_percentiles"] = use_document_percentiles
    if source_files:
        result["source_files"] = sorted(source_files)

    if df_labeled.empty:
        raw_values = [row.get(f"{construct}_raw") for row in rows]
        non_null_raw = [val for val in raw_values if val is not None]
        unique_raw = sorted({str(val) for val in non_null_raw})
        example_values = non_null_raw[:5]
        logging.warning(
            "No labeled data for construct %s; raw labels present for %d/%d rows. "
            "Examples: %s. Unique raw values: %s",
            construct,
            len(non_null_raw),
            len(raw_values),
            example_values,
            unique_raw,
        )
        return result

    preds, kappa, summary, model, encoder, features_used, feature_means = small_model_predict(
        construct, df_labeled["gt_label"], df_labeled, use_logit=use_logit
    )
    if preds is None:
        logging.warning(
            "Construct %s: NLP evaluation could not run due to insufficient usable features",
            construct,
        )
    elif model_output_dir:
        save_model_artifacts(
            construct,
            model,
            encoder,
            features_used,
            feature_means,
            model_output_dir,
            minutes_mode,
            training_mode,
            "logit" if use_logit else "xgb",
            use_document_percentiles=use_document_percentiles,
        )
    result["kappa_nlp"] = kappa
    result["nlp_summary"] = summary
    result["confusion_nlp"] = construct_confusion_matrix(
        construct, df_labeled["gt_label"], preds
    )

    all_pred_labels: Optional[pd.Series] = None
    X_all_processed: Optional[pd.DataFrame] = None
    if (
        encoder is not None
        and model is not None
        and features_used is not None
        and not df_all.empty
    ):
        X_all_raw = df_all.drop(columns=["gt_label"], errors="ignore")
        X_all_processed, _ = coerce_features_for_construct(construct, X_all_raw)
        if X_all_processed is not None:
            X_all_processed = X_all_processed.reindex(columns=features_used)
            if feature_means is not None:
                X_all_processed = X_all_processed.fillna(feature_means)
            X_all_processed = X_all_processed.fillna(0.0)
            encoded_preds = model.predict(X_all_processed)
            all_pred_labels = pd.Series(
                encoder.inverse_transform(encoded_preds), index=X_all_processed.index
            )

    result["pred_labels_all"] = all_pred_labels

    if histogram_output_dir and features_used is not None:
        feature_frame = X_all_processed
        if feature_frame is None:
            X_all_raw = df_all.drop(columns=["gt_label"], errors="ignore")
            feature_frame, _ = coerce_features_for_construct(
                construct, X_all_raw, allow_fallback=False
            )
        if feature_frame is not None:
            plot_feature_histograms(
                construct,
                df_labeled["gt_label"],
                feature_frame,
                features_used,
                histogram_output_dir,
            )
    return result


def build_prediction_lookup(
    rows: List[Dict[str, Any]], preds_by_construct: Dict[str, Optional[pd.Series]]
) -> Dict[Tuple[str, int], Dict[str, str]]:
    """Combine per-construct Series into (file_base, entry_index) lookups."""

    lookup: Dict[Tuple[str, int], Dict[str, str]] = {}
    for construct, series in preds_by_construct.items():
        if series is None:
            continue
        for row_idx, label in series.items():
            if label is None or (isinstance(label, float) and pd.isna(label)):
                continue
            try:
                row = rows[int(row_idx)]
            except Exception:
                continue
            file_base = normalize_file_base(row.get("file_base"))
            entry_index = row.get("entry_index")
            if file_base is None or entry_index is None:
                continue
            try:
                entry_idx_int = int(entry_index)
            except Exception:
                continue
            per_entry = lookup.setdefault((file_base, entry_idx_int), {})
            per_entry[construct] = label
    return lookup


def apply_predictions_to_files(
    pred_lookup: Dict[Tuple[str, int], Dict[str, str]], paths: List[Path]
) -> None:
    """Write ``pred_<construct>`` fields back onto transcript JSONs."""

    for path in paths:
        if path.suffix != ".json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        file_base = normalize_file_base(path.name)
        updated = False

        for entry, ann_meta, idx in iter_entry_references(data):
            base_hint = ann_meta.get("base_file") if ann_meta else None
            entry_file_base = normalize_file_base(base_hint or file_base)
            entry_idx = determine_entry_index(entry, ann_meta, idx)
            try:
                entry_idx_int = int(entry_idx)
            except Exception:
                continue
            preds = pred_lookup.get((entry_file_base, entry_idx_int))
            if not preds:
                continue
            for construct, label in preds.items():
                entry[f"pred_{construct}"] = label
                updated = True

        if updated:
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            logging.info("Wrote predictions back to %s", path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run minimal inference and write predictions back to transcripts."
    )
    minutes_group = parser.add_mutually_exclusive_group()
    minutes_group.add_argument(
        "--minutes",
        action="store_true",
        help="Limit processing to minutes-style transcripts when available.",
    )
    minutes_group.add_argument(
        "--all",
        action="store_true",
        help=(
            "Process both minutes and transcript JSONs together using the default"
            " (non-minutes) models."
        ),
    )
    parser.add_argument(
        "--training",
        action="store_true",
        help="Process training annotation files (paired with --minutes if desired).",
    )
    parser.add_argument(
        "--skip-invalid-transcripts",
        action="store_true",
        help=(
            "Continue past transcript files that cannot be read or parsed instead of raising an error."
        ),
    )
    parser.add_argument(
        "--logit",
        action="store_true",
        help="Train and evaluate multinomial logistic regression models instead of XGBoost.",
    )
    parser.add_argument(
        "--norm",
        action="store_true",
        help=(
            "Normalize selected features to within-document percentiles before training/prediction "
            "to reduce sensitivity to raw magnitude differences."
        ),
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate feature histograms for each construct.",
    )
    parser.add_argument(
        "--confusion-output-dir",
        type=Path,
        default=Path("confusion_matrices"),
        help="Directory for per-construct confusion matrix JSON outputs.",
    )
    parser.add_argument(
        "--histogram-output-dir",
        type=Path,
        default=Path("feature_histograms"),
        help="Directory for per-construct feature histograms (requires --plot).",
    )
    parser.add_argument(
        "--model-output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for trained construct-level models (joblib). Defaults to"
            " trained_models or trained_models_logit when --logit is set."
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
    )

    model_output_dir = args.model_output_dir
    if model_output_dir is None:
        model_output_dir = DEFAULT_MODEL_DIR_LOGIT if args.logit else DEFAULT_MODEL_DIR

    minutes_mode = args.minutes and not args.all
    remove_constructiveness_base_feature_for_minutes(minutes_mode)

    sentiment_path = sentiment_model_path(minutes_mode)
    logging.info("Sentiment XGBoost model path: %s", sentiment_path)

    if not PREDICTED_TRANSCRIPTS_DIR.exists():
        raise FileNotFoundError(
            "Augmented transcripts directory not found. Run embedding/prediction scripts first."
        )

    transcript_rows, transcript_paths = load_transcripts(
        PREDICTED_TRANSCRIPTS_DIR,
        minutes=minutes_mode,
        training=args.training,
        skip_invalid=args.skip_invalid_transcripts,
    )
    if args.norm:
        transcript_rows = apply_document_percentiles(
            transcript_rows, DOCUMENT_PERCENTILE_FEATURES
        )
    logging.info("Evaluating constructs with NLP-only models")

    preds_by_construct: Dict[str, Optional[pd.Series]] = {}
    print("=== Minimal construct-level evaluation (NLP-only) ===")
    print(f"Sentiment model path: {sentiment_path}")
    print(f"Model type: {'logit' if args.logit else 'xgb'}")
    print(f"Document percentile normalization: {args.norm}")
    for construct in LABEL_SETS:
        res = evaluate_construct(
            construct,
            transcript_rows,
            model_output_dir=model_output_dir,
            minutes_mode=minutes_mode,
            training_mode=args.training,
            use_logit=args.logit,
            histogram_output_dir=args.histogram_output_dir if args.plot else None,
            use_document_percentiles=args.norm,
        )
        preds_by_construct[construct] = res.get("pred_labels_all")
        print(f"\nConstruct: {construct}")
        print(f"  Labeled examples: {res.get('n', 0)}")
        if res.get("source_files"):
            files = ", ".join(res["source_files"])
            print(f"  Source files: {files}")
        print(f"  κ (NLP):   {res.get('kappa_nlp')}")
        print("  Confusion (NLP):")
        print("\n".join(format_confusion_lines(res.get("confusion_nlp"))))
        summary = res.get("nlp_summary")
        if summary:
            print(summary)

        save_confusion_matrix_json(
            construct,
            res.get("confusion_nlp"),
            args.confusion_output_dir,
            metadata={
                "kappa_nlp": res.get("kappa_nlp"),
                "labeled_examples": res.get("n"),
                "source_files": res.get("source_files"),
                "minutes_mode": minutes_mode,
                "training_mode": args.training,
                "sentiment_model_path": str(sentiment_path),
                "model_type": "logit" if args.logit else "xgb",
                "use_document_percentiles": args.norm,
            },
        )

    pred_lookup = build_prediction_lookup(transcript_rows, preds_by_construct)
    if pred_lookup:
        apply_predictions_to_files(pred_lookup, transcript_paths)


if __name__ == "__main__":
    main()
