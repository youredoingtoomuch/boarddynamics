#!/usr/bin/env python3
"""
Unified evaluation script that aligns board_eval LLM predictions with
transcript ground truth, recreates the lightweight NLP baselines from the
per-construct test scripts, and reports Cohen's kappa for three systems:

* Raw LLM predictions from ``board_eval_predictions.jsonl``
* NLP-only predictors (feature-based ordered logits mirroring the test scripts)
* Hybrid predictors that combine the LLM label and NLP features

The script is intentionally defensive: if certain features or files are
missing, it will fall back to simpler heuristics while still providing the
agreement metrics for any construct that has data.
"""
from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# Paths
BOARD_PRED_PATH = Path("board_eval_predictions.jsonl")
RAW_TRANSCRIPTS_DIR = Path("generated_transcripts")
PREDICTED_TRANSCRIPTS_DIR = Path("generated_transcripts_with_predictions")

# Allowed labels per construct (mirrors testboard.py)
LABEL_SETS: Dict[str, List[str]] = {
    "redundancy": ["topic_novel", "perspective_novel", "incremental", "redundant"],
    "focus": ["on_topic", "sidetracked", "tangent", "callback"],
    "importance": ["ignored", "medium", "high"],
    "response_valence_triggered": ["unpopular", "mixed_response", "neutral", "popular"],
    "expertise": ["mistake", "vague", "reasonable", "incisive", "domain_expert"],
}

# Ordinal encoding used across the repo's test scripts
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

# Feature configurations that mirror the individual test scripts
FEATURE_COLUMNS: Dict[str, List[str]] = {
    "redundancy": [
        "embed_sim",
        "has_new_clusters",
        "variety",
        "uniqueness",
        "topic_novelty",
        "length_chars",
    ],
    "focus": [
        "focus_score",
        "variety",
        "uniqueness",
        "topic_novelty",
        "length_chars",
    ],
    "importance": [
        "importance_score",
        "variety",
        "uniqueness",
        "topic_novelty",
        "length_chars",
    ],
    "response_valence_triggered": ["weighted_future_sentiment"],
    "expertise": [
        "dbpedia_coverage",
        "dbpedia_coverage_strict",
        "variety",
        "uniqueness",
        "length_chars",
    ],
}

logger = logging.getLogger(__name__)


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

    if isinstance(value, dict) and "value" in value:
        return coerce_numeric(value.get("value"))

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


def normalize_feature_values(
    features: Dict[str, Any], content: str, entry_index: Any
) -> Dict[str, Any]:
    """Fill common feature columns with numeric fallbacks."""

    normalized = dict(features)

    length_chars = coerce_numeric(normalized.get("length_chars"))
    if length_chars is None and isinstance(content, str):
        length_chars = len(content)
    normalized["length_chars"] = length_chars

    insert_index = coerce_numeric(normalized.get("insert_index"))
    if insert_index is None:
        insert_index = coerce_numeric(entry_index)
    normalized["insert_index"] = insert_index

    speaker_words = normalized.get("speaker_words")
    speaker_words_numeric = coerce_numeric(speaker_words)
    if speaker_words_numeric is None:
        if isinstance(speaker_words, (list, tuple)):
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Token count falling back to iterable length for %r", speaker_words
                )
            speaker_words_numeric = len(speaker_words)
        elif isinstance(speaker_words, str):
            words = speaker_words.strip().split()
            if not words and logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Token count falling back to empty string length for %r", speaker_words
                )
            speaker_words_numeric = len(words) if words else None
        elif logger.isEnabledFor(logging.DEBUG):
            logger.debug("Token count missing; received %r", speaker_words)
    normalized["speaker_words"] = speaker_words_numeric

    for coverage_key in ("dbpedia_coverage", "dbpedia_coverage_strict"):
        coverage_val = coerce_numeric(normalized.get(coverage_key))
        if coverage_val is None and logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Coverage coercion failed for %s: %r", coverage_key, normalized.get(coverage_key)
            )
        normalized[coverage_key] = coverage_val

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


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace for fuzzy matching."""
    return " ".join(text.lower().split()) if text else ""


def map_label(construct: str, value: Any) -> Optional[str]:
    """Normalize a label/value to one of the canonical labels for a construct."""
    if value is None:
        return None

    allowed = LABEL_SETS[construct]
    lower_allowed = {lbl.lower(): lbl for lbl in allowed}

    # Already a canonical string
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in lower_allowed:
            return lower_allowed[norm]

    # Numeric to ordinal bin
    try:
        num = float(value)
        # Map to ordinal position: lowest -> first label, highest -> last label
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
        pass

    return None


def encode_label(construct: str, value: Any) -> Optional[int]:
    label = map_label(construct, value)
    if label is None:
        return None
    return ORDER_MAP[construct][label]


def normalize_file_base(filename: str) -> str:
    """Return the portion of a filename before the first period."""
    if not filename:
        return ""
    name = Path(filename).name
    return name.split(".", 1)[0]


def extract_content_from_instruction(instruction: str) -> str:
    """Attempt to pull the passage text from a model instruction prompt."""
    if not instruction:
        return ""
    # Look for the longest quoted span
    quoted = re.findall(r"['\"]([^'\"]{20,})['\"]", instruction)
    if quoted:
        return max(quoted, key=len)
    # Fallback to text after colon
    parts = instruction.split(":", 1)
    return parts[1].strip() if len(parts) == 2 else instruction


def load_board_predictions(path: Path) -> List[Dict[str, Any]]:
    preds: List[Dict[str, Any]] = []
    if not path.exists():
        raise FileNotFoundError(
            f"Board prediction file not found: {path}. Run testboard.py first."
        )

    logging.info("Loading board predictions from %s", path)

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            construct = obj.get("construct")
            if construct not in LABEL_SETS:
                logging.debug(
                    "Skipping prediction with unknown construct %s", construct
                )
                continue
            pred_label = obj.get("pred_label") or obj.get("raw_output")
            mapped = map_label(construct, pred_label)
            if mapped is None:
                # Try to extract from raw output text
                raw = str(pred_label or "")
                raw_lower = raw.lower()
                for lbl in LABEL_SETS[construct]:
                    if lbl in raw_lower:
                        mapped = lbl
                        break
                if mapped is None:
                    logging.debug(
                        "Could not map prediction label %s for construct %s", raw, construct
                    )
            preds.append(
                {
                    "construct": construct,
                    "pred_label": mapped,
                    "instruction": obj.get("instruction", ""),
                    "file_base": normalize_file_base(obj.get("file", "")),
                    "entry_index": obj.get("entry_index"),
                    "content_hint": extract_content_from_instruction(
                        obj.get("instruction", "")
                    ),
                }
            )
    logging.info("Loaded %d prediction records", len(preds))
    return preds


def load_transcripts(dir_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    logging.info("Loading transcripts from %s", dir_path)
    feature_names = {f for feats in FEATURE_COLUMNS.values() for f in feats}
    for path in sorted(dir_path.glob("*.json")):
        logging.info("Processing transcript file: %s", path)
        data = json.loads(path.read_text(encoding="utf-8"))
        file_base = normalize_file_base(path.name)
        for idx, entry in enumerate(data.get("transcript", [])):
            content = entry.get("content", "")
            entry_index = entry.get("entry_index", idx)

            dict_expertise = entry.get("dict_expertise") or {}
            dbpedia_coverage = dict_expertise.get("dbpedia_coverage")
            expertise_gt_override = dict_expertise.get("expertise_gt")

            features = {feat: entry.get(feat) for feat in feature_names}
            if "dbpedia_coverage" in features and features["dbpedia_coverage"] is None:
                features["dbpedia_coverage"] = dbpedia_coverage
            if "dbpedia_coverage_strict" in features and features[
                "dbpedia_coverage_strict"
            ] is None:
                features["dbpedia_coverage_strict"] = dict_expertise.get(
                    "dbpedia_coverage_strict"
                )
            features = normalize_feature_values(features, content, entry_index)
            row = {
                "content": content,
                "source_path": path,
                "file_base": file_base,
                "entry_index": entry_index,
                **features,
            }
            for construct in LABEL_SETS:
                gt_value = entry.get(construct)
                if construct == "expertise" and expertise_gt_override is not None:
                    gt_value = expertise_gt_override

                row[f"{construct}_gt_label"] = map_label(construct, gt_value)
                row[f"{construct}_gt"] = encode_label(construct, gt_value)
            rows.append(row)
    logging.info("Loaded %d transcript rows", len(rows))
    return rows


def best_match(content: str, candidates: Iterable[Tuple[str, str]]) -> Optional[str]:
    norm = normalize_text(content)
    best_score = 0.0
    best = None
    for cand, cand_norm in candidates:
        score = SequenceMatcher(None, norm, cand_norm).ratio()
        if score > best_score:
            best_score = score
            best = cand
    return best if best_score >= 0.6 else None


def align_predictions(
    transcript_rows: List[Dict[str, Any]], preds: List[Dict[str, Any]]
) -> Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]]:
    """Return construct -> list of (transcript_row, prediction_record)."""
    content_index = {row["content"]: row for row in transcript_rows}
    file_entry_index = {}
    for row in transcript_rows:
        base = row.get("file_base")
        idx = row.get("entry_index")
        if base and idx is not None:
            try:
                file_entry_index[(base, int(idx))] = row
            except Exception:
                continue
    normalized_contents = [
        (content, normalize_text(content)) for content in content_index.keys()
    ]
    normalized_lookup = {norm: content for content, norm in normalized_contents}

    # Prepare fast sequential fallback pools per construct to avoid O(n^2) scans
    available_by_construct: Dict[str, List[Dict[str, Any]]] = {}
    available_idx: Dict[str, int] = {}
    for construct in LABEL_SETS:
        available = [
            r
            for r in transcript_rows
            if r.get(f"{construct}_gt") is not None
        ]
        available_by_construct[construct] = available
        available_idx[construct] = 0

    construct_matches: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {
        c: [] for c in LABEL_SETS
    }

    logging.info("Aligning %d predictions with %d transcript rows", len(preds), len(transcript_rows))

    for pred in preds:
        construct = pred["construct"]
        hint = pred.get("content_hint", "")

        match_content = None
        match_row = None

        file_base = normalize_file_base(pred.get("file_base", "") or pred.get("file", ""))
        entry_idx = pred.get("entry_index")
        if file_base and entry_idx is not None:
            try:
                match_row = file_entry_index.get((file_base, int(entry_idx)))
            except Exception:
                match_row = None

        if match_row is None and hint:
            # Prefer exact string match before fuzzy similarity
            if hint in content_index:
                match_content = hint
            else:
                norm_hint = normalize_text(hint)
                match_content = normalized_lookup.get(norm_hint)

            if match_content is None:
                match_content = best_match(hint, normalized_contents)

        if match_row is None:
            if not match_content:
                # Fall back to sequential pairing (stateful pointer per construct)
                pool = available_by_construct[construct]
                idx = available_idx[construct]
                match_row = pool[idx] if idx < len(pool) else None
                if match_row is not None:
                    available_idx[construct] = idx + 1
            else:
                match_row = content_index.get(match_content)

        if match_row is None:
            logging.debug(
                "No transcript match found for construct %s with hint %s", construct, hint
            )
            continue
        construct_matches[construct].append((match_row, pred))

    for construct, pairs in construct_matches.items():
        logging.info("Aligned %d predictions for construct %s", len(pairs), construct)

    return construct_matches


def build_cross_construct_pred_lookup(
    matched: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]]
) -> Dict[Tuple[str, int], Dict[str, Optional[str]]]:
    """Return (file_base, entry_index) -> {construct: pred_label} lookup."""

    lookup: Dict[Tuple[str, int], Dict[str, Optional[str]]] = {}
    for construct, pairs in matched.items():
        for row, pred in pairs:
            file_base = row.get("file_base")
            entry_index = row.get("entry_index")
            if file_base is None or entry_index is None:
                continue
            try:
                key = (file_base, int(entry_index))
            except Exception:
                continue
            row_preds = lookup.setdefault(key, {})
            row_preds[construct] = pred.get("pred_label")
    return lookup


def save_transcripts_with_predictions(
    matched: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]],
    transcripts_dir: Path,
    output_dir: Path,
) -> None:
    """Write augmented transcript files that include model predictions.

    A new directory mirroring the input file names is created, with each transcript
    entry gaining ``<construct>_pred`` fields when a prediction is available.
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    # Build lookup of (file_base, entry_index, construct) -> predicted label
    pred_lookup: Dict[Tuple[str, int, str], Optional[str]] = {}
    for construct, pairs in matched.items():
        for row, pred in pairs:
            file_base = row.get("file_base")
            entry_index = row.get("entry_index")
            if file_base is None or entry_index is None:
                continue
            try:
                key = (file_base, int(entry_index), construct)
            except Exception:
                continue
            pred_lookup[key] = pred.get("pred_label")

    for path in sorted(transcripts_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        file_base = normalize_file_base(path.name)
        transcript = data.get("transcript", [])
        for idx, entry in enumerate(transcript):
            entry_idx = entry.get("entry_index", idx)
            for construct in LABEL_SETS:
                key = (file_base, int(entry_idx), construct)
                if key in pred_lookup:
                    entry[f"{construct}_pred"] = pred_lookup[key]

        output_path = output_dir / path.name
        output_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logging.info("Saved transcript with predictions to %s", output_path)


def small_xgb_predict(
    construct: str, y_labels: pd.Series, X: pd.DataFrame
) -> Tuple[Optional[pd.Series], Optional[float], Optional[str]]:
    """Train a compact XGBoost classifier and return label predictions and κ."""

    label_series = y_labels.dropna()
    if label_series.empty:
        return None, None, None

    removed_columns: List[str] = []
    X_raw = X.drop(columns=["gt_label"], errors="ignore").copy()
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
        if X_raw.notna().any().any():
            fallback = X_raw.applymap(lambda v: 1.0 if pd.notna(v) else 0.0).sum(axis=1)
            processed = {"fallback_feature_count": fallback}
            logging.warning(
                "Construct %s: all feature columns removed (%s); using fallback feature presence counts",
                construct,
                "; ".join(removed_columns) if removed_columns else "no columns kept",
            )
        else:
            logging.warning(
                "Construct %s: no usable feature data available; removed columns: %s",
                construct,
                "; ".join(removed_columns) if removed_columns else "(none)",
            )
            return None, None, None

    if removed_columns:
        logging.warning(
            "Construct %s: dropped non-numeric or empty columns after coercion: %s",
            construct,
            "; ".join(removed_columns),
        )

    X_processed = pd.DataFrame(processed, index=X_raw.index)
    X_train = X_processed.loc[label_series.index].fillna(0.0)
    if X_train.empty:
        logging.warning(
            "Construct %s: no training rows available after processing features", construct
        )
        return None, None, None

    if label_series.nunique() < 2:
        logging.warning(
            "Construct %s: not enough label variety to compute κ", construct
        )
        return None, None, None

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(label_series)

    model = XGBClassifier(
        n_estimators=25,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=42,
        tree_method="hist",
    )

    model.fit(X_train, y_encoded)
    encoded_preds = model.predict(X_train)
    pred_labels = pd.Series(
        encoder.inverse_transform(encoded_preds), index=label_series.index
    )

    mapping = ORDER_MAP[construct]
    y_true_codes = label_series.map(mapping)
    y_pred_codes = pred_labels.map(mapping)
    kappa = cohen_kappa_score(y_true_codes, y_pred_codes)

    summary_lines = [
        "Small XGBoost classifier",
        f"  Classes: {list(encoder.classes_)}",
        f"  Features used: {list(X_train.columns)}",
    ]
    feature_importance = model.feature_importances_
    if feature_importance.size:
        importance_pairs = sorted(
            zip(X_train.columns, feature_importance), key=lambda p: p[1], reverse=True
        )
        top_pairs = importance_pairs[: min(5, len(importance_pairs))]
        formatted = ", ".join(f"{name}={weight:.3f}" for name, weight in top_pairs)
        summary_lines.append(f"  Top feature importance: {formatted}")

    return pred_labels, kappa, "\n".join(summary_lines)


def construct_confusion_matrix(
    construct: str, true_labels: pd.Series, pred_labels: pd.Series
) -> Optional[Dict[str, Any]]:
    """Return a confusion matrix (with label order) for non-null pairs."""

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
    """Return readable confusion-matrix lines for CLI/regression logs."""

    if not conf:
        return ["    No confusion matrix (insufficient aligned data)."]

    labels = conf.get("labels", [])
    matrix = conf.get("matrix", [])
    lines = ["    Predicted → " + " | ".join(labels)]
    for true_label, row in zip(labels, matrix):
        formatted_row = " | ".join(str(int(val)) for val in row)
        lines.append(f"    True={true_label}: {formatted_row}")
    return lines


def evaluate_construct(
    construct: str,
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    cross_pred_lookup: Dict[Tuple[str, int], Dict[str, Optional[str]]],
) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    for row, pred in pairs:
        gt = row.get(f"{construct}_gt")
        gt_label = row.get(f"{construct}_gt_label")
        if gt is None:
            continue
        pred_label = pred.get("pred_label")
        pred_code = encode_label(construct, pred_label) if pred_label else None
        rec = {
            "gt": gt,
            "gt_label": gt_label,
            "llm_pred": pred_code,
            "llm_pred_label": pred_label,
        }
        key = (row.get("file_base"), row.get("entry_index"))
        if key[0] is not None and key[1] is not None:
            try:
                preds_for_row = cross_pred_lookup.get((key[0], int(key[1])), {})
            except Exception:
                preds_for_row = {}
            for other_construct in LABEL_SETS:
                if other_construct == construct:
                    continue
                other_label = preds_for_row.get(other_construct)
                rec[f"pred_{other_construct}"] = (
                    encode_label(other_construct, other_label)
                    if other_label is not None
                    else None
                )
        for feat in FEATURE_COLUMNS[construct]:
            rec[feat] = row.get(feat)
        records.append(rec)

    df = pd.DataFrame(records)
    result: Dict[str, Any] = {"construct": construct, "n": len(df)}
    if df.empty:
        logging.warning("No data available to evaluate construct %s", construct)
        return result

    logging.info(
        "Evaluating construct %s with %d aligned examples", construct, len(df)
    )
    # Raw LLM kappa
    if df["llm_pred"].isna().all():
        result["kappa_llm"] = None
        logging.info("Construct %s: no LLM predictions available", construct)
    else:
        kappa_llm = cohen_kappa_score(df["gt"], df["llm_pred"].fillna(-1))
        result["kappa_llm"] = kappa_llm
        logging.info("Construct %s: κ (LLM) = %s", construct, kappa_llm)
    result["confusion_llm"] = construct_confusion_matrix(
        construct, df["gt_label"], df["llm_pred_label"]
    )

    # NLP-only small XGBoost classifier
    feat_cols = [c for c in FEATURE_COLUMNS[construct] if c in df.columns]
    X_feats = df[feat_cols]
    preds_feats, kappa_feats, nlp_summary = small_xgb_predict(
        construct, df["gt_label"], X_feats
    )
    result["kappa_nlp"] = kappa_feats
    result["nlp_summary"] = nlp_summary
    logging.info("Construct %s: κ (NLP) = %s", construct, kappa_feats)
    result["confusion_nlp"] = construct_confusion_matrix(
        construct, df["gt_label"], preds_feats
    )

    # Hybrid model
    if "llm_pred" in df.columns:
        hybrid_X = X_feats.copy()
        hybrid_X = hybrid_X.assign(llm_pred=df["llm_pred"].fillna(0))
        for other_construct in LABEL_SETS:
            if other_construct == construct:
                continue
            col_name = f"pred_{other_construct}"
            if col_name in df.columns:
                hybrid_X[col_name] = df[col_name].fillna(0)
        hybrid_preds, kappa_hybrid, hybrid_summary = small_xgb_predict(
            construct, df["gt_label"], hybrid_X
        )
        result["kappa_hybrid"] = kappa_hybrid
        result["hybrid_summary"] = hybrid_summary
        result["hybrid_preds"] = hybrid_preds.tolist() if hybrid_preds is not None else None
        logging.info("Construct %s: κ (Hybrid) = %s", construct, kappa_hybrid)
        result["confusion_hybrid"] = construct_confusion_matrix(
            construct, df["gt_label"], hybrid_preds
        )
    else:
        result["kappa_hybrid"] = None
        result["confusion_hybrid"] = None

    return result


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
    )
    logging.info("Starting unified inference evaluation")

    transcript_dir = RAW_TRANSCRIPTS_DIR
    if PREDICTED_TRANSCRIPTS_DIR.exists():
        predicted_files = list(PREDICTED_TRANSCRIPTS_DIR.glob("*.json"))
        if predicted_files:
            transcript_dir = PREDICTED_TRANSCRIPTS_DIR
            logging.info(
                "Using augmented transcripts with precomputed features: %s",
                transcript_dir,
            )
        else:
            logging.warning(
                "Augmented transcripts directory exists but has no transcript JSON files; "
                "falling back to raw transcripts: %s",
                RAW_TRANSCRIPTS_DIR,
            )
    else:
        logging.info(
            "Augmented transcripts not found; falling back to raw transcripts: %s",
            RAW_TRANSCRIPTS_DIR,
        )

    transcript_rows = load_transcripts(transcript_dir)
    preds = load_board_predictions(BOARD_PRED_PATH)
    logging.info("Loaded %d transcripts and %d predictions", len(transcript_rows), len(preds))
    matched = align_predictions(transcript_rows, preds)
    cross_pred_lookup = build_cross_construct_pred_lookup(matched)
    save_transcripts_with_predictions(matched, transcript_dir, PREDICTED_TRANSCRIPTS_DIR)

    regression_lines: List[str] = [
        "Unified small XGBoost classification outputs",
        "",
    ]

    print("=== Unified construct-level evaluation ===")
    for construct in LABEL_SETS:
        res = evaluate_construct(
            construct, matched.get(construct, []), cross_pred_lookup
        )
        print(f"\nConstruct: {construct}")
        print(f"  Examples aligned: {res.get('n', 0)}")
        print(f"  κ (LLM):   {res.get('kappa_llm')}" )
        print(f"  κ (NLP):   {res.get('kappa_nlp')}" )
        print(f"  κ (Hybrid):{res.get('kappa_hybrid')}")
        print("  Confusion (LLM):")
        print("\n".join(format_confusion_lines(res.get("confusion_llm"))))
        print("  Confusion (NLP):")
        print("\n".join(format_confusion_lines(res.get("confusion_nlp"))))
        print("  Confusion (Hybrid):")
        print("\n".join(format_confusion_lines(res.get("confusion_hybrid"))))

        regression_lines.append(f"Construct: {construct}")
        regression_lines.append(f"  Examples aligned: {res.get('n', 0)}")
        regression_lines.append(f"  κ (LLM): {res.get('kappa_llm')}")
        regression_lines.append("  Specification: NLP-only small XGBoost classifier")
        nlp_summary = res.get("nlp_summary")
        if nlp_summary:
            regression_lines.append(nlp_summary)
        else:
            regression_lines.append("    No regression output available (insufficient data or fit failure).")
        regression_lines.append("  Specification: Hybrid (LLM label + features)")
        hybrid_summary = res.get("hybrid_summary")
        if hybrid_summary:
            regression_lines.append(hybrid_summary)
        else:
            regression_lines.append("    No regression output available (insufficient data or fit failure).")
        regression_lines.append("  Confusion (LLM):")
        regression_lines.extend(format_confusion_lines(res.get("confusion_llm")))
        regression_lines.append("  Confusion (NLP):")
        regression_lines.extend(format_confusion_lines(res.get("confusion_nlp")))
        regression_lines.append("  Confusion (Hybrid):")
        regression_lines.extend(format_confusion_lines(res.get("confusion_hybrid")))
        regression_lines.append("")

    output_path = Path("construct_regression_output.txt")
    output_path.write_text("\n".join(regression_lines), encoding="utf-8")
    logging.info("Saved regression outputs to %s", output_path)


if __name__ == "__main__":
    main()
