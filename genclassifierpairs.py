#!/usr/bin/env python3
"""
1. Load bod_meeting_passages.jsonl (from the follow-up generation script).
2. Use the `text` field (follow-up passage) as the main model input.
3. Also use `prev_text` for interaction features.
4. Embed all texts with Alibaba-NLP/gte-multilingual-base:
   - emb_followup = embedding(text)
   - emb_prev     = embedding(prev_text)
5. Compute elementwise products emb_prev_i * emb_followup_i for each pair.
6. Save to Parquet (one row per passage; follow-up embedding dims as columns
   plus the elementwise product and difference features).
7. Train a binary logistic regression classifier to predict `target_sentiment`
   (positive vs. negative) using only the follow-up embedding columns (emb_*).
8. Save the trained classifier + label encoder to disk.
9. Optionally train an XGBoost classifier on the same data to preserve the
   previous experimentation path.
10. Train a logistic regression classifier to predict `addressed_previous` using
    only the elementwise difference columns (diff_*).
11. Save the trained classifiers + label encoders to disk.
12. Save JSONL files with (for labeled rows):
   - id, text (follow-up), target_sentiment (GT), predicted_sentiment, and a
     continuous sentiment score derived from positive/negative probabilities
   - id, text (follow-up), addressed_previous (GT), predicted_addressed_previous
"""

from __future__ import annotations

import json
import argparse
import math
from pathlib import Path
from typing import Any, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# ----------------- Paths & Config -----------------

INPUT_JSONLS = [
    Path("bod_meeting_pairs.jsonl"),
    Path("bod_meeting_pairsb.jsonl"),
    Path("bod_meeting_pairsc.jsonl"),
]
VALTEST_PATH = Path("valtest.json")
OUTPUT_PARQUET = Path("bod_meeting_passages_with_embeddings.parquet")

# Cache path for embeddings to avoid recomputing unchanged passages
EMBEDDING_CACHE_PATH = Path("bod_meeting_passages_embedding_cache.joblib")

LOGIT_MODEL_PATH = Path("logit_target_sentiment_followup.joblib")
LOGIT_ENCODER_PATH = Path("logit_target_sentiment_label_encoder_followup.joblib")
LOGIT_PREDICTIONS_JSONL = Path("logit_bod_meeting_passages_predictions.jsonl")

XGB_MODEL_PATH = Path("xgb_target_sentiment_followup.joblib")
XGB_ENCODER_PATH = Path("xgb_target_sentiment_label_encoder_followup.joblib")
XGB_PREDICTIONS_JSONL = Path("bod_meeting_passages_predictions.jsonl")

ADDRESS_MODEL_PATH = Path("logit_addressed_previous_followup.joblib")
ADDRESS_ENCODER_PATH = Path("logit_addressed_previous_label_encoder_followup.joblib")
ADDRESS_PREDICTIONS_JSONL = Path(
    "bod_meeting_passages_addressed_previous_predictions.jsonl"
)

SENTIMENT_STATS_REPORT_PATH = Path("sentiment_embedding_stats_report.json")
SENTIMENT_PRODUCT_THRESHOLD = 0.05

# Local embedding model
EMBED_MODEL_NAME = "Alibaba-NLP/gte-multilingual-base"
# ----------------- Loading & Embedding -----------------

def load_passages(jsonl_paths: list[Path]) -> Tuple[list[dict], list[str], list[str]]:
    """
    Load one or more JSONL files of passages.

    For each line:
      - Use `text` as the follow-up passage (required).
      - Use `prev_text` as the previous passage (required for cosine).
      - Extract target_sentiment:
          * Prefer top-level `target_sentiment` if present
          * Otherwise use `params.target_sentiment` (for backward compatibility)
    Returns:
      records: list of dicts with metadata (id, text, prev_text, target_sentiment, etc.)
      followup_texts: list of follow-up strings
      prev_texts: list of previous strings (same length as followup_texts)
    """
    records: list[dict[str, Any]] = []
    followup_texts: list[str] = []
    prev_texts: list[str] = []

    for jsonl_path in jsonl_paths:
        if not jsonl_path.exists():
            raise FileNotFoundError(f"Input file not found: {jsonl_path}")

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)

                text = obj.get("text")
                prev_text = obj.get("prev_text")

                # Must have both follow-up and previous text to use this row
                if not isinstance(text, str) or not isinstance(prev_text, str):
                    continue

                # Prefer top-level target_sentiment
                target_sentiment = obj.get("target_sentiment")
                # Fall back to params.target_sentiment
                params = obj.get("params") or {}
                if target_sentiment is None:
                    target_sentiment = params.get("target_sentiment")

                addressed_previous = obj.get("addressed_previous")
                if addressed_previous is None:
                    addressed_previous = params.get("addressed_previous")

                addressing_someone = obj.get("addressing_someone")
                if addressing_someone is None:
                    addressing_someone = params.get("addressing_someone")

                rec = {
                    "id": obj.get("id"),
                    "text": text,              # follow-up text used for embedding
                    "prev_text": prev_text,    # previous text used for cosine + optional debugging
                    "target_sentiment": target_sentiment,
                    "addressed_previous": addressed_previous,
                    "addressing_someone": addressing_someone,
                    "params": params,
                    "source_path": jsonl_path.name,
                }
                records.append(rec)
                followup_texts.append(text)
                prev_texts.append(prev_text)

    if not records:
        raise ValueError(
            f"No usable rows found in any of: {[p.as_posix() for p in jsonl_paths]}"
        )

    return records, followup_texts, prev_texts


def load_valtest_entries(valtest_path: Path) -> tuple[list[dict], list[str], list[str]]:
    """Load valtest entries and adapt them to the passage schema."""

    if not valtest_path.exists():
        raise FileNotFoundError(f"Valtest file not found: {valtest_path}")

    with valtest_path.open("r", encoding="utf-8") as f:
        val_data = json.load(f)

    if not isinstance(val_data, list):
        raise ValueError(
            "valtest JSON must be a list of objects with content and target_sentiment."
        )

    records: list[dict[str, Any]] = []
    followup_texts: list[str] = []
    prev_texts: list[str] = []

    for idx, obj in enumerate(val_data):
        if not isinstance(obj, dict):
            continue

        content = obj.get("content")
        sentiment = obj.get("target_sentiment")
        prev_text = obj.get("prev_text")

        if not isinstance(content, str) or not isinstance(sentiment, str):
            continue

        record_id = obj.get("id")
        if record_id is None:
            record_id = f"valtest_{idx}"

        if not isinstance(prev_text, str):
            prev_text = content

        rec = {
            "id": record_id,
            "text": content,
            "prev_text": prev_text,
            "target_sentiment": sentiment,
            "addressed_previous": None,
            "addressing_someone": None,
            "params": {},
            "source_path": valtest_path.name,
        }
        records.append(rec)
        followup_texts.append(content)
        prev_texts.append(prev_text)

    if not records:
        raise ValueError("No valid entries found in valtest JSON.")

    print(f"Loaded {len(records)} valtest entries from {valtest_path}.")
    return records, followup_texts, prev_texts


def get_embed_model() -> SentenceTransformer:
    """Load and return the shared embedding model (Alibaba GTE)."""
    print(f"Loading embedding model: {EMBED_MODEL_NAME} ...")
    model = SentenceTransformer(
        EMBED_MODEL_NAME,
        trust_remote_code=True,
    )
    return model


def load_embedding_cache(path: Path) -> dict[str, np.ndarray]:
    """Load the embedding cache from disk if it exists."""

    if not path.exists():
        return {}

    cache: dict[str, np.ndarray] = joblib.load(path)
    print(f"Loaded embedding cache with {len(cache)} entries from {path}.")
    return cache


def save_embedding_cache(cache: dict[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(cache, path)
    print(f"Saved embedding cache with {len(cache)} entries to {path}.")


def embed_texts_with_cache(
    model: SentenceTransformer, texts: list[str], cache_path: Path
) -> np.ndarray:
    """
    Embed the provided texts, reusing and updating an on-disk cache.

    This ensures we never recompute embeddings for passages we've already seen
    in previous runs, and it also reuses cached vectors across both follow-up
    and previous passages within the same run.
    """

    cache = load_embedding_cache(cache_path)

    # Deduplicate while preserving order so we only embed the missing texts once
    unique_texts: list[str] = []
    seen: set[str] = set()
    for text in texts:
        if text not in seen:
            unique_texts.append(text)
            seen.add(text)

    missing_texts = [text for text in unique_texts if text not in cache]
    if missing_texts:
        print(f"Embedding {len(missing_texts)} new texts...")
        new_embeds = model.encode(
            missing_texts, batch_size=64, show_progress_bar=True
        )
        for text, embedding in zip(missing_texts, new_embeds):
            cache[text] = np.asarray(embedding, dtype=np.float32)
        save_embedding_cache(cache, cache_path)
    else:
        print(
            f"Reusing cached embeddings for all {len(texts)} texts; "
            f"cache size {len(cache)}"
        )

    ordered_embeddings = np.stack([cache[text] for text in texts]).astype(np.float32)
    return ordered_embeddings


def load_legal_sentiment_dimensions(
    report_path: Path = SENTIMENT_STATS_REPORT_PATH,
    threshold: float = SENTIMENT_PRODUCT_THRESHOLD,
) -> set[str]:
    """
    Load embedding dimensions whose BoD/valtest signed-distance products exceed the threshold.

    Returns an empty set when the report is missing or does not contain rankings, signaling
    that all emb_* columns should be used.
    """

    if not report_path.exists():
        print(
            f"Sentiment embedding stats report {report_path} not found; using all emb_* columns."
        )
        return set()

    try:
        with report_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        print(
            f"Failed to parse {report_path} ({exc}); falling back to all emb_* columns."
        )
        return set()

    rankings = data.get("positive_negative_signed_distance_products")
    if not isinstance(rankings, list):
        print(
            f"Report {report_path} missing signed-distance rankings; using all emb_* columns."
        )
        return set()

    legal: set[str] = set()
    for row in rankings:
        if not isinstance(row, dict):
            continue
        dim = row.get("dimension")
        product = row.get("product")
        if not isinstance(dim, str) or not isinstance(product, (int, float)):
            continue
        if math.isnan(product):
            continue
        if product > threshold:
            legal.add(dim)

    if legal:
        print(
            f"Loaded {len(legal)} sentiment dimensions with product > {threshold} from {report_path}."
        )
    else:
        print(
            f"No sentiment dimensions exceeded product > {threshold} in {report_path}; using all emb_* columns."
        )

    return legal


def select_embedding_columns(
    df: pd.DataFrame,
    allowed_dims: set[str],
    threshold: float = SENTIMENT_PRODUCT_THRESHOLD,
) -> list[str]:
    """Return emb_* columns filtered by the allowed dimensions (if provided)."""

    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    if not emb_cols:
        raise ValueError("emb_* columns are missing from DataFrame.")

    if allowed_dims:
        filtered = [c for c in emb_cols if c in allowed_dims]
        if filtered:
            print(
                f"Using {len(filtered)} emb_* columns filtered by sentiment stats (> {threshold}); "
                f"{len(emb_cols)} available."
            )
            return filtered
        print(
            f"Warning: sentiment stats filter (> {threshold}) produced zero matches; using all {len(emb_cols)} emb_* columns."
        )

    return emb_cols


def filter_training_rows(df_full: pd.DataFrame) -> tuple[pd.DataFrame, int, int, bool]:
    """
    Filter to labeled rows while preserving neutral cases when addressing_someone=True
    and (optionally) apply addressed_previous mask.

    The addressed_previous filter is applied only when the column exists and contains
    at least one non-null value; otherwise we fall back to keeping all rows so older
    datasets without this field remain eligible for sentiment training.
    """
    df_labeled_all = df_full[df_full["target_sentiment"].notna()].copy()

    neutral_mask = df_labeled_all["target_sentiment"].eq("neutral")
    addressing_col = df_labeled_all.get("addressing_someone")
    excluded_neutral = 0
    if neutral_mask.any():
        if addressing_col is None or addressing_col.isna().all():
            excluded_neutral = int(neutral_mask.sum())
            df_labeled_all = df_labeled_all[~neutral_mask].copy()
        else:
            addressing_true = addressing_col.fillna(False)
            allowed_neutral_mask = neutral_mask & addressing_true.eq(True)
            excluded_neutral = int(neutral_mask.sum() - allowed_neutral_mask.sum())
            if excluded_neutral:
                df_labeled_all = df_labeled_all[
                    ~neutral_mask | addressing_true.eq(True)
                ].copy()

    addressed_col = df_labeled_all.get("addressed_previous")
    addressed_filter_applied = bool(
        addressed_col is not None and addressed_col.notna().any()
    )

    excluded_addressed = 0
    if addressed_filter_applied:
        addressed_mask = addressed_col.eq(False)
        excluded_addressed = int(addressed_mask.sum())
        if excluded_addressed:
            df_labeled_all = df_labeled_all[~addressed_mask].copy()

    return df_labeled_all, excluded_neutral, excluded_addressed, addressed_filter_applied


def build_dataframe(
    records: list[dict],
    emb_followup: np.ndarray,
    emb_prev: np.ndarray,
) -> pd.DataFrame:
    """
    Build a DataFrame that includes:
      - metadata (id, text, prev_text, target_sentiment)
      - follow-up embedding columns emb_0 ... emb_{d-1}
      - elementwise product columns product_0 ... product_{d-1}
      - elementwise difference columns diff_0 ... diff_{d-1}
      - char_length for interaction features
    """
    n_samples, dim = emb_followup.shape
    if emb_prev.shape != emb_followup.shape:
        raise ValueError(
            f"emb_followup shape {emb_followup.shape} and emb_prev shape {emb_prev.shape} do not match"
        )

    print(f"Follow-up embeddings shape: {emb_followup.shape}")
    print(f"Previous embeddings shape:  {emb_prev.shape}")

    df = pd.DataFrame(records)
    products = emb_prev * emb_followup
    diffs = emb_followup - emb_prev

    emb_df = pd.DataFrame(
        emb_followup,
        columns=[f"emb_{i}" for i in range(dim)],
    )

    product_df = pd.DataFrame(
        products,
        columns=[f"product_{i}" for i in range(dim)],
    )

    diff_df = pd.DataFrame(
        diffs,
        columns=[f"diff_{i}" for i in range(dim)],
    )

    df = pd.concat([df, emb_df, product_df, diff_df], axis=1)

    df["char_length"] = df["text"].str.len()

    # Ensure id is a string so parquet/pyarrow don't coerce unexpectedly
    df["id"] = df["id"].astype(str)
    if "addressing_someone" in df.columns:
        df["addressing_someone"] = df["addressing_someone"].astype("boolean")

    return df


def build_sentiment_feature_matrix(
    df: pd.DataFrame, emb_cols: Sequence[str], *, include_interactions: bool = False
) -> tuple[np.ndarray, list[str]]:
    """
    Construct sentiment feature matrix with embedding elements and, optionally,
    their interactions with raw char length.
    """

    base_features = df[emb_cols].to_numpy()
    feature_names = list(emb_cols)

    if include_interactions:
        if "char_length" not in df.columns:
            raise ValueError("char_length column is missing from DataFrame.")

        char_len = df["char_length"].astype(float).to_numpy()
        interaction_features = base_features * char_len[:, None]
        feature_names += [f"{col}_charlen" for col in emb_cols]
        feature_matrix = np.concatenate([base_features, interaction_features], axis=1)
    else:
        feature_matrix = base_features

    return feature_matrix, feature_names


def save_parquet(df: pd.DataFrame, path: Path):
    print(f"Saving DataFrame with shape {df.shape} to {path} ...")
    df.to_parquet(path, index=False)
    print("Saved.")


# ----------------- Sentiment Training -----------------

def train_xgboost(
    df: pd.DataFrame,
    emb_cols: Sequence[str] | None = None,
    *,
    include_interactions: bool = False,
) -> tuple[Any, LabelEncoder]:
    """
    Train an XGBoost classifier on the follow-up embeddings to predict target_sentiment.
    """

    if emb_cols is None:
        emb_cols = [c for c in df.columns if c.startswith("emb_")]
    if not emb_cols:
        raise ValueError("emb_* columns are missing from DataFrame.")

    X, feature_names = build_sentiment_feature_matrix(
        df, emb_cols, include_interactions=include_interactions
    )
    y_raw = df["target_sentiment"].values

    neutral_mask = pd.Series(y_raw).eq("neutral")
    if neutral_mask.any():
        print(
            f"Excluding {int(neutral_mask.sum())} neutral rows from binary logistic training."
        )
        X = X[~neutral_mask]
        y_raw = y_raw[~neutral_mask]

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        eval_metric="mlogloss",
        n_jobs=-1,
        tree_method="hist",
        random_state=42,
    )

    print("Training XGBoost classifier for target_sentiment...")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nXGBoost accuracy: {acc:.3f}\n")
    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    print(
        f"Used {len(feature_names)} sentiment features"
        f" ({'with' if include_interactions else 'without'} char-length interactions)"
        f" from {len(emb_cols)} emb_* columns."
    )

    return clf, le


def train_logit_sentiment(
    df: pd.DataFrame,
    emb_cols: Sequence[str] | None = None,
    *,
    include_interactions: bool = False,
) -> tuple[LogisticRegression, LabelEncoder]:
    """
    Train a binary logistic regression classifier on the follow-up embeddings to
    predict target_sentiment (positive vs. negative). Neutral rows are skipped.
    """

    if emb_cols is None:
        emb_cols = [c for c in df.columns if c.startswith("emb_")]
    if not emb_cols:
        raise ValueError("emb_* columns are missing from DataFrame.")

    neutral_mask = df["target_sentiment"].eq("neutral")
    if neutral_mask.any():
        neutral_count = int(neutral_mask.sum())
        df = df.loc[~neutral_mask].copy()
        print(
            f"Skipping {neutral_count} neutral rows for binary logistic sentiment training."
        )

    if df["target_sentiment"].nunique() != 2:
        raise ValueError(
            "Binary logistic sentiment model requires exactly 2 classes after neutral removal; "
            f"found {df['target_sentiment'].nunique()}: {sorted(df['target_sentiment'].unique())}"
        )

    X, feature_names = build_sentiment_feature_matrix(
        df, emb_cols, include_interactions=include_interactions
    )
    y_raw = df["target_sentiment"].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = _build_logistic_classifier(is_multiclass=False)

    print("Training logistic regression classifier for target_sentiment...")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nLogistic regression accuracy: {acc:.3f}\n")
    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    nonzero_mask = (np.abs(clf.coef_) > 1e-12).any(axis=0)
    selected_features = int(np.count_nonzero(nonzero_mask))
    print(
        f"Selected {selected_features} of {len(feature_names)} sentiment features with non-zero coefficients."
    )

    if include_interactions:
        n_base = len(emb_cols)
        coef_matrix = clf.coef_
        if coef_matrix.shape[0] == 1 and len(le.classes_) == 2:
            # Binary logistic regression stores a single row of coefficients for the
            # positive class; mirror it to align with the label order for reporting.
            coef_matrix = np.vstack([-coef_matrix[0], coef_matrix[0]])

        for class_idx, label in enumerate(le.classes_):
            base_coeffs = coef_matrix[class_idx, :n_base]
            interaction_coeffs = coef_matrix[class_idx, n_base:]

            corr_val: float
            if base_coeffs.size != interaction_coeffs.size or (
                np.std(base_coeffs) < 1e-12 or np.std(interaction_coeffs) < 1e-12
            ):
                corr_val = float("nan")
            else:
                corr_val = float(np.corrcoef(base_coeffs, interaction_coeffs)[0, 1])

            corr_display = "nan" if not np.isfinite(corr_val) else f"{corr_val:.4f}"
            print(
                "Correlation between base and length-interaction coefficients for "
                f"class '{label}': {corr_display}"
            )

    return clf, le


def _build_logistic_classifier(is_multiclass: bool) -> LogisticRegression:
    """Configure a logistic regression classifier for binary or multinomial tasks."""

    common_params = {
        "C": 1.0,
        "penalty": "l2",
        "max_iter": 500,
        "n_jobs": -1,
        "random_state": 42,
    }

    if is_multiclass:
        return LogisticRegression(
            solver="lbfgs", multi_class="auto", **common_params
        )

    return LogisticRegression(solver="liblinear", **common_params)


def train_addressed_previous_model(
    df: pd.DataFrame,
) -> tuple[LogisticRegression, LabelEncoder]:
    """
    Train a logistic regression classifier on the elementwise difference columns to predict
    addressed_previous.

    Uses only rows where addressed_previous is not null and at least 2 distinct
    classes are present.
    """

    diff_cols = [c for c in df.columns if c.startswith("diff_")]
    if not diff_cols:
        raise ValueError("diff_* columns are missing from DataFrame.")

    X = df[diff_cols].values
    y_raw = df["addressed_previous"].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    if len(le.classes_) < 2:
        raise ValueError(
            "Need at least 2 distinct addressed_previous classes to train logistic regression; "
            f"found {len(le.classes_)}: {list(le.classes_)}"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    is_multiclass = len(le.classes_) > 2
    clf = _build_logistic_classifier(is_multiclass)

    print("Training addressed_previous logistic regression classifier...")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAddressed_previous logistic regression accuracy: {acc:.3f}\n")

    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_.astype(str)))

    nonzero_mask = (np.abs(clf.coef_) > 1e-12).any(axis=0)
    selected_features = int(np.count_nonzero(nonzero_mask))
    print(
        f"Selected {selected_features} of {len(diff_cols)} difference features with non-zero coefficients."
    )

    return clf, le


# ----------------- Prediction & Export -----------------


def predict_probabilities(model: Any, features: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)
    return model.predict(features, which="prob")


def compute_sentiment_score(prob_row: np.ndarray, class_to_idx: dict[str, int]) -> float:
    pos_idx = class_to_idx.get("positive")
    neg_idx = class_to_idx.get("negative")
    pos_prob = (
        float(prob_row[pos_idx])
        if pos_idx is not None and pos_idx < len(prob_row)
        else 0.0
    )
    neg_prob = (
        float(prob_row[neg_idx])
        if neg_idx is not None and neg_idx < len(prob_row)
        else 0.0
    )
    return (pos_prob * 1.0) + (neg_prob * -1.0)

def save_predictions_jsonl(
    df: pd.DataFrame,
    clf: Any,
    le: LabelEncoder,
    path: Path,
    emb_cols: Sequence[str] | None = None,
    *,
    include_interactions: bool = False,
):
    """
    For every row in df (labeled subset), predict sentiment and write:
      { "id", "text", "target_sentiment", "predicted_sentiment", "predicted_sentiment_score" }
    as JSONL.

    Overwrites `path` if it exists.
    """
    if emb_cols is None:
        emb_cols = [c for c in df.columns if c.startswith("emb_")]
    if not emb_cols:
        raise ValueError("emb_* columns are missing from DataFrame.")

    X_full, _ = build_sentiment_feature_matrix(
        df, emb_cols, include_interactions=include_interactions
    )

    print(f"Predicting for {X_full.shape[0]} labeled samples...")

    probas = predict_probabilities(clf, X_full)
    class_to_idx = {cls: idx for idx, cls in enumerate(le.classes_)}
    sentiment_scores: list[float] = []
    pred_indices: list[int] = []
    for row in probas:
        sentiment_scores.append(compute_sentiment_score(row, class_to_idx))
        pred_indices.append(int(np.argmax(row)))

    y_pred = [le.classes_[idx] for idx in pred_indices]

    sentiment_prob_rows: list[dict[str, float]] = []
    for row in probas:
        sentiment_prob_rows.append(
            {cls: float(row[idx]) for cls, idx in class_to_idx.items()}
        )

    print(f"Saving training predictions JSONL to {path} ...")
    with path.open("w", encoding="utf-8") as f:
        for rec_id, text, gt, pred, score, prob_row in zip(
            df["id"],
            df["text"],
            df["target_sentiment"],
            y_pred,
            sentiment_scores,
            sentiment_prob_rows,
        ):
            obj = {
                "id": rec_id,
                "text": text,
                "target_sentiment": gt,
                "predicted_sentiment": pred,
                "predicted_sentiment_score": score,
                "predicted_sentiment_probs": prob_row,
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print("Training predictions saved.")


def save_addressed_previous_predictions(
    df: pd.DataFrame,
    clf: LogisticRegression,
    le: LabelEncoder,
    path: Path,
):
    """
    Predict addressed_previous for all labeled rows and write JSONL with:
      { "id", "text", "addressed_previous", "predicted_addressed_previous", "predicted_addressed_previous_probs" }
    """

    diff_cols = [c for c in df.columns if c.startswith("diff_")]
    if not diff_cols:
        raise ValueError("diff_* columns are missing from DataFrame.")

    X_full = df[diff_cols].values

    print(f"Predicting addressed_previous for {X_full.shape[0]} labeled samples...")
    y_pred_encoded = clf.predict(X_full)
    y_pred = le.inverse_transform(y_pred_encoded)

    if not hasattr(clf, "predict_proba"):
        raise ValueError("Classifier is missing predict_proba for addressed_previous scoring.")

    probas = predict_probabilities(clf, X_full)
    class_to_idx = {cls: idx for idx, cls in enumerate(le.classes_)}
    prob_rows: list[dict[str, float]] = []
    for row in probas:
        prob_rows.append({cls: float(row[idx]) for cls, idx in class_to_idx.items()})

    print(f"Saving addressed_previous training predictions JSONL to {path} ...")
    with path.open("w", encoding="utf-8") as f:
        for rec_id, text, gt, pred, prob_row in zip(
            df["id"],
            df["text"],
            df["addressed_previous"],
            y_pred,
            prob_rows,
        ):
            gt_bool = bool(gt)
            pred_bool = bool(pred)
            obj = {
                "id": rec_id,
                "text": text,
                "addressed_previous": gt_bool,
                "predicted_addressed_previous": pred_bool,
                "predicted_addressed_previous_probs": prob_row,
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print("Addressed_previous training predictions saved.")


# ----------------- Main -----------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train follow-up sentiment models.")
    parser.add_argument(
        "--skip-xgb",
        action="store_true",
        help="Skip training the auxiliary XGBoost sentiment model.",
    )
    parser.add_argument(
        "--int",
        action="store_true",
        dest="include_interactions",
        help="Include char-length interaction features alongside embeddings.",
    )
    parser.add_argument(
        "--min",
        type=int,
        dest="min_length",
        default=None,
        help="Minimum follow-up character length to include (inclusive).",
    )
    parser.add_argument(
        "--max",
        type=int,
        dest="max_length",
        default=None,
        help="Maximum follow-up character length to include (inclusive).",
    )
    return parser.parse_args()


def filter_by_length(
    records: list[dict[str, Any]],
    followup_texts: list[str],
    prev_texts: list[str],
    *,
    min_length: int | None,
    max_length: int | None,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    if min_length is None and max_length is None:
        return records, followup_texts, prev_texts

    filtered_records: list[dict[str, Any]] = []
    filtered_followups: list[str] = []
    filtered_prev: list[str] = []

    for rec, followup, prev in zip(records, followup_texts, prev_texts):
        length = len(followup)
        if min_length is not None and length < min_length:
            continue
        if max_length is not None and length > max_length:
            continue
        filtered_records.append(rec)
        filtered_followups.append(followup)
        filtered_prev.append(prev)

    removed = len(records) - len(filtered_records)
    print(
        f"Applied length filter (min={min_length}, max={max_length}); "
        f"kept {len(filtered_records)} of {len(records)} records ({removed} removed)."
    )

    return filtered_records, filtered_followups, filtered_prev


def main():
    args = parse_args()
    include_interactions = bool(args.include_interactions)

    embed_model = get_embed_model()

    records, followup_texts, prev_texts = load_passages(INPUT_JSONLS)
    val_records, val_followup_texts, val_prev_texts = load_valtest_entries(VALTEST_PATH)

    records.extend(val_records)
    followup_texts.extend(val_followup_texts)
    prev_texts.extend(val_prev_texts)

    (
        records,
        followup_texts,
        prev_texts,
    ) = filter_by_length(
        records,
        followup_texts,
        prev_texts,
        min_length=args.min_length,
        max_length=args.max_length,
    )

    total_records = len(records)
    print(
        f"Loaded {total_records} records from {[p.name for p in INPUT_JSONLS]} plus {VALTEST_PATH.name} for sentiment"
    )

    # Cache embeddings for all possible passages (follow-up + previous) so they
    # can be reused across runs and shared between the two roles.
    combined_texts = followup_texts + prev_texts
    combined_embeddings = embed_texts_with_cache(
        embed_model, combined_texts, EMBEDDING_CACHE_PATH
    )

    emb_followup = combined_embeddings[: len(followup_texts)]
    emb_prev = combined_embeddings[len(followup_texts) :]

    df_full = build_dataframe(records, emb_followup, emb_prev)

    print("target_sentiment value counts (including NaN):")
    print(df_full["target_sentiment"].value_counts(dropna=False))

    print("\naddressed_previous value counts (including NaN):")
    print(df_full["addressed_previous"].value_counts(dropna=False))

    save_parquet(df_full, OUTPUT_PARQUET)

    # Filter to labeled rows for training, drop neutral sentiments, and drop negative addressed_previous rows
    (
        df_labeled,
        excluded_neutral,
        excluded_addressed,
        addressed_filter_applied,
    ) = filter_training_rows(df_full)
    addressed_note = (
        f"{excluded_addressed} rows with addressed_previous=False excluded"
        if addressed_filter_applied
        else "addressed_previous filter skipped (column missing or all null)"
    )
    print(
        f"Using {len(df_labeled)} labeled rows out of {len(df_full)} total for training "
        f"({excluded_neutral} neutral target_sentiment rows and {addressed_note})."
    )

    if df_labeled.empty:
        raise ValueError(
            "No rows with non-null target_sentiment found; cannot train classifier."
        )
    if df_labeled["target_sentiment"].nunique() < 2:
        raise ValueError(
            "Need at least 2 distinct target_sentiment values in labeled data."
        )

    legal_sentiment_dims = load_legal_sentiment_dimensions()
    sentiment_emb_cols = select_embedding_columns(
        df_labeled, legal_sentiment_dims, threshold=SENTIMENT_PRODUCT_THRESHOLD
    )

    logit_clf, logit_le = train_logit_sentiment(
        df_labeled,
        emb_cols=sentiment_emb_cols,
        include_interactions=include_interactions,
    )

    print(f"Saving logistic model to {LOGIT_MODEL_PATH} ...")
    joblib.dump(logit_clf, LOGIT_MODEL_PATH)
    print(f"Saving logistic label encoder to {LOGIT_ENCODER_PATH} ...")
    joblib.dump(logit_le, LOGIT_ENCODER_PATH)
    print("Logistic sentiment model and encoder saved.")

    save_predictions_jsonl(
        df_labeled,
        logit_clf,
        logit_le,
        LOGIT_PREDICTIONS_JSONL,
        emb_cols=sentiment_emb_cols,
        include_interactions=include_interactions,
    )

    if not args.skip_xgb:
        clf, le = train_xgboost(
            df_labeled,
            emb_cols=sentiment_emb_cols,
            include_interactions=include_interactions,
        )

        # Save model and label encoder
        print(f"Saving model to {XGB_MODEL_PATH} ...")
        joblib.dump(clf, XGB_MODEL_PATH)
        print(f"Saving label encoder to {XGB_ENCODER_PATH} ...")
        joblib.dump(le, XGB_ENCODER_PATH)
        print("Model and label encoder saved.")

        # Save predictions for labeled training data
        save_predictions_jsonl(
            df_labeled,
            clf,
            le,
            XGB_PREDICTIONS_JSONL,
            emb_cols=sentiment_emb_cols,
            include_interactions=include_interactions,
        )

    # Train addressed_previous classifier using only difference features from the primary file
    df_addressed = df_full[
        (df_full["addressed_previous"].notna())
        & (df_full["source_path"].eq(INPUT_JSONLS[0].name))
    ].copy()
    print(
        f"Using {len(df_addressed)} labeled rows out of "
        f"{len(df_full)} total for addressed_previous training."
    )

    if df_addressed.empty:
        raise ValueError(
            "No rows with non-null addressed_previous found; cannot train addressed_previous classifier."
        )
    if df_addressed["addressed_previous"].nunique() < 2:
        raise ValueError(
            "Need at least 2 distinct addressed_previous values in labeled data."
        )

    clf_addressed, le_addressed = train_addressed_previous_model(df_addressed)

    print(f"Saving addressed_previous model to {ADDRESS_MODEL_PATH} ...")
    joblib.dump(clf_addressed, ADDRESS_MODEL_PATH)
    print(f"Saving addressed_previous label encoder to {ADDRESS_ENCODER_PATH} ...")
    joblib.dump(le_addressed, ADDRESS_ENCODER_PATH)
    print("Addressed_previous model and label encoder saved.")

    save_addressed_previous_predictions(
        df_addressed, clf_addressed, le_addressed, ADDRESS_PREDICTIONS_JSONL
    )


if __name__ == "__main__":
    main()
