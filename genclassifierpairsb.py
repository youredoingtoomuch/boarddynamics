#!/usr/bin/env python3
"""
Train logistic models on bod_meeting_structured_sentences.jsonl and
bod_meeting_constructiveness.jsonl.

Tasks:
1) sentiment (multiclass): positive / negative / neutral, features = emb_*
2) negation (binary), features = emb_*
3) subject (multiclass: second_person_individual, second_person_group,
   third_person_individual, third_person_collective, other), features = emb_*
4) addressed_previous (binary), features = emb_* + prod_*
   - rows with missing/empty prev_text are DROPPED
5) constructiveness (multiclass): constructive_neutral plus all observed
   non-constructive subtypes (metadata.non_constructive_subtype),
   features = emb_* + prod_*

All outputs are JSON-serializable by construction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------
# Paths & config
# ---------------------------------------------------------------------

INPUT_JSONL = Path("bod_meeting_structured_sentences.jsonl")
OUTPUT_PARQUET = Path("bod_meeting_structured_sentences_with_embeddings.parquet")

CONSTRUCTIVENESS_JSONL = Path("bod_meeting_constructiveness.jsonl")
CONSTRUCTIVENESS_PARQUET = Path("bod_meeting_constructiveness_with_embeddings.parquet")

EMBED_CACHE = Path("bod_meeting_structured_sentences_embedding_cache.joblib")
EMBED_MODEL = "Alibaba-NLP/gte-multilingual-base"

SENTIMENT_MODEL = Path("logit_sentence_sentiment_multiclass.joblib")
SENTIMENT_ENCODER = Path("logit_sentence_sentiment_multiclass_label_encoder.joblib")
SENTIMENT_PRED = Path("pred_sentence_sentiment_multiclass.jsonl")

NEGATION_MODEL = Path("logit_sentence_negation.joblib")
NEGATION_PRED = Path("pred_sentence_negation.jsonl")

SUBJECT_MODEL = Path("logit_sentence_subject_multiclass.joblib")
SUBJECT_ENCODER = Path("logit_sentence_subject_multiclass_label_encoder.joblib")
SUBJECT_PRED = Path("pred_sentence_subject_multiclass.jsonl")

ADDRESSED_MODEL = Path("logit_sentence_addressed_previous.joblib")
ADDRESSED_PRED = Path("pred_sentence_addressed_previous.jsonl")

CONSTRUCTIVENESS_MODEL = Path("logit_sentence_constructiveness.joblib")
CONSTRUCTIVENESS_ENCODER = Path("logit_sentence_constructiveness_label_encoder.joblib")
CONSTRUCTIVENESS_PRED = Path("pred_sentence_constructiveness.jsonl")

SUBJECT_TRUE_SET = {
    "second_person_individual",
    "second_person_group",
    "third_person_individual",
    "third_person_collective",
}
SUBJECT_OTHER_LABEL = "other"

# ---------------------------------------------------------------------
# JSON safety
# ---------------------------------------------------------------------

def json_safe(x: Any) -> Any:
    """Recursively convert numpy / pandas scalars into JSON-safe Python types."""
    if x is None:
        return None
    if isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    return str(x)

def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    print(f"Writing {len(rows)} rows to {path}")
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(json_safe(r), ensure_ascii=False) + "\n")


def label_to_class_name(label: Any) -> str:
    """Normalize labels to the string names used in ``class_names`` lists."""

    if isinstance(label, (bool, np.bool_)):
        return "True" if bool(label) else "False"
    return str(label)

# ---------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------

def load_embedder() -> SentenceTransformer:
    print(f"Loading embedding model: {EMBED_MODEL}")
    return SentenceTransformer(EMBED_MODEL, trust_remote_code=True)

def load_cache(path: Path) -> dict[str, np.ndarray]:
    return joblib.load(path) if path.exists() else {}

def save_cache(cache: dict[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(cache, path)

def embed_with_cache(
    model: SentenceTransformer, texts: List[str], cache_path: Path
) -> np.ndarray:
    cache = load_cache(cache_path)

    unique = []
    seen = set()
    for t in texts:
        if t not in seen:
            unique.append(t)
            seen.add(t)

    missing = [t for t in unique if t not in cache]
    if missing:
        print(f"Embedding {len(missing)} new texts")
        vecs = model.encode(missing, batch_size=64, show_progress_bar=True)
        for t, v in zip(missing, vecs):
            cache[t] = np.asarray(v, dtype=np.float32)
        save_cache(cache, cache_path)

    return np.stack([cache[t] for t in texts]).astype(np.float32)

# ---------------------------------------------------------------------
# Loading data
# ---------------------------------------------------------------------

def load_records(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Failed to parse JSON in {path} at line {lineno}: {exc}"
                ) from exc
            md = obj.get("metadata", {})

            records.append({
                "id": str(obj.get("id")),
                "text": str(obj["text"]),
                "prev_text": obj.get("prev_text") if isinstance(obj.get("prev_text"), str) else "",
                "sentiment": str(md.get("sentiment")),
                "negation": bool(md.get("negation")),
                "subject": str(md.get("subject")),
                "subject_binary": bool(md.get("subject") in SUBJECT_TRUE_SET),
                "addressed_previous": bool(md.get("addressed_previous")),
            })

    if not records:
        raise RuntimeError("No valid records loaded")

    print(f"Loaded {len(records)} records")
    return records


def load_constructiveness_records(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Failed to parse JSON in {path} at line {lineno}: {exc}"
                ) from exc
            md = obj.get("metadata", {})

            constructiveness_raw = str(md.get("constructiveness"))
            non_constructive_subtype = md.get("non_constructive_subtype")

            label: str
            if constructiveness_raw == "constructive_neutral":
                label = "constructive_neutral"
            elif isinstance(non_constructive_subtype, str) and non_constructive_subtype.strip():
                label = non_constructive_subtype.strip()
            elif constructiveness_raw:
                label = constructiveness_raw
            else:
                label = "unknown"
            records.append(
                {
                    "id": str(obj.get("id")),
                    "text": str(obj["text"]),
                    "prev_text": obj.get("prev_text") if isinstance(obj.get("prev_text"), str) else "",
                    "constructiveness_label": label,
                    "constructiveness_raw": constructiveness_raw,
                    "non_constructive_subtype": non_constructive_subtype,
                }
            )

    if not records:
        raise RuntimeError("No constructiveness records loaded")

    print(f"Loaded {len(records)} constructiveness rows")
    return records

# ---------------------------------------------------------------------
# Modeling
# ---------------------------------------------------------------------

def build_logit() -> LogisticRegression:
    return LogisticRegression(
        solver="liblinear",
        penalty="l2",
        C=1.0,
        max_iter=500,
        random_state=42,
    )

def train_binary(
    df: pd.DataFrame,
    y_col: str,
    feature_cols: List[str],
    model_path: Path,
    encoder_path: Path | None,
    pred_path: Path,
    *,
    posneg: bool = False,
) -> List[Dict[str, Any]]:
    X = df[feature_cols].to_numpy()
    y_raw = df[y_col].to_numpy()

    if y_raw.dtype == bool:
        y = y_raw.astype(int)
        le = None
        class_names = ["False", "True"]
    else:
        le = LabelEncoder()
        y = le.fit_transform(y_raw)
        class_names = list(le.classes_)

    if len(np.unique(y)) < 2:
        raise RuntimeError(f"{y_col}: only one class present")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    clf = build_logit()
    clf.fit(X_tr, y_tr)

    y_hat = clf.predict(X_te)
    print(f"\n[{y_col}] accuracy = {accuracy_score(y_te, y_hat):.3f}")
    print(classification_report(y_te, y_hat, target_names=class_names))

    joblib.dump(clf, model_path)
    if le and encoder_path:
        joblib.dump(le, encoder_path)

    probs = clf.predict_proba(X)
    pred_idx = np.argmax(probs, axis=1)

    if le:
        pred_lbl = le.inverse_transform(pred_idx)
    else:
        pred_lbl = pred_idx.astype(bool)

    rows: List[Dict[str, Any]] = []
    false_pos: List[Dict[str, Any]] = []
    false_neg: List[Dict[str, Any]] = []
    for i, row in enumerate(df.itertuples()):
        out = {
            "id": row.id,
            "text": row.text,
            f"{y_col}_gt": bool(row._asdict()[y_col]) if isinstance(row._asdict()[y_col], (bool, np.bool_)) else row._asdict()[y_col],
            f"{y_col}_pred": bool(pred_lbl[i]) if isinstance(pred_lbl[i], (bool, np.bool_)) else pred_lbl[i],
            f"{y_col}_probs": {
                str(class_names[j]): float(probs[i, j]) for j in range(len(class_names))
            },
        }

        if posneg and le:
            cls = list(le.classes_)
            out[f"{y_col}_score"] = float(
                probs[i, cls.index("positive")] - probs[i, cls.index("negative")]
            )

        rows.append(out)

        true_label = row._asdict()[y_col]
        true_name = label_to_class_name(true_label)
        pred_name = label_to_class_name(pred_lbl[i])

        try:
            pred_idx = class_names.index(pred_name)
            pred_prob = float(probs[i, pred_idx])
        except ValueError:
            pred_idx = None
            pred_prob = None

        try:
            true_idx = class_names.index(true_name)
            true_prob = float(probs[i, true_idx])
        except ValueError:
            true_idx = None
            true_prob = None

        if true_name != pred_name:
            if pred_prob is not None:
                false_pos.append(
                    {
                        "id": row.id,
                        "text": row.text,
                        "prev_text": row.prev_text,
                        "true_label": true_label,
                        "pred_label": pred_lbl[i],
                        "pred_prob": pred_prob,
                        "true_prob": true_prob,
                        "score": pred_prob,
                    }
                )

            if true_prob is not None:
                false_neg.append(
                    {
                        "id": row.id,
                        "text": row.text,
                        "prev_text": row.prev_text,
                        "true_label": true_label,
                        "pred_label": pred_lbl[i],
                        "pred_prob": pred_prob,
                        "true_prob": true_prob,
                        "score": 1.0 - true_prob,
                    }
                )

    write_jsonl(pred_path, rows)
    false_pos = sorted(false_pos, key=lambda r: r["score"], reverse=True)[:20]
    false_neg = sorted(false_neg, key=lambda r: r["score"], reverse=True)[:20]

    return rows, {"false_positives": false_pos, "false_negatives": false_neg}

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT_JSONL)
    parser.add_argument("--out-parquet", type=Path, default=OUTPUT_PARQUET)
    parser.add_argument("--cache", type=Path, default=EMBED_CACHE)
    parser.add_argument(
        "--constructiveness-input",
        type=Path,
        default=CONSTRUCTIVENESS_JSONL,
        help="Path to constructiveness annotations",
    )
    parser.add_argument(
        "--constructiveness-out-parquet",
        type=Path,
        default=CONSTRUCTIVENESS_PARQUET,
        help="Destination for constructiveness training features",
    )
    parser.add_argument(
        "--debug",
        type=Path,
        help="Write a combined JSON file with predictions for each model",
    )
    args = parser.parse_args()

    debug_payload: Dict[str, Any] | None = {} if args.debug else None

    records = load_records(args.input)

    texts = [r["text"] for r in records]
    prevs = [r["prev_text"] for r in records]

    embedder = load_embedder()
    emb_all = embed_with_cache(embedder, texts + prevs, args.cache)

    emb_text = emb_all[: len(texts)]
    emb_prev = emb_all[len(texts) :]

    prod = emb_text * emb_prev

    df = pd.DataFrame(records)

    emb_df = pd.DataFrame(
        emb_text, columns=[f"emb_{i}" for i in range(emb_text.shape[1])]
    )
    prod_df = pd.DataFrame(prod, columns=[f"prod_{i}" for i in range(prod.shape[1])])
    df = pd.concat([df, emb_df, prod_df], axis=1)

    df.to_parquet(args.out_parquet, index=False)
    print(f"Saved parquet to {args.out_parquet}")

    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    prod_cols = [c for c in df.columns if c.startswith("prod_")]

    # 1) sentiment
    df_sent = df[df["sentiment"].isin(["positive", "negative", "neutral"])].copy()
    sent_rows, sent_errors = train_binary(
        df_sent,
        "sentiment",
        emb_cols,
        SENTIMENT_MODEL,
        SENTIMENT_ENCODER,
        SENTIMENT_PRED,
        posneg=True,
    )

    if debug_payload is not None:
        debug_payload["sentiment"] = {
            "predictions": sent_rows,
            **sent_errors,
        }

    # 2) negation
    neg_rows, neg_errors = train_binary(
        df,
        "negation",
        emb_cols,
        NEGATION_MODEL,
        None,
        NEGATION_PRED,
    )

    if debug_payload is not None:
        debug_payload["negation"] = {
            "predictions": neg_rows,
            **neg_errors,
        }

    # 3) subject multiclass (include an "other" bucket for remaining rows)
    df_subj = df.copy()
    df_subj["subject"] = df_subj["subject"].where(
        df_subj["subject"].isin(SUBJECT_TRUE_SET), SUBJECT_OTHER_LABEL
    )

    subj_rows, subj_errors = train_binary(
        df_subj,
        "subject",
        emb_cols,
        SUBJECT_MODEL,
        SUBJECT_ENCODER,
        SUBJECT_PRED,
    )

    if debug_payload is not None:
        debug_payload["subject"] = {
            "predictions": subj_rows,
            **subj_errors,
        }

    # 4) addressed_previous — DROP missing prev_text
    df_addr = df[df["prev_text"].str.strip() != ""].copy()
    print(f"[addressed_previous] training on {len(df_addr)} rows")
    addr_rows, addr_errors = train_binary(
        df_addr,
        "addressed_previous",
        emb_cols + prod_cols,
        ADDRESSED_MODEL,
        None,
        ADDRESSED_PRED,
    )

    if debug_payload is not None:
        debug_payload["addressed_previous"] = {
            "predictions": addr_rows,
            **addr_errors,
        }

    # 5) constructiveness
    constructiveness_records = load_constructiveness_records(args.constructiveness_input)
    constructiveness_texts = [r["text"] for r in constructiveness_records]
    constructiveness_prevs = [r["prev_text"] for r in constructiveness_records]

    emb_constructiveness_all = embed_with_cache(
        embedder, constructiveness_texts + constructiveness_prevs, args.cache
    )
    emb_constructiveness_text = emb_constructiveness_all[: len(constructiveness_texts)]
    emb_constructiveness_prev = emb_constructiveness_all[len(constructiveness_texts) :]
    prod_constructiveness = emb_constructiveness_text * emb_constructiveness_prev

    df_constructiveness = pd.DataFrame(constructiveness_records)
    emb_constructiveness_df = pd.DataFrame(
        emb_constructiveness_text,
        columns=[f"emb_{i}" for i in range(emb_constructiveness_text.shape[1])],
    )
    prod_constructiveness_df = pd.DataFrame(
        prod_constructiveness,
        columns=[f"prod_{i}" for i in range(prod_constructiveness.shape[1])],
    )

    df_constructiveness = pd.concat(
        [df_constructiveness, emb_constructiveness_df, prod_constructiveness_df],
        axis=1,
    )

    df_constructiveness.to_parquet(args.constructiveness_out_parquet, index=False)
    print(f"Saved constructiveness parquet to {args.constructiveness_out_parquet}")

    cons_emb_cols = [c for c in df_constructiveness.columns if c.startswith("emb_")]
    cons_prod_cols = [c for c in df_constructiveness.columns if c.startswith("prod_")]

    cons_rows, cons_errors = train_binary(
        df_constructiveness,
        "constructiveness_label",
        cons_emb_cols + cons_prod_cols,
        CONSTRUCTIVENESS_MODEL,
        CONSTRUCTIVENESS_ENCODER,
        CONSTRUCTIVENESS_PRED,
    )

    if debug_payload is not None:
        debug_payload["constructiveness"] = {
            "predictions": cons_rows,
            **cons_errors,
        }

    if args.debug and debug_payload is not None:
        args.debug.parent.mkdir(parents=True, exist_ok=True)
        with args.debug.open("w", encoding="utf-8") as f:
            json.dump(json_safe(debug_payload), f, ensure_ascii=False, indent=2)
        print(f"Saved debug predictions to {args.debug}")

    print("\nDone.")

if __name__ == "__main__":
    main()
