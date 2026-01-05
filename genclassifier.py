#!/usr/bin/env python3
"""
1. Load bod_meeting_comments.jsonl (from the generation script).
2. Embed all `text` fields using avsolatorio/GIST-Embedding-v0.
3. Save to Parquet (one row per comment; embedding dims as columns).
4. Train an XGBoost classifier on the embeddings to predict `target_sentiment`.
5. Save the trained classifier + label encoder to disk.
6. Save a JSONL file with:
   - training data: id, text, target_sentiment (GT), predicted_sentiment
   - transcript3revised: id, text (content), target_sentiment (None), predicted_sentiment
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib
from xgboost import XGBClassifier


INPUT_JSONL = Path("bod_meeting_comments.jsonl")
OUTPUT_PARQUET = Path("bod_meeting_comments_with_embeddings.parquet")

MODEL_PATH = Path("xgb_target_sentiment_model.joblib")
ENCODER_PATH = Path("xgb_target_sentiment_label_encoder.joblib")
PREDICTIONS_JSONL = Path("bod_meeting_comments_predictions.jsonl")

TRANSCRIPT_PATH = Path("generated_transcripts/transcript3revised.json")

# Switched to GIST embeddings
EMBED_MODEL_NAME = "avsolatorio/GIST-Embedding-v0"


def load_comments(jsonl_path: Path):
    texts = []
    target_sentiments = []
    records = []

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get("text", "")
            params = obj.get("params", {})
            target_sentiment = params.get("target_sentiment")

            texts.append(text)
            target_sentiments.append(target_sentiment)

            records.append({
                "id": obj.get("id"),
                "text": text,
                "target_sentiment": target_sentiment,
                "params": params,
            })

    return records, texts, target_sentiments


def get_embed_model():
    """Load and return the shared embedding model (GIST)."""
    print(f"Loading embedding model: {EMBED_MODEL_NAME} ...")
    model = SentenceTransformer(EMBED_MODEL_NAME)
    return model


def embed_texts(model: SentenceTransformer, texts):
    print(f"Embedding {len(texts)} texts...")
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)
    return np.asarray(embeddings)


def build_dataframe(records, embeddings):
    # embeddings: (n_samples, dim)
    n_samples, dim = embeddings.shape
    print(f"Embeddings shape: {embeddings.shape}")

    df = pd.DataFrame(records)
    # Create one column per embedding dimension
    emb_df = pd.DataFrame(
        embeddings,
        columns=[f"emb_{i}" for i in range(dim)]
    )

    df = pd.concat([df, emb_df], axis=1)
    return df


def save_parquet(df, path: Path):
    print(f"Saving DataFrame with shape {df.shape} to {path} ...")
    df.to_parquet(path, index=False)
    print("Saved.")


def train_xgboost(df):
    """
    Train an XGBoost classifier on the embedding columns to predict target_sentiment.
    """
    # Features = all emb_* columns
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    X = df[emb_cols].values
    y_raw = df["target_sentiment"].values

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        eval_metric="mlogloss",
        n_jobs=-1,
        tree_method="hist",  # CPU-friendly, fast
        random_state=42,
    )

    print("Training XGBoost classifier...")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nXGBoost accuracy: {acc:.3f}\n")

    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Return for saving
    return clf, le


def save_predictions_jsonl(df: pd.DataFrame,
                           clf,
                           le: LabelEncoder,
                           path: Path):
    """
    For every row in df, predict sentiment and write:
      { "id", "text", "target_sentiment", "predicted_sentiment" }
    as JSONL.
    Overwrites `path` if it exists.
    """
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    X_full = df[emb_cols].values

    print(f"Predicting for {X_full.shape[0]} training samples...")
    y_pred_encoded = clf.predict(X_full)
    y_pred = le.inverse_transform(y_pred_encoded)

    print(f"Saving training predictions JSONL to {path} ...")
    with path.open("w", encoding="utf-8") as f:
        for rec_id, text, gt, pred in zip(
            df["id"],
            df["text"],
            df["target_sentiment"],
            y_pred,
        ):
            obj = {
                "id": rec_id,
                "text": text,
                "target_sentiment": gt,
                "predicted_sentiment": pred,
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print("Training predictions saved.")


def predict_for_transcript(transcript_path: Path,
                           clf,
                           le: LabelEncoder,
                           predictions_path: Path,
                           model: SentenceTransformer):
    """
    Load transcript3revised.json, run predictions on each entry's `content`,
    and append to predictions_path as JSONL lines with:
      { "id", "text", "target_sentiment": None, "predicted_sentiment": ... }
    """
    if not transcript_path.exists():
        print(f"Transcript file not found: {transcript_path} (skipping transcript predictions)")
        return

    print(f"Loading transcript from {transcript_path} ...")
    with transcript_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    transcript = data.get("transcript", [])
    contents = [entry.get("content", "") for entry in transcript]

    if not contents:
        print("No `content` fields found in transcript (skipping).")
        return

    print(f"Embedding {len(contents)} transcript contents using {EMBED_MODEL_NAME} ...")
    embeddings = model.encode(contents, batch_size=64, show_progress_bar=True)
    X = np.asarray(embeddings)

    print(f"Predicting for {X.shape[0]} transcript samples...")
    y_pred_encoded = clf.predict(X)
    y_pred = le.inverse_transform(y_pred_encoded)

    print(f"Appending transcript predictions to {predictions_path} ...")
    with predictions_path.open("a", encoding="utf-8") as f:
        for idx, (entry, text, pred) in enumerate(zip(transcript, contents, y_pred)):
            obj = {
                "id": f"transcript3revised_{idx}",
                "speaker": entry.get("speaker"),
                "agenda": entry.get("agenda"),
                "text": text,  # this is the `content`
                "target_sentiment": None,  # no ground truth
                "predicted_sentiment": pred,
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print("Transcript predictions appended.")


def main():
    if not INPUT_JSONL.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_JSONL}")

    # Shared embedding model (GIST)
    embed_model = get_embed_model()

    records, texts, target_sentiments = load_comments(INPUT_JSONL)
    print(f"Loaded {len(records)} records from {INPUT_JSONL}")

    embeddings = embed_texts(embed_model, texts)
    df = build_dataframe(records, embeddings)

    save_parquet(df, OUTPUT_PARQUET)

    clf, le = train_xgboost(df)

    # Save model and label encoder
    print(f"Saving model to {MODEL_PATH} ...")
    joblib.dump(clf, MODEL_PATH)
    print(f"Saving label encoder to {ENCODER_PATH} ...")
    joblib.dump(le, ENCODER_PATH)
    print("Model and label encoder saved.")

    # Save predictions for training data
    save_predictions_jsonl(df, clf, le, PREDICTIONS_JSONL)

    # Also run predictions for transcript3revised.json (no GT, so target_sentiment=None)
    predict_for_transcript(TRANSCRIPT_PATH, clf, le, PREDICTIONS_JSONL, embed_model)


if __name__ == "__main__":
    main()
