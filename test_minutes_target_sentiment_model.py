"""
Small test helper that applies the minutes-specific target sentiment model to
selected sentence embeddings stored in ``sentence_embeddings_with_clusters.parquet``.

The XGBoost model at ``xgb_target_sentiment_model_minutes.joblib`` was trained
on 768-dimensional sentence embeddings generated with the
``SENTIMENT_SENTENCE_MODEL`` (default: ``avsolatorio/GIST-Embedding-v0``). If
you instead point the test at embeddings built via ``genembeds.py`` (which uses
``text-embedding-3-large`` and produces 3,072-d vectors), either regenerate the
Parquet with the SentenceTransformer model or retrain the minutes model on the
3,072-d OpenAI vectors.

Example:
    python test_minutes_target_sentiment_model.py \
        --rows 0 1 \
        --parquet sentence_embeddings_with_clusters.parquet \
        --model xgb_target_sentiment_model_minutes.joblib \
        --encoder xgb_target_sentiment_label_encoder_minutes.joblib
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import joblib
import numpy as np
import pandas as pd


DEFAULT_PARQUET = Path("sentence_embeddings_with_clusters.parquet")
DEFAULT_MODEL = Path("xgb_target_sentiment_model_minutes.joblib")
DEFAULT_ENCODER = Path("xgb_target_sentiment_label_encoder_minutes.joblib")


def load_embeddings(parquet_path: Path, row_indices: Sequence[int]) -> Dict[int, np.ndarray]:
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    df = pd.read_parquet(parquet_path, columns=["row_index", "embedding"])
    subset = df[df["row_index"].isin(row_indices)].set_index("row_index")

    missing = set(row_indices) - set(subset.index)
    if missing:
        missing_str = ", ".join(str(idx) for idx in sorted(missing))
        raise ValueError(f"Missing row_index values in parquet: {missing_str}")

    embeddings: Dict[int, np.ndarray] = {}
    for row_index, row in subset.iterrows():
        vector = np.asarray(row["embedding"], dtype=np.float32)
        embeddings[int(row_index)] = vector

    return embeddings


def load_minutes_sentiment_model(model_path: Path, encoder_path: Path):
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Minutes sentiment model not found at {model_path}. "
            "Pass --model to point at xgb_target_sentiment_model_minutes.joblib"
        )
    if not encoder_path.is_file():
        raise FileNotFoundError(
            f"Minutes label encoder not found at {encoder_path}. "
            "Pass --encoder to point at xgb_target_sentiment_label_encoder_minutes.joblib"
        )

    model = joblib.load(model_path)
    encoder = joblib.load(encoder_path)
    return model, encoder


def validate_embedding_dimensions(
    model, embeddings: Dict[int, np.ndarray], parquet_path: Path
) -> None:
    expected_dim = getattr(model, "n_features_in_", None)
    if expected_dim is None:
        return

    dims = {embedding.shape[0] for embedding in embeddings.values()}
    if len(dims) != 1:
        raise ValueError(
            f"Inconsistent embedding dimensions {sorted(dims)} detected in {parquet_path}"
        )

    (embedding_dim,) = dims
    if embedding_dim != expected_dim:
        raise ValueError(
            "Embedding dimension mismatch: model expects "
            f"{expected_dim} features but {parquet_path} provides {embedding_dim}. "
            "Regenerate sentence_embeddings_with_clusters.parquet with the "
            "SENTIMENT_SENTENCE_MODEL (default 768-d SentenceTransformer) or retrain "
            "xgb_target_sentiment_model_minutes.joblib on the 3,072-d OpenAI embeddings "
            "from genembeds.py."
        )


def predict_minutes_sentiment(model, encoder, embeddings: Dict[int, np.ndarray]):
    ordered_indices = sorted(embeddings)
    matrix = np.vstack([embeddings[idx] for idx in ordered_indices])

    numeric_preds = model.predict(matrix)
    labels = encoder.inverse_transform(numeric_preds)

    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(matrix)

    results = []
    for pos, row_index in enumerate(ordered_indices):
        item = {"row_index": row_index, "predicted_label": str(labels[pos])}
        if proba is not None:
            label_probs = {
                str(label): float(proba[pos, cls_idx])
                for cls_idx, label in enumerate(encoder.classes_)
            }
            item["probabilities"] = label_probs
        results.append(item)

    return results


def parse_row_indices(values: Iterable[str]) -> List[int]:
    indices: List[int] = []
    for value in values:
        try:
            indices.append(int(value))
        except ValueError as exc:  # pragma: no cover - defensive guard
            raise argparse.ArgumentTypeError(f"Invalid row index: {value}") from exc
    if not indices:
        raise argparse.ArgumentTypeError("At least one row index is required")
    return indices


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run minutes target sentiment predictions on selected embeddings.")
    parser.add_argument("--rows", nargs="+", default=(0, 1), help="row_index values to score", type=int)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET, help="Path to embeddings parquet file")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to minutes XGBoost model joblib")
    parser.add_argument("--encoder", type=Path, default=DEFAULT_ENCODER, help="Path to minutes label encoder joblib")
    args = parser.parse_args(argv)

    row_indices = parse_row_indices([str(idx) for idx in args.rows])
    embeddings = load_embeddings(args.parquet, row_indices)
    model, encoder = load_minutes_sentiment_model(args.model, args.encoder)
    validate_embedding_dimensions(model, embeddings, args.parquet)
    results = predict_minutes_sentiment(model, encoder, embeddings)

    print(json.dumps({"predictions": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
