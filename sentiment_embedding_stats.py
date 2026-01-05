#!/usr/bin/env python3
"""Compute sentiment embedding statistics for board meeting passages and validation samples.

The script expects the follow-up sentiment dataset produced by ``genclassifierpairs.py``:
- ``bod_meeting_passages_with_embeddings.parquet`` contains embedding columns (``emb_*``)
  and metadata, including ``id``.
- ``bod_meeting_passages_predictions.jsonl`` carries sentiments keyed by ``id``
  (``predicted_sentiment`` or ``target_sentiment``).

It will:
1) Merge embeddings with sentiments and calculate per-sentiment mean/std vectors.
2) Embed ``valtest.json`` entries with the same Alibaba GTE model and compute their
   per-sentiment mean/std vectors.
3) Report cosine distances between each dataset's sentiment centroids (within and
   across datasets).
4) Report, per embedding dimension, how many standard deviations each valtest
   sentiment mean deviates from the BoD mean (overall and per sentiment subset).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_distances

EMBED_MODEL_NAME = "Alibaba-NLP/gte-multilingual-base"

Sentiment = str


@dataclass
class GroupStats:
    mean: np.ndarray
    std: np.ndarray
    count: int

    def to_jsonable(self) -> dict[str, object]:
        return {
            "count": self.count,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }


def _standardize_sentiment(value: object) -> Sentiment | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    mapping = {
        "pos": "positive",
        "positive": "positive",
        "neg": "negative",
        "negative": "negative",
        "neu": "neutral",
        "neutral": "neutral",
    }
    return mapping.get(cleaned)


def _extract_embedding_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    if emb_cols:
        emb_cols = sorted(emb_cols, key=lambda c: int(c.split("_")[1]))
        return df, emb_cols

    if "embedding" in df.columns:
        emb_values = df["embedding"].apply(np.asarray)
        matrix = np.stack(emb_values.values)
        emb_cols = [f"emb_{i}" for i in range(matrix.shape[1])]
        emb_df = pd.DataFrame(matrix, columns=emb_cols, index=df.index)
        df = pd.concat([df.drop(columns=["embedding"]), emb_df], axis=1)
        return df, emb_cols

    raise ValueError("Embedding columns not found (expected emb_* or embedding column).")


def load_bod_embeddings(parquet_path: Path) -> tuple[pd.DataFrame, list[str]]:
    if not parquet_path.exists():
        raise FileNotFoundError(f"Embedding parquet not found: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    if "id" not in df.columns:
        raise ValueError("Parquet file is missing 'id' column.")
    df["id"] = df["id"].astype(str)
    df, emb_cols = _extract_embedding_columns(df)
    return df, emb_cols


def load_predictions(predictions_path: Path) -> pd.DataFrame:
    if not predictions_path.exists():
        raise FileNotFoundError(f"Predictions JSONL not found: {predictions_path}")

    df = pd.read_json(predictions_path, lines=True)
    if "id" not in df.columns:
        raise ValueError("Predictions file is missing 'id' column.")

    df["id"] = df["id"].astype(str)
    sentiment_col = None
    for cand in ("predicted_sentiment", "target_sentiment"):
        if cand in df.columns:
            sentiment_col = cand
            break

    if sentiment_col is None:
        raise ValueError(
            "Predictions file must include 'predicted_sentiment' or 'target_sentiment'."
        )

    df["sentiment"] = df[sentiment_col].apply(_standardize_sentiment)
    df = df[df["sentiment"].notna()].copy()
    return df[["id", "sentiment"]]


def merge_embeddings_and_predictions(
    embeddings: pd.DataFrame, predictions: pd.DataFrame
) -> pd.DataFrame:
    merged = embeddings.merge(predictions, on="id", how="inner")
    if merged.empty:
        raise ValueError("No overlap between embeddings and predictions on 'id'.")
    return merged


def compute_group_stats(df: pd.DataFrame, embed_cols: Sequence[str]) -> dict[str, GroupStats]:
    stats: dict[str, GroupStats] = {}
    all_matrix = df[embed_cols].to_numpy(dtype=float)
    stats["overall"] = GroupStats(
        mean=np.mean(all_matrix, axis=0),
        std=np.std(all_matrix, axis=0, ddof=0),
        count=int(len(df)),
    )

    for sentiment, group in df.groupby("sentiment"):
        matrix = group[embed_cols].to_numpy(dtype=float)
        stats[sentiment] = GroupStats(
            mean=np.mean(matrix, axis=0),
            std=np.std(matrix, axis=0, ddof=0),
            count=int(len(group)),
        )
    if len(stats) == 1:
        raise ValueError("No sentiment groups found in data.")
    return stats


def embed_valtest_entries(
    valtest_path: Path, batch_size: int, show_progress: bool
) -> tuple[pd.DataFrame, list[str]]:
    if not valtest_path.exists():
        raise FileNotFoundError(f"valtest file not found: {valtest_path}")

    with valtest_path.open("r", encoding="utf-8") as f:
        val_data = json.load(f)

    if not isinstance(val_data, list):
        raise ValueError("valtest JSON must be a list of objects with content and target_sentiment.")

    records: list[dict[str, object]] = []
    texts: list[str] = []
    for idx, obj in enumerate(val_data):
        content = obj.get("content") if isinstance(obj, Mapping) else None
        target = obj.get("target_sentiment") if isinstance(obj, Mapping) else None
        normalized = _standardize_sentiment(target)
        if not isinstance(content, str) or not normalized:
            continue
        record_id = str(obj.get("id", idx))
        records.append({"id": record_id, "content": content, "sentiment": normalized})
        texts.append(content)

    if not records:
        raise ValueError("No valid entries found in valtest JSON.")

    print(f"Embedding {len(records)} valtest rows with {EMBED_MODEL_NAME} ...")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        EMBED_MODEL_NAME,
        trust_remote_code=True,
    )
    embeddings = model.encode(
        texts, batch_size=batch_size, show_progress_bar=show_progress
    ).astype(np.float32)

    emb_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
    emb_df = pd.DataFrame(embeddings, columns=emb_cols)
    val_df = pd.DataFrame(records)
    val_df = pd.concat([val_df, emb_df], axis=1)
    return val_df, emb_cols


def cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    return float(cosine_distances(vec_a.reshape(1, -1), vec_b.reshape(1, -1))[0, 0])


def compute_cross_dataset_distances(
    bod_means: Mapping[str, np.ndarray], valtest_means: Mapping[str, np.ndarray]
) -> dict[str, float]:
    distances: dict[str, float] = {}
    for sentiment, val_vec in valtest_means.items():
        if sentiment == "overall":
            continue
        bod_vec = bod_means.get(sentiment)
        if bod_vec is None:
            continue
        distances[f"valtest_{sentiment}_to_bod_{sentiment}"] = cosine_distance(
            val_vec, bod_vec
        )
    return distances


def compute_within_dataset_distances(means: Mapping[str, np.ndarray]) -> dict[str, float]:
    sentiments = sorted(sent for sent in means.keys() if sent != "overall")
    distances: dict[str, float] = {}
    for i, left in enumerate(sentiments):
        for right in sentiments[i + 1 :]:
            distances[f"{left}_to_{right}"] = cosine_distance(means[left], means[right])
    return distances


def compute_z_scores(
    val_means: Mapping[str, np.ndarray],
    bod_means: Mapping[str, np.ndarray],
    bod_stds: Mapping[str, np.ndarray],
) -> dict[str, dict[str, list[float]]]:
    z_scores: dict[str, dict[str, list[float]]] = {}

    comparisons = [("overall", bod_means.get("overall"), bod_stds.get("overall"))]
    for sentiment in ("positive", "neutral", "negative"):
        comparisons.append(
            (f"vs_{sentiment}", bod_means.get(sentiment), bod_stds.get(sentiment))
        )

    for label, ref_mean, ref_std in comparisons:
        if ref_mean is None or ref_std is None:
            continue
        comp_scores: dict[str, list[float]] = {}
        for val_sent, val_mean in val_means.items():
            if val_sent == "overall":
                continue
            if val_mean.shape != ref_mean.shape:
                raise ValueError(
                    "Embedding dimension mismatch between valtest means and BoD reference means."
                )
            with np.errstate(divide="ignore", invalid="ignore"):
                z = (val_mean - ref_mean) / ref_std
            z = np.where(np.isfinite(z), z, np.nan)
            comp_scores[val_sent] = z.tolist()
        if comp_scores:
            z_scores[label] = comp_scores

    return z_scores


def compute_signed_mean_distance(stats: Mapping[str, GroupStats]) -> np.ndarray:
    positive = stats.get("positive")
    negative = stats.get("negative")
    if positive is None or negative is None:
        raise ValueError("Both positive and negative sentiment groups are required.")

    if positive.mean.shape != negative.mean.shape:
        raise ValueError("Positive and negative embeddings must share the same shape.")

    diff = positive.mean - negative.mean
    scale = np.sqrt(np.square(positive.std) + np.square(negative.std))
    with np.errstate(divide="ignore", invalid="ignore"):
        signed_distance = diff / scale
    signed_distance = np.where(np.isfinite(signed_distance), signed_distance, np.nan)
    return signed_distance


def build_signed_distance_rankings(
    bod_stats: Mapping[str, GroupStats],
    val_stats: Mapping[str, GroupStats],
    embed_cols: Sequence[str],
) -> list[dict[str, object]]:
    bod_signed = compute_signed_mean_distance(bod_stats)
    val_signed = compute_signed_mean_distance(val_stats)

    if bod_signed.shape != val_signed.shape or bod_signed.shape[0] != len(embed_cols):
        raise ValueError("Embedding dimension mismatch when computing signed distances.")

    product = bod_signed * val_signed

    rankings: list[dict[str, object]] = []
    for idx, name in enumerate(embed_cols):
        rankings.append(
            {
                "dimension": name,
                "bod_signed_distance": float(bod_signed[idx]),
                "valtest_signed_distance": float(val_signed[idx]),
                "product": float(product[idx]),
            }
        )

    rankings.sort(
        key=lambda row: (
            np.isnan(row["product"]),
            -row["product"] if not np.isnan(row["product"]) else float("inf"),
        )
    )
    return rankings


def build_report(
    bod_stats: Mapping[str, GroupStats],
    val_stats: Mapping[str, GroupStats],
    cross_distances: Mapping[str, float],
    bod_within: Mapping[str, float],
    val_within: Mapping[str, float],
    z_scores: Mapping[str, Mapping[str, list[float]]],
    signed_distance_rankings: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "bod_stats": {k: v.to_jsonable() for k, v in bod_stats.items()},
        "valtest_stats": {k: v.to_jsonable() for k, v in val_stats.items()},
        "cosine_distances": {
            "valtest_to_bod": cross_distances,
            "bod_within": bod_within,
            "valtest_within": val_within,
        },
        "valtest_z_scores_vs_bod": z_scores,
        "positive_negative_signed_distance_products": signed_distance_rankings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bod-embeddings",
        type=Path,
        default=Path("bod_meeting_passages_with_embeddings.parquet"),
        help="Parquet file with embedding columns (emb_*) and sentiment metadata.",
    )
    parser.add_argument(
        "--bod-predictions",
        type=Path,
        default=Path("bod_meeting_passages_predictions.jsonl"),
        help="JSONL file with predicted_sentiment or target_sentiment keyed by id.",
    )
    parser.add_argument(
        "--valtest",
        type=Path,
        default=Path("valtest.json"),
        help="JSON file containing validation entries with content and target_sentiment.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("sentiment_embedding_stats_report.json"),
        help="Path to write the JSON report.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for valtest embedding.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the embedding progress bar for valtest encoding.",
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

    args = parser.parse_args()

    bod_embeddings, embed_cols = load_bod_embeddings(args.bod_embeddings)
    bod_predictions = load_predictions(args.bod_predictions)
    bod_df = merge_embeddings_and_predictions(bod_embeddings, bod_predictions)
    bod_text_col = bod_df.get("text")
    if bod_text_col is None:
        bod_text_col = bod_df.get("content")
    if bod_text_col is None:
        bod_text_col = pd.Series("", index=bod_df.index)
    bod_df["char_length"] = bod_text_col.astype(str).str.len()
    if args.min_length is not None or args.max_length is not None:
        before = len(bod_df)
        mask = pd.Series(True, index=bod_df.index)
        if args.min_length is not None:
            mask &= bod_df["char_length"] >= args.min_length
        if args.max_length is not None:
            mask &= bod_df["char_length"] <= args.max_length
        bod_df = bod_df.loc[mask].copy()
        print(
            f"Applied length filter (min={args.min_length}, max={args.max_length}) to BoD rows: "
            f"kept {len(bod_df)} of {before}."
        )

    print(
        f"Loaded {len(bod_df)} BoD rows with embeddings and sentiments; "
        f"embedding dims: {len(embed_cols)}"
    )

    bod_stats = compute_group_stats(bod_df, embed_cols)

    val_df, val_embed_cols = embed_valtest_entries(
        args.valtest, batch_size=args.batch_size, show_progress=not args.no_progress
    )
    val_df["char_length"] = val_df["content"].astype(str).str.len()
    if args.min_length is not None or args.max_length is not None:
        before = len(val_df)
        mask = pd.Series(True, index=val_df.index)
        if args.min_length is not None:
            mask &= val_df["char_length"] >= args.min_length
        if args.max_length is not None:
            mask &= val_df["char_length"] <= args.max_length
        val_df = val_df.loc[mask].copy()
        print(
            f"Applied length filter (min={args.min_length}, max={args.max_length}) to valtest rows: "
            f"kept {len(val_df)} of {before}."
        )
    if val_embed_cols != embed_cols:
        raise ValueError(
            "Embedding dimensions between BoD dataset and valtest do not match."
        )

    val_stats = compute_group_stats(val_df, embed_cols)

    bod_means = {k: v.mean for k, v in bod_stats.items()}
    val_means = {k: v.mean for k, v in val_stats.items()}
    bod_stds = {k: v.std for k, v in bod_stats.items()}

    cross_distances = compute_cross_dataset_distances(bod_means, val_means)
    bod_within = compute_within_dataset_distances(bod_means)
    val_within = compute_within_dataset_distances(val_means)

    z_scores = compute_z_scores(val_means, bod_means, bod_stds)

    signed_distance_rankings = build_signed_distance_rankings(
        bod_stats, val_stats, embed_cols
    )

    report = build_report(
        bod_stats=bod_stats,
        val_stats=val_stats,
        cross_distances=cross_distances,
        bod_within=bod_within,
        val_within=val_within,
        z_scores=z_scores,
        signed_distance_rankings=signed_distance_rankings,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Report written to {args.output}")

    if signed_distance_rankings:
        print("\nPositive vs. negative signed distance products (top 10):")
        for row in signed_distance_rankings[:10]:
            print(
                f"  {row['dimension']}: bod={row['bod_signed_distance']:.4f}, "
                f"valtest={row['valtest_signed_distance']:.4f}, "
                f"product={row['product']:.4f}"
            )

    if cross_distances:
        print("\nCosine distance (valtest to BoD per sentiment):")
        for key, value in cross_distances.items():
            print(f"  {key}: {value:.6f}")

    if bod_within:
        print("\nCosine distance within BoD means:")
        for key, value in bod_within.items():
            print(f"  {key}: {value:.6f}")

    if val_within:
        print("\nCosine distance within valtest means:")
        for key, value in val_within.items():
            print(f"  {key}: {value:.6f}")


if __name__ == "__main__":
    main()
