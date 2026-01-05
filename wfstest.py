"""
Compute an alternative weighted future sentiment score using the follow-up
classifier trained on paired board comments.

The script loads raw transcripts from ``generated_transcripts/raw_transcripts``
(similar to ``embed_merged2.py``), embeds each entry with the Alibaba GTE model,
and uses the binary logistic ``logit_target_sentiment_followup.joblib`` together
with its label encoder to score follow-up responses by default. Features mirror
the training pipeline in ``genclassifierpairs.py``: the follow-up embedding
alone feeds the classifier without concatenating elementwise products with the
target embedding, and embedding dimensions are filtered using the same
sentiment stats report when available. The previous XGBoost path can still be
invoked for experimentation via a command-line flag.

Candidate selection and weighting mirror ``embed_merged2.py``: walk forward
until the same speaker reappears or a block boundary is crossed, and weight
responses more heavily when the current speaker's name appears while dampening
references to other members. Each follow-up weight is further multiplied by the
``addressed_previous`` probability from the logistic regression model trained
on the larger addressed feature set (elementwise embedding differences from
``genclassifierpairs.py``), biasing the weighted average toward responses that
likely addressed the target entry.

Outputs:
- ``wfstest_predictions.jsonl`` capturing per-entry weighted scores for both the
  pair follow-up model and the original WFS statistic, plus the per-follow-up
  passages and sentiment scores that contributed to the follow-up metric,
  alongside the target passage content.
- ``wfstest_hist.png`` with overlaid histograms by importance and valence labels
  for both scoring approaches.

Passing ``--valtest`` switches the script to score standalone sentences from a
``valtest.json`` or line-delimited JSON file containing ``content`` and
``target_sentiment`` fields, saving both a histogram of predicted scores grouped
by the provided label and a scatter plot of predicted sentiment score versus
content length.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import SentenceTransformer

LOGIT_FOLLOWUP_MODEL_PATH = Path("logit_target_sentiment_followup.joblib")
LOGIT_FOLLOWUP_ENCODER_PATH = Path(
    "logit_target_sentiment_label_encoder_followup.joblib"
)
XGB_FOLLOWUP_MODEL_PATH = Path("xgb_target_sentiment_followup.joblib")
XGB_FOLLOWUP_ENCODER_PATH = Path("xgb_target_sentiment_label_encoder_followup.joblib")
ADDRESSED_MODEL_PATH = Path("logit_addressed_previous_followup.joblib")
ADDRESSED_ENCODER_PATH = Path("logit_addressed_previous_label_encoder_followup.joblib")
ORIGINAL_MODEL_PATH = Path("xgb_target_sentiment_model.joblib")
ORIGINAL_ENCODER_PATH = Path("xgb_target_sentiment_label_encoder.joblib")
SENTIMENT_STATS_REPORT_PATH = Path("sentiment_embedding_stats_report.json")
SENTIMENT_PRODUCT_THRESHOLD = 0.05
RAW_TRANSCRIPTS_DIR = Path("generated_transcripts") / "raw_transcripts"
DEFAULT_PREDICTIONS_PATH = Path("wfstest_predictions.jsonl")
DEFAULT_HIST_PATH = Path("wfstest_hist.png")
EMBED_MODEL_NAME = "Alibaba-NLP/gte-multilingual-base"
FUTURE_WINDOW = 5
NAME_PRESENT_WEIGHT = 1.5
NAME_ABSENT_WEIGHT = 0.5

WORD_RE = re.compile(r"[A-Za-z0-9]+")

ImportanceLabel = Optional[str]
ValenceLabel = Optional[str]


def _predict_label_probabilities(
    clf: Any, features: np.ndarray, *, which: str = "prob"
) -> Optional[np.ndarray]:
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(features)[0]
    if hasattr(clf, "predict"):
        return clf.predict(features, which=which)[0]
    return None


def _compute_sentiment_score(label_probs: Dict[str, float]) -> Tuple[str, int, float]:
    if not label_probs:
        return "unknown", 0, 0.0

    label = max(label_probs, key=label_probs.get)
    label_value = {"negative": -1, "neutral": 0, "positive": 1}.get(label, 0)

    pos_prob = float(label_probs.get("positive", 0.0))
    neg_prob = float(label_probs.get("negative", 0.0))
    score = (pos_prob * 1.0) + (neg_prob * -1.0)
    score = max(-1.0, min(1.0, score))

    return label, label_value, score


def _tokenize_words(text: str) -> Set[str]:
    return set(w.lower() for w in WORD_RE.findall(text))


def _split_into_sentences(text: str) -> List[str]:
    if not text:
        return []

    sentences: List[str] = []
    start = 0
    for idx, char in enumerate(text):
        if char not in ".?!;":
            continue

        candidate = text[start : idx + 1]
        if len(candidate.strip()) < 15:
            continue

        sentences.append(candidate.strip())
        start = idx + 1

    remainder = text[start:].strip()
    if remainder:
        sentences.append(remainder)

    return sentences


def _normalize_speaker_name(value: Any) -> Optional[str]:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return stripped.lower()
    return None


def list_json_files(paths: Sequence[str], fallback: Path) -> List[Path]:
    if paths:
        return [Path(p) for p in paths]
    if not fallback.exists():
        return []
    return sorted(p for p in fallback.glob("*.json") if p.is_file())


def load_raw_transcript(path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    entries = payload.get("transcript", [])
    if not isinstance(entries, list):
        raise ValueError(f"Expected 'transcript' list in {path}")
    return payload, entries


def load_valtest_entries(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"valtest file not found: {path}")

    def _normalize_rows(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        normalized: List[Dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            content = row.get("content")
            sentiment = row.get("target_sentiment")
            if isinstance(content, str) and content.strip() and isinstance(sentiment, str):
                normalized.append(
                    {
                        "content": content,
                        "target_sentiment": sentiment.strip().lower(),
                    }
                )
        return normalized

    with path.open("r", encoding="utf-8") as f:
        try:
            payload = json.load(f)
        except json.JSONDecodeError:
            f.seek(0)
            line_entries: List[Dict[str, Any]] = []
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    line_entry = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(line_entry, dict):
                    line_entries.append(line_entry)
            payload = line_entries

    if isinstance(payload, dict):
        payload = [payload]

    if not isinstance(payload, list):
        raise ValueError(
            "valtest JSON must be a list of objects with content and target_sentiment, or a JSONL file of such objects."
        )

    entries = _normalize_rows(payload)

    if not entries:
        raise ValueError("No valid entries found in valtest JSON.")

    return entries


def _extract_block_ids(entries: Sequence[Dict[str, Any]]) -> Optional[List[Any]]:
    block_ids: List[Any] = []
    for entry in entries:
        block_ids.append(
            entry.get("block_id")
            or entry.get("block")
            or entry.get("context_block")
            or entry.get("minute_block")
        )

    if any(b is not None for b in block_ids):
        return block_ids
    return None


def _collect_member_token_sets(entries: Sequence[Dict[str, Any]]) -> List[Set[str]]:
    members: List[Set[str]] = []
    seen: Set[frozenset] = set()
    for entry in entries:
        tokens = _tokenize_words(str(entry.get("speaker", "")))
        if not tokens:
            continue
        frozen = frozenset(tokens)
        if frozen in seen:
            continue
        seen.add(frozen)
        members.append(tokens)
    return members


def _collect_content_tokens(entries: Sequence[Dict[str, Any]], text_field: str = "content") -> List[Set[str]]:
    tokens: List[Set[str]] = []
    for entry in entries:
        text = entry.get(text_field)
        tokens.append(_tokenize_words(text) if isinstance(text, str) else set())
    return tokens


def embed_entries(
    entries: Sequence[Dict[str, Any]], model: SentenceTransformer, *, text_field: str = "content"
) -> Dict[int, np.ndarray]:
    texts: List[str] = []
    idxs: List[int] = []
    for idx, entry in enumerate(entries):
        text = entry.get(text_field)
        if isinstance(text, str) and text.strip():
            texts.append(text)
            idxs.append(idx)
    if not texts:
        return {}

    embeddings = model.encode(
        texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True
    )
    return {idx: emb for idx, emb in zip(idxs, embeddings)}


def embed_sentences(
    entries: Sequence[Dict[str, Any]], model: SentenceTransformer, *, text_field: str = "content"
) -> Dict[int, List[Tuple[np.ndarray, Set[str]]]]:
    sentence_texts: List[str] = []
    entry_indices: List[int] = []
    sentence_embeddings_map: Dict[int, List[Tuple[np.ndarray, Set[str]]]] = {}

    for idx, entry in enumerate(entries):
        text = entry.get(text_field)
        if not isinstance(text, str) or not text.strip():
            continue
        for sent in _split_into_sentences(text):
            sentence_texts.append(sent)
            entry_indices.append(idx)

    if not sentence_texts:
        return sentence_embeddings_map

    embeddings = model.encode(
        sentence_texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True
    )

    for emb, entry_idx, sent_text in zip(embeddings, entry_indices, sentence_texts):
        tokens = _tokenize_words(sent_text)
        sentence_embeddings_map.setdefault(entry_idx, []).append((emb, tokens))

    return sentence_embeddings_map


def load_legal_sentiment_dimensions(
    report_path: Path = SENTIMENT_STATS_REPORT_PATH,
    threshold: float = SENTIMENT_PRODUCT_THRESHOLD,
) -> Set[str]:
    """
    Return embedding dimensions whose positive/negative products exceed the threshold.

    Mirrors ``genclassifierpairs.py`` to keep inference feature selection aligned with
    training. When the report is missing or empty, fall back to using every emb_* column.
    """

    if not report_path.exists():
        return set()

    with report_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    products = payload.get("positive_negative_signed_distance_products") or []
    legal: Set[str] = set()
    for item in products:
        if not isinstance(item, dict):
            continue
        dim = item.get("dimension")
        product = item.get("product")
        if not isinstance(dim, str):
            continue
        if product is None or not np.isfinite(product):
            continue
        if float(product) > threshold:
            legal.add(dim)
    return legal


def select_embedding_indices(dim: int, allowed_dims: Set[str]) -> List[int]:
    """Return embedding indices filtered by allowed dimension names."""

    if not allowed_dims:
        return list(range(dim))

    emb_names = [f"emb_{i}" for i in range(dim)]
    filtered = [idx for idx, name in enumerate(emb_names) if name in allowed_dims]
    if filtered:
        return filtered
    return list(range(dim))


def _extract_indices_from_feature_names(
    feature_names: Optional[Sequence[Any]], embedding_dim: int
) -> Optional[List[int]]:
    """Return embedding indices derived from model ``feature_names_in_`` metadata."""

    if feature_names is None:
        return None

    feature_names = list(feature_names)
    if not feature_names:
        return None

    indices: List[int] = []
    for name in feature_names:
        if isinstance(name, bytes):
            try:
                name = name.decode("utf-8")
            except UnicodeDecodeError:
                continue
        if not isinstance(name, str):
            continue
        if not name.startswith("emb_"):
            continue
        try:
            idx = int(name.split("_", maxsplit=1)[1])
        except (IndexError, ValueError):
            continue
        if 0 <= idx < embedding_dim:
            indices.append(idx)

    if indices:
        return indices
    return None


def resolve_embedding_indices(
    embedding_dim: int,
    allowed_dims: Set[str],
    *,
    model: Optional[Any] = None,
) -> List[int]:
    """
    Choose embedding indices based on model metadata or sentiment stats.

    Prefer the model's ``feature_names_in_`` when available (to mirror whichever
    emb_* columns were passed to the classifier script), and fall back to
    ``allowed_dims`` derived from the sentiment stats report.
    """

    model_indices = None
    n_features = None
    if model is not None:
        model_indices = _extract_indices_from_feature_names(
            getattr(model, "feature_names_in_", None), embedding_dim
        )
        n_features = getattr(model, "n_features_in_", None)

    if model_indices:
        return model_indices

    selected = select_embedding_indices(embedding_dim, allowed_dims)
    if n_features is not None and len(selected) != int(n_features):
        # Keep the sentiment-dimension filter when it matches training, but fall
        # back to the model's expected width (as seen in genclassifierpairs) to
        # avoid feature shape mismatches when metadata is absent.
        return list(range(int(n_features)))

    return selected


def prepare_followup_features(
    followup_embedding: np.ndarray,
    followup_char_length: float,
    *,
    allowed_indices: Optional[Sequence[int]] = None,
    include_interactions: bool = False,
) -> np.ndarray:
    if allowed_indices:
        base = followup_embedding[np.array(allowed_indices, dtype=int)].reshape(1, -1)
    else:
        base = followup_embedding.reshape(1, -1)

    if include_interactions:
        interaction = base * float(followup_char_length)
        return np.concatenate([base, interaction], axis=1)

    return base


def prepare_addressed_features(
    target_embedding: np.ndarray, followup_embedding: np.ndarray
) -> np.ndarray:
    return (followup_embedding - target_embedding).reshape(1, -1)


def _predict_pair_score(
    target_embedding: Optional[np.ndarray],
    followup_embedding: Optional[np.ndarray],
    followup_char_length: float,
    clf: Any,
    label_lookup: List[str],
    *,
    allowed_indices: Optional[Sequence[int]] = None,
    include_interactions: bool = False,
) -> Optional[Tuple[str, float]]:
    if followup_embedding is None:
        return None

    features = prepare_followup_features(
        followup_embedding,
        followup_char_length,
        allowed_indices=allowed_indices,
        include_interactions=include_interactions,
    )
    prob_row = _predict_label_probabilities(clf, features)
    if prob_row is None:
        return None
    label_probs = {label_lookup[j]: float(prob_row[j]) for j in range(len(label_lookup))}
    label, _, score = _compute_sentiment_score(label_probs)
    return label, score


def _predict_single_score(
    embedding: Optional[np.ndarray],
    char_length: float,
    clf: Any,
    label_lookup: List[str],
    *,
    allowed_indices: Optional[Sequence[int]] = None,
    include_interactions: bool = False,
) -> Optional[Tuple[str, float]]:
    if embedding is None:
        return None

    features = prepare_followup_features(
        embedding,
        char_length,
        allowed_indices=allowed_indices,
        include_interactions=include_interactions,
    )
    prob_row = _predict_label_probabilities(clf, features)
    if prob_row is None:
        return None
    label_probs = {label_lookup[j]: float(prob_row[j]) for j in range(len(label_lookup))}
    label, _, score = _compute_sentiment_score(label_probs)
    return label, score


def _find_positive_label_index(label_lookup: Sequence[Any]) -> Optional[int]:
    for idx, label in enumerate(label_lookup):
        if isinstance(label, (bool, np.bool_)):
            if bool(label):
                return idx
            continue
        if isinstance(label, (int, np.integer)) and int(label) == 1:
            return idx
        label_str = str(label).strip().lower()
        if label_str in {"true", "1", "yes"}:
            return idx
    return None


def _predict_addressed_probability(
    target_embedding: Optional[np.ndarray],
    followup_embedding: Optional[np.ndarray],
    clf: Any,
    label_lookup: Sequence[Any],
) -> Optional[float]:
    if target_embedding is None or followup_embedding is None:
        return None

    if target_embedding.shape != followup_embedding.shape:
        return None

    features = prepare_addressed_features(target_embedding, followup_embedding)
    prob_row = _predict_label_probabilities(clf, features)
    if prob_row is None:
        return None

    positive_idx = _find_positive_label_index(label_lookup)
    if positive_idx is None or positive_idx >= len(prob_row):
        return None

    prob_val = float(prob_row[positive_idx])
    if not np.isfinite(prob_val):
        return None
    return max(0.0, min(1.0, prob_val))


def compute_weighted_future_sentiment(
    entries: List[Dict[str, Any]],
    embeddings: Dict[int, np.ndarray],
    sentence_embeddings: Dict[int, List[Tuple[np.ndarray, Set[str]]]],
    *,
    block_ids: Optional[List[Any]],
    content_tokens: List[Set[str]],
    member_token_sets: List[Set[str]],
    window: int,
    scoring_fn,
    addressed_prob_fn=None,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
) -> Tuple[Dict[int, float], Dict[int, List[Dict[str, Any]]]]:
    wfs_map: Dict[int, float] = {}
    details_map: Dict[int, List[Dict[str, Any]]] = {}

    for idx, entry in enumerate(entries):
        target_emb = embeddings.get(idx)
        if target_emb is None:
            continue

        speaker_tokens = _tokenize_words(str(entry.get("speaker", "")))
        current_speaker_norm = _normalize_speaker_name(entry.get("speaker"))
        current_block = block_ids[idx] if block_ids else None

        max_idx = min(len(entries), idx + 1 + window)
        future_indices: List[int] = []
        for future_idx in range(idx + 1, max_idx):
            if block_ids and block_ids[future_idx] != current_block:
                break

            if _normalize_speaker_name(entries[future_idx].get("speaker")) == current_speaker_norm:
                break
            future_indices.append(future_idx)

        weighted_sum = 0.0
        total_weight = 0.0

        for offset, future_idx in enumerate(future_indices, start=1):
            future_emb = embeddings.get(future_idx)
            tokens_in_future = content_tokens[future_idx]
            contains_current_name = bool(
                speaker_tokens and tokens_in_future and speaker_tokens.issubset(tokens_in_future)
            )
            contains_other_member = False
            if tokens_in_future and not contains_current_name:
                for member_tokens in member_token_sets:
                    if not member_tokens or member_tokens == speaker_tokens:
                        continue
                    if member_tokens.issubset(tokens_in_future):
                        contains_other_member = True
                        break

            if contains_current_name:
                if entry.get("speaker") and entries[future_idx].get("speaker"):
                    weight = NAME_PRESENT_WEIGHT / float(offset)
                else:
                    weight = NAME_ABSENT_WEIGHT / float(offset)
            else:
                weight = 1.0 / float(offset)
                if contains_other_member:
                    weight *= 0.4

            embeddings_and_tokens = sentence_embeddings.get(future_idx)
            if contains_current_name and embeddings_and_tokens:
                for emb, sent_tokens in embeddings_and_tokens:
                    if speaker_tokens and not speaker_tokens.issubset(sent_tokens):
                        continue
                    future_emb = emb
                    break

            if future_emb is None and embeddings_and_tokens:
                for emb, sent_tokens in embeddings_and_tokens:
                    if speaker_tokens and not speaker_tokens.intersection(sent_tokens):
                        continue
                    future_emb = emb
                    break

            followup_length = len(str(entries[future_idx].get("content", "")))
            if min_length is not None and followup_length < min_length:
                continue
            if max_length is not None and followup_length > max_length:
                continue

            future_pred = scoring_fn(
                target_emb, future_emb, followup_length, future_idx
            )
            if future_pred is None:
                continue

            future_label, future_value = future_pred
            if future_value is None:
                continue

            addressed_prob = None
            if addressed_prob_fn is not None:
                prob = addressed_prob_fn(target_emb, future_emb, future_idx)
                if prob is not None:
                    addressed_prob = prob

            effective_weight = weight * (addressed_prob if addressed_prob is not None else 1.0)

            weighted_sum += future_value * effective_weight
            total_weight += effective_weight

            details_map.setdefault(idx, []).append(
                {
                    "followup_entry_index": future_idx,
                    "followup_content": entries[future_idx].get("content"),
                    "sentiment_label": future_label,
                    "sentiment_score": future_value,
                    "weight": effective_weight,
                    "addressed_probability": addressed_prob,
                }
            )

        if total_weight > 0.0:
            wfs_map[idx] = weighted_sum / total_weight
    return wfs_map, details_map


def save_predictions(rows: Iterable[Dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            json.dump(row, f)
            f.write("\n")


def plot_histograms(
    rows: List[Dict[str, Any]],
    importance_bins: Sequence[str],
    valence_bins: Sequence[str],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    for label in importance_bins:
        vals = [
            r["weighted_future_sentiment_followup"]
            for r in rows
            if r["importance"] == label
            and r.get("weighted_future_sentiment_followup") is not None
        ]
        if vals:
            axes[0, 0].hist(vals, bins=20, alpha=0.5, label=label)
    axes[0, 0].set_title("Follow-up model by importance")
    axes[0, 0].set_xlabel("weighted_future_sentiment_followup")
    axes[0, 0].legend()

    for label in valence_bins:
        vals = [
            r["weighted_future_sentiment_followup"]
            for r in rows
            if r["valence"] == label
            and r.get("weighted_future_sentiment_followup") is not None
        ]
        if vals:
            axes[0, 1].hist(vals, bins=20, alpha=0.5, label=label)
    axes[0, 1].set_title("Follow-up model by valence")
    axes[0, 1].set_xlabel("weighted_future_sentiment_followup")
    axes[0, 1].legend()

    for label in importance_bins:
        vals = [
            r["weighted_future_sentiment_original"]
            for r in rows
            if r["importance"] == label
            and r.get("weighted_future_sentiment_original") is not None
        ]
        if vals:
            axes[1, 0].hist(vals, bins=20, alpha=0.5, label=label)
    axes[1, 0].set_title("Original WFS by importance")
    axes[1, 0].set_xlabel("weighted_future_sentiment_original")
    axes[1, 0].legend()

    for label in valence_bins:
        vals = [
            r["weighted_future_sentiment_original"]
            for r in rows
            if r["valence"] == label
            and r.get("weighted_future_sentiment_original") is not None
        ]
        if vals:
            axes[1, 1].hist(vals, bins=20, alpha=0.5, label=label)
    axes[1, 1].set_title("Original WFS by valence")
    axes[1, 1].set_xlabel("weighted_future_sentiment_original")
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(output_path)


def plot_valtest_histogram(rows: List[Dict[str, Any]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for label in ["negative", "neutral", "positive"]:
        vals = [
            r["predicted_score"]
            for r in rows
            if r.get("target_sentiment") == label and r.get("predicted_score") is not None
        ]
        if vals:
            ax.hist(vals, bins=20, alpha=0.5, label=label)

    ax.set_title("Predicted sentiment score by target sentiment (valtest)")
    ax.set_xlabel("predicted_score")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)


def plot_valtest_length_scatter(rows: List[Dict[str, Any]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for label in ["negative", "neutral", "positive"]:
        xs = [len(r.get("content", "")) for r in rows if r.get("target_sentiment") == label]
        ys = [r.get("predicted_score") for r in rows if r.get("target_sentiment") == label]
        if xs and ys:
            ax.scatter(xs, ys, alpha=0.7, label=label)

    ax.set_title("Predicted sentiment score vs. content length (valtest)")
    ax.set_xlabel("Content length (characters)")
    ax.set_ylabel("Predicted sentiment score")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute follow-up weighted future sentiment.")
    parser.add_argument("files", nargs="*", help="Optional specific raw transcript JSON files to load.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_TRANSCRIPTS_DIR,
        help="Directory containing raw transcript JSON files.",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS_PATH,
        help="Where to write JSONL predictions.",
    )
    parser.add_argument(
        "--histogram",
        type=Path,
        default=DEFAULT_HIST_PATH,
        help="Where to save the overlaid histograms.",
    )
    parser.add_argument(
        "--valtest",
        type=Path,
        help=(
            "Optional path to valtest.json containing content and target_sentiment; "
            "when provided, run classification on valtest entries instead of transcripts."
        ),
    )
    parser.add_argument(
        "--window",
        type=int,
        default=FUTURE_WINDOW,
        help="Number of future entries to include in the weighted score.",
    )
    parser.add_argument(
        "--model-type",
        choices=["logit", "xgb"],
        default="logit",
        help="Which follow-up sentiment model to load (logit is binary positive/negative).",
    )
    parser.add_argument(
        "--int",
        action="store_true",
        dest="include_interactions",
        help="Include char-length interaction features when scoring follow-ups.",
    )
    parser.add_argument(
        "--min",
        type=int,
        dest="min_length",
        default=None,
        help="Minimum follow-up content length to include (inclusive).",
    )
    parser.add_argument(
        "--max",
        type=int,
        dest="max_length",
        default=None,
        help="Maximum follow-up content length to include (inclusive).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    include_interactions = bool(args.include_interactions)

    sentence_model = SentenceTransformer(
        EMBED_MODEL_NAME,
        trust_remote_code=True,
    )
    embedding_dim = sentence_model.get_sentence_embedding_dimension()

    allowed_sentiment_dims = load_legal_sentiment_dimensions()

    if args.model_type == "logit":
        followup_model_path = LOGIT_FOLLOWUP_MODEL_PATH
        followup_encoder_path = LOGIT_FOLLOWUP_ENCODER_PATH
    else:
        followup_model_path = XGB_FOLLOWUP_MODEL_PATH
        followup_encoder_path = XGB_FOLLOWUP_ENCODER_PATH

    followup_clf = joblib.load(followup_model_path)
    followup_encoder = joblib.load(followup_encoder_path)
    followup_labels = [str(c).lower() for c in followup_encoder.classes_]
    followup_indices = resolve_embedding_indices(
        embedding_dim, allowed_sentiment_dims, model=followup_clf
    )
    followup_feature_names = getattr(followup_clf, "feature_names_in_", None)
    followup_expected_features = getattr(followup_clf, "n_features_in_", None)
    followup_expected_base = (
        int(followup_expected_features) // 2
        if include_interactions
        and isinstance(followup_expected_features, (int, float))
        and int(followup_expected_features) % 2 == 0
        else followup_expected_features
    )
    if followup_feature_names is not None:
        print(
            "Using embedding indices from follow-up model feature_names_in_: "
            f"{len(followup_indices)} of {embedding_dim}"
        )
    elif (
        allowed_sentiment_dims
        and followup_expected_base is not None
        and len(followup_indices) != int(followup_expected_base)
    ):
        print(
            "Allowed sentiment dimensions did not match follow-up model width; "
            f"falling back to first {followup_expected_base} embedding columns."
        )
        followup_indices = list(range(int(followup_expected_base)))
    elif allowed_sentiment_dims:
        print(
            "Using sentiment dimensions from report for follow-up model: "
            f"{len(followup_indices)} of {embedding_dim}"
        )

    if args.valtest is not None:
        entries = load_valtest_entries(args.valtest)
        embeddings = embed_entries(entries, sentence_model)

        valtest_predictions: List[Dict[str, Any]] = []
        for idx, entry in enumerate(entries):
            content_length = len(str(entry.get("content", "")))
            if args.min_length is not None and content_length < args.min_length:
                continue
            if args.max_length is not None and content_length > args.max_length:
                continue

            pred = _predict_single_score(
                embeddings.get(idx),
                content_length,
                followup_clf,
                followup_labels,
                allowed_indices=followup_indices,
                include_interactions=include_interactions,
            )
            if pred is None:
                continue
            predicted_label, predicted_score = pred
            valtest_predictions.append(
                {
                    "index": idx,
                    "content": entry.get("content"),
                    "target_sentiment": entry.get("target_sentiment"),
                    "predicted_sentiment": predicted_label,
                    "predicted_score": predicted_score,
                }
            )

        if not valtest_predictions:
            raise SystemExit("No predictions computed for valtest entries.")

        save_predictions(valtest_predictions, args.predictions)
        plot_valtest_histogram(valtest_predictions, args.histogram)
        length_plot = args.histogram.with_name(args.histogram.stem + "_length.png")
        plot_valtest_length_scatter(valtest_predictions, length_plot)

        print(f"Saved {len(valtest_predictions)} valtest predictions to {args.predictions}")
        print(f"Saved histogram to {args.histogram}")
        print(f"Saved length scatter plot to {length_plot}")
        return

    original_clf = joblib.load(ORIGINAL_MODEL_PATH)
    original_encoder = joblib.load(ORIGINAL_ENCODER_PATH)
    original_labels = [str(c).lower() for c in original_encoder.classes_]
    original_indices = resolve_embedding_indices(
        embedding_dim, allowed_sentiment_dims, model=original_clf
    )
    original_expected_features = getattr(original_clf, "n_features_in_", None)
    if (
        allowed_sentiment_dims
        and original_expected_features is not None
        and len(original_indices) != int(original_expected_features)
    ):
        print(
            "Allowed sentiment dimensions did not match original model width; "
            f"falling back to first {original_expected_features} embedding columns."
        )

    files = list_json_files(args.files, args.raw_dir)
    if not files:
        raise SystemExit("No raw transcript files found to process.")

    addressed_clf = joblib.load(ADDRESSED_MODEL_PATH)
    addressed_encoder = joblib.load(ADDRESSED_ENCODER_PATH)
    addressed_labels = list(addressed_encoder.classes_)

    predictions: List[Dict[str, Any]] = []

    for path in files:
        payload, entries = load_raw_transcript(path)
        embeddings = embed_entries(entries, sentence_model)
        sentence_embeddings = embed_sentences(entries, sentence_model)

        block_ids = _extract_block_ids(entries)
        content_tokens = _collect_content_tokens(entries)
        member_token_sets = _collect_member_token_sets(entries)

        followup_scoring = lambda t, f, length, _: _predict_pair_score(
            t,
            f,
            length,
            followup_clf,
            followup_labels,
            allowed_indices=followup_indices,
            include_interactions=include_interactions,
        )
        addressed_prob_fn = lambda t, f, _: _predict_addressed_probability(
            t, f, addressed_clf, addressed_labels
        )
        original_scoring = lambda _t, f, length, _: _predict_single_score(
            f,
            length,
            original_clf,
            original_labels,
            allowed_indices=original_indices,
            include_interactions=include_interactions,
        )

        followup_wfs, followup_details = compute_weighted_future_sentiment(
            entries,
            embeddings,
            sentence_embeddings,
            block_ids=block_ids,
            content_tokens=content_tokens,
            member_token_sets=member_token_sets,
            window=args.window,
            scoring_fn=followup_scoring,
            addressed_prob_fn=addressed_prob_fn,
            min_length=args.min_length,
            max_length=args.max_length,
        )
        original_wfs, _ = compute_weighted_future_sentiment(
            entries,
            embeddings,
            sentence_embeddings,
            block_ids=block_ids,
            content_tokens=content_tokens,
            member_token_sets=member_token_sets,
            window=args.window,
            scoring_fn=original_scoring,
            min_length=args.min_length,
            max_length=args.max_length,
        )

        for idx, entry in enumerate(entries):
            if idx not in followup_wfs and idx not in original_wfs:
                continue
            predictions.append(
                {
                    "file": path.name,
                    "board": payload.get("board"),
                    "agenda_index": payload.get("agenda_index"),
                    "entry_index": idx,
                    "target passage": entry.get("content"),
                    "speaker": entry.get("speaker"),
                    "importance": entry.get("importance"),
                    "valence": entry.get("response_valence_triggered"),
                    "weighted_future_sentiment_followup": followup_wfs.get(idx),
                    "weighted_future_sentiment_original": original_wfs.get(idx),
                    "followup_passages": followup_details.get(idx, []),
                }
            )

    if not predictions:
        raise SystemExit("No predictions computed; check embeddings and model inputs.")

    save_predictions(predictions, args.predictions)

    importance_bins = ["ignored", "medium", "high"]
    valence_bins = ["unpopular", "neutral", "mixed_response", "popular"]
    plot_histograms(predictions, importance_bins, valence_bins, args.histogram)

    print(f"Saved {len(predictions)} predictions to {args.predictions}")
    print(f"Saved histogram to {args.histogram}")


if __name__ == "__main__":
    main()
