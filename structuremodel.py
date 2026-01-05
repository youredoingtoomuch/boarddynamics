#!/usr/bin/env python3
"""
Train a binary logistic regression substantiveness model from a JSONL dataset,
then score *sentences* inside raw transcript JSON files.

Training data input (JSONL) format (from your generator; no prev passage):
  {"id": ..., "y": 0|1, "text": "...", "params": {...}}

Model goal:
  y=0 = boilerplate / weakly substantive
  y=1 = highly substantive (label_3)

Pipeline:
1) Load training JSONL.
2) Embed `text` using Alibaba-NLP/gte-multilingual-base (SentenceTransformers).
3) Train binary logistic regression (on embedding dims only).
4) Save model + metadata.
5) For each JSON file under generated_transcripts/raw_transcripts:
   - Load the meeting JSON (board, agenda_items, board_members, transcript...).
   - For each transcript entry, split entry["content"] into sentences.
   - Embed each sentence.
   - Predict substantiveness probability P(y=1) and hard label (>= threshold).
   - Write a *_substantiveness_predictions.json next to the source file.

Outputs:
- joblib model: substantiveness_logit.joblib
- joblib metadata: substantiveness_meta.joblib
- per-transcript JSON predictions: <original>_substantiveness_predictions.json

Notes:
- No prev passage is used anywhere.
- Topic-agnostic scoring: model only sees sentence embeddings.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split


# -----------------------------
# Config defaults
# -----------------------------

DEFAULT_TRAIN_JSONL = Path("bod_substantiveness_binary.jsonl")
DEFAULT_MINUTES_TRAIN_JSON = Path("bod_substantiveness_minutes.json")

DEFAULT_RAW_DIR = Path("generated_transcripts") / "raw_transcripts"
DEFAULT_MINUTES_RAW_DIR = Path("minutes_transcripts")

DEFAULT_MODEL_OUT = Path("substantiveness_logit.joblib")
DEFAULT_MODEL_OUT_MINUTES = Path("substantiveness_logit_minutes.joblib")

DEFAULT_META_OUT = Path("substantiveness_meta.joblib")
DEFAULT_META_OUT_MINUTES = Path("substantiveness_meta_minutes.joblib")

DEFAULT_EMBED_CACHE = Path("substantiveness_embedding_cache.joblib")
DEFAULT_EMBED_CACHE_MINUTES = Path("substantiveness_embedding_cache_minutes.joblib")

EMBED_MODEL_NAME = "Alibaba-NLP/gte-multilingual-base"

# A simple, robust sentence splitter:
# - splits on . ! ? followed by whitespace
# - tries to avoid splitting on common abbreviations
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ABBREV_RE = re.compile(
    r"\b(?:Mr|Ms|Mrs|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|No|Eq|Fig|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.$",
    re.IGNORECASE,
)


@dataclass
class TrainExample:
    id: str
    y: int
    text: str


# -----------------------------
# IO helpers
# -----------------------------

def load_training_jsonl(path: Path) -> List[TrainExample]:
    if not path.exists():
        raise FileNotFoundError(f"Training JSONL not found: {path}")

    out: List[TrainExample] = []
    with path.open("r", encoding="utf-8") as f:
        raw = f.read()

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, list):
        records: List[Tuple[int, Any]] = list(enumerate(parsed, start=1))
        as_jsonl = False
    else:
        lines = raw.splitlines()
        records = list(enumerate(lines, start=1))
        as_jsonl = True

    for line_no, record in records:
        if as_jsonl:
            line = str(record).strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
        else:
            obj = record

        if not isinstance(obj, dict):
            continue

        y = obj.get("y")
        text = obj.get("text")
        _id = obj.get("id", f"line_{line_no}")

        if not isinstance(y, int) or y not in (0, 1):
            continue
        if not isinstance(text, str) or not text.strip():
            continue

        out.append(TrainExample(id=str(_id), y=y, text=text.strip()))

    if not out:
        raise RuntimeError(f"No usable rows found in training file: {path}")

    return out


def list_raw_transcript_jsons(root: Path) -> List[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Raw transcripts directory not found: {root}")

    paths: List[Path] = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith(".json"):
                paths.append(Path(dirpath) / fn)

    paths.sort()
    return paths


# -----------------------------
# Embedding cache
# -----------------------------

def load_embedding_cache(path: Path) -> Dict[str, np.ndarray]:
    if not path.exists():
        return {}
    cache = joblib.load(path)
    if not isinstance(cache, dict):
        return {}
    # ensure np arrays
    out: Dict[str, np.ndarray] = {}
    for k, v in cache.items():
        if isinstance(k, str):
            out[k] = np.asarray(v, dtype=np.float32)
    return out


def save_embedding_cache(cache: Dict[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(cache, path)


def embed_texts_with_cache(
    model: SentenceTransformer,
    texts: List[str],
    cache_path: Path,
    batch_size: int = 64,
) -> np.ndarray:
    cache = load_embedding_cache(cache_path)

    # dedupe while preserving order
    unique: List[str] = []
    seen: set[str] = set()
    for t in texts:
        if t not in seen:
            unique.append(t)
            seen.add(t)

    missing = [t for t in unique if t not in cache]
    if missing:
        new_vecs = model.encode(missing, batch_size=batch_size, show_progress_bar=True)
        for t, v in zip(missing, new_vecs):
            cache[t] = np.asarray(v, dtype=np.float32)
        save_embedding_cache(cache, cache_path)

    return np.stack([cache[t] for t in texts]).astype(np.float32)


# -----------------------------
# Sentence splitting
# -----------------------------

def split_sentences(text: str) -> List[str]:
    """
    Heuristic splitter:
    - initial split on punctuation boundaries
    - then merges if the previous segment ends with an abbreviation like "e.g."
    - also merges very short fragments (< 12 words) into the next sentence to reduce junk
    """
    text = (text or "").strip()
    if not text:
        return []

    parts = _SENT_SPLIT_RE.split(text)
    parts = [p.strip() for p in parts if p.strip()]
    if not parts:
        return []

    # merge abbreviation endings (avoid splitting after "e.g.", "Dr.", etc.)
    merged: List[str] = []
    for p in parts:
        if merged and _ABBREV_RE.search(merged[-1].split()[-1]):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)

    # merge short sentences into the next sentence (as you requested earlier)
    final: List[str] = []
    i = 0
    while i < len(merged):
        cur = merged[i]
        wc = len(cur.split())
        if wc < 3 and i + 1 < len(merged):
            merged[i + 1] = cur + " " + merged[i + 1]
        else:
            final.append(cur)
        i += 1

    return final


# -----------------------------
# Training
# -----------------------------

def build_logit() -> LogisticRegression:
    # L2 regularized binary logistic regression
    return LogisticRegression(
        solver="liblinear",
        penalty="l2",
        C=1.0,
        max_iter=1000,
        random_state=42,
    )


def train_substantiveness_model(
    embed_model: SentenceTransformer,
    train_examples: List[TrainExample],
    cache_path: Path,
) -> Tuple[LogisticRegression, Dict[str, Any]]:
    texts = [ex.text for ex in train_examples]
    y = np.array([ex.y for ex in train_examples], dtype=np.int32)

    X = embed_texts_with_cache(embed_model, texts, cache_path=cache_path)

    if len(np.unique(y)) < 2:
        raise RuntimeError("Training data must contain both classes 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = build_logit()
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nSubstantiveness logit accuracy: {acc:.3f}\n")
    print(classification_report(y_test, y_pred, digits=3))

    meta = {
        "embed_model_name": EMBED_MODEL_NAME,
        "n_train_total": int(X.shape[0]),
        "embedding_dim": int(X.shape[1]),
        "class_balance": {
            "y0": int((y == 0).sum()),
            "y1": int((y == 1).sum()),
        },
        "logit_params": {
            "solver": clf.solver,
            "penalty": clf.penalty,
            "C": float(clf.C),
            "max_iter": int(clf.max_iter),
        },
    }
    return clf, meta


# -----------------------------
# Scoring raw transcripts
# -----------------------------

def predict_probs(clf: LogisticRegression, X: np.ndarray) -> np.ndarray:
    if not hasattr(clf, "predict_proba"):
        raise RuntimeError("LogisticRegression missing predict_proba")
    return clf.predict_proba(X)


def score_transcript_file(
    embed_model: SentenceTransformer,
    clf: LogisticRegression,
    src_path: Path,
    out_path: Path,
    cache_path: Path,
    threshold: float,
) -> None:
    with src_path.open("r", encoding="utf-8") as f:
        meeting = json.load(f)

    transcript = meeting.get("transcript")
    if not isinstance(transcript, list):
        raise ValueError(f"{src_path}: missing transcript list")

    # Collect all sentences to batch-embed
    all_sentences: List[str] = []
    sentence_index: List[Tuple[int, int]] = []  # (entry_idx, sentence_idx_within_entry)

    per_entry_sentences: List[List[str]] = []
    for ei, entry in enumerate(transcript):
        content = entry.get("content", "")
        if not isinstance(content, str):
            content = ""

        sents = split_sentences(content)
        per_entry_sentences.append(sents)

        for si, s in enumerate(sents):
            all_sentences.append(s)
            sentence_index.append((ei, si))

    if all_sentences:
        X = embed_texts_with_cache(embed_model, all_sentences, cache_path=cache_path)
        probas = predict_probs(clf, X)  # columns: [P(y=0), P(y=1)]
        p_true = probas[:, 1].astype(float)
    else:
        p_true = np.array([], dtype=float)

    # Build sentence-level predictions per entry
    pred_by_entry: List[List[Dict[str, Any]]] = [[] for _ in transcript]
    for row_i, (ei, si) in enumerate(sentence_index):
        s = per_entry_sentences[ei][si]
        p = float(p_true[row_i])
        pred_by_entry[ei].append(
            {
                "sentence_index": si,
                "sentence": s,
                "p_substantive": p,
                "pred_substantive": bool(p >= threshold),
            }
        )

    # Add entry-level aggregates
    transcript_scored: List[Dict[str, Any]] = []
    for ei, entry in enumerate(transcript):
        preds = pred_by_entry[ei]
        if preds:
            probs = [p["p_substantive"] for p in preds]
            entry_avg = float(np.mean(probs))
            entry_max = float(np.max(probs))
            entry_prop = float(np.mean([1.0 if p >= threshold else 0.0 for p in probs]))
            n_sents = len(preds)
        else:
            entry_avg = 0.0
            entry_max = 0.0
            entry_prop = 0.0
            n_sents = 0

        new_entry = dict(entry)
        new_entry["substantiveness"] = {
            "threshold": threshold,
            "n_sentences": n_sents,
            "avg_p_substantive": entry_avg,
            "max_p_substantive": entry_max,
            "prop_sentences_substantive": entry_prop,
            "sentences": preds,
        }
        transcript_scored.append(new_entry)

    # Keep the outer schema but add scoring metadata
    out_obj = dict(meeting)
    out_obj["substantiveness_model"] = {
        "type": "logistic_regression",
        "embed_model": EMBED_MODEL_NAME,
        "threshold": threshold,
    }
    out_obj["transcript"] = transcript_scored

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)


# -----------------------------
# CLI
# -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train substantiveness logit + score raw transcripts.")
    p.add_argument("--minutes", action="store_true",
                   help="Use minutes-based training data and outputs (_minutes models).")
    p.add_argument("--train-jsonl", type=Path, default=DEFAULT_TRAIN_JSONL,
                   help="Training JSONL with fields: {id,y,text}.")
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR,
                   help="Root directory containing raw transcript JSON files.")
    p.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_OUT,
                   help="Where to save the trained logistic regression model (joblib).")
    p.add_argument("--meta-out", type=Path, default=DEFAULT_META_OUT,
                   help="Where to save training metadata (joblib).")
    p.add_argument("--embed-cache", type=Path, default=DEFAULT_EMBED_CACHE,
                   help="Embedding cache path (joblib dict: text -> vector).")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Classification threshold on P(y=1).")
    p.add_argument("--skip-train", action="store_true",
                   help="Skip training and load an existing model from --model-out.")
    p.add_argument("--only-train", action="store_true",
                   help="Train and save the model but do not score transcripts.")
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite existing *_substantiveness_predictions.json files.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.minutes:
        args.train_jsonl = DEFAULT_MINUTES_TRAIN_JSON
        args.raw_dir = DEFAULT_MINUTES_RAW_DIR
        args.model_out = DEFAULT_MODEL_OUT_MINUTES
        args.meta_out = DEFAULT_META_OUT_MINUTES
        args.embed_cache = DEFAULT_EMBED_CACHE_MINUTES

    print(f"Loading embedding model: {EMBED_MODEL_NAME} ...")
    embed_model = SentenceTransformer(EMBED_MODEL_NAME, trust_remote_code=True)

    # Train or load model
    if args.skip_train:
        if not args.model_out.exists():
            raise FileNotFoundError(f"--skip-train set but model not found: {args.model_out}")
        clf: LogisticRegression = joblib.load(args.model_out)
        print(f"Loaded model from {args.model_out}")
    else:
        train_examples = load_training_jsonl(args.train_jsonl)
        print(f"Loaded {len(train_examples)} training examples from {args.train_jsonl}")

        clf, meta = train_substantiveness_model(embed_model, train_examples, cache_path=args.embed_cache)

        args.model_out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, args.model_out)
        print(f"Saved model to {args.model_out}")

        args.meta_out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(meta, args.meta_out)
        print(f"Saved metadata to {args.meta_out}")

    if args.only_train:
        return

    # Score raw transcripts
    raw_files = list_raw_transcript_jsons(args.raw_dir)
    print(f"Found {len(raw_files)} raw transcript JSON files under {args.raw_dir}")

    scored = 0
    skipped = 0
    for src in raw_files:
        out_path = src.with_name(src.stem + "_substantiveness_predictions.json")
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue

        try:
            score_transcript_file(
                embed_model=embed_model,
                clf=clf,
                src_path=src,
                out_path=out_path,
                cache_path=args.embed_cache,
                threshold=args.threshold,
            )
            scored += 1
            if scored % 25 == 0:
                print(f"Scored {scored}/{len(raw_files)} ...")
        except Exception as e:
            print(f"[WARN] Failed scoring {src}: {e}")

    print(f"Done. Scored={scored}, skipped={skipped}, total={len(raw_files)}")


if __name__ == "__main__":
    main()
