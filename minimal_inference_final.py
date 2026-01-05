#!/usr/bin/env python3
"""
Run minimal inference using previously trained models.

This script mirrors ``minimal_inference.py`` but skips on-the-fly training.
It loads saved model artifacts from ``trained_models_transcripts`` (or
``trained_models_minutes`` when ``--minutes`` is provided), applies them to the
augmented transcript rows, and optionally writes the resulting predictions back
into the source JSON files. Use ``--logit`` to target logistic-regression
artifacts instead of the default XGBoost models.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import joblib
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from minimal_inference import (
    DOCUMENT_PERCENTILE_FEATURES,
    FEATURE_COLUMNS,
    LABEL_SETS,
    ORDER_MAP,
    PREDICTED_TRANSCRIPTS_DIR,
    apply_document_percentiles,
    apply_predictions_to_files,
    build_prediction_lookup,
    construct_confusion_matrix,
    coerce_features_for_construct,
    format_confusion_lines,
    load_transcripts,
    remove_constructiveness_base_feature_for_minutes,
    save_confusion_matrix_json,
    sentiment_model_path,
)

DEFAULT_MODEL_DIR = Path("trained_models_transcripts")
DEFAULT_MODEL_DIR_MINUTES = Path("trained_models_minutes")
DEFAULT_MODEL_DIR_LOGIT = Path("trained_models_logit_transcripts")
DEFAULT_MODEL_DIR_LOGIT_MINUTES = Path("trained_models_logit_minutes")
# Override the default predicted transcripts directory to the inference subset.
PREDICTED_TRANSCRIPTS_DIR = Path(
    "generated_transcripts_with_predictions/inference"
)

logger = logging.getLogger(__name__)


def apply_confusion_pseudocounts(
    conf: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if conf is None:
        return None

    labels = conf.get("labels") or []
    matrix = conf.get("matrix") or []
    if not labels or not matrix:
        return conf

    size = len(labels)
    if len(matrix) != size:
        return conf

    updated_matrix: List[List[int]] = []
    for row_idx, row in enumerate(matrix):
        if len(row) != size:
            return conf
        new_row = [int(value) + 1 for value in row]
        new_row[row_idx] += 1
        updated_matrix.append(new_row)

    return {"labels": labels, "matrix": updated_matrix}


def load_model_artifacts(
    construct: str,
    model_dir: Path,
    minutes_mode: bool,
    expected_model_type: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Load saved model artifacts for a construct from ``model_dir``."""

    path = model_dir / f"{construct}_model.joblib"
    if not path.exists():
        logger.error("Model artifact not found for %s in %s", construct, model_dir)
        return None

    artifact = joblib.load(path)
    artifact_minutes_mode = artifact.get("minutes_mode")
    if artifact_minutes_mode is not None and bool(artifact_minutes_mode) != minutes_mode:
        logger.warning(
            "Minutes mode mismatch for %s: artifact=%s, requested=%s",
            construct,
            artifact_minutes_mode,
            minutes_mode,
        )
    if expected_model_type:
        artifact_model_type = artifact.get("model_type") or "xgb"
        if artifact_model_type != expected_model_type:
            logger.warning(
                "Model type mismatch for %s: artifact=%s, requested=%s",
                construct,
                artifact_model_type,
                expected_model_type,
            )
    return artifact


def predict_with_artifact(
    construct: str,
    rows: List[Dict[str, Any]],
    artifact: Dict[str, Any],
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

    model_type = artifact.get("model_type") or "xgb"

    result: Dict[str, Any] = {
        "construct": construct,
        "n": len(df_labeled),
        "source_files": sorted(source_files) if source_files else None,
        "model_type": model_type,
    }

    model = artifact.get("model")
    encoder = artifact.get("label_encoder")
    features_used: Iterable[str] = artifact.get("feature_columns") or []
    fill_values_raw = artifact.get("feature_fill_values")
    feature_fill_values = pd.Series(fill_values_raw) if fill_values_raw else None

    if model is None or encoder is None or not features_used:
        logger.error("Incomplete artifact for construct %s", construct)
        return result

    X_raw = df_all.drop(columns=["gt_label"], errors="ignore")
    X_processed, _ = coerce_features_for_construct(construct, X_raw)
    if X_processed is None:
        logger.warning(
            "Construct %s: no usable feature data available for saved model inference",
            construct,
        )
        return result

    X_processed = X_processed.reindex(columns=list(features_used))
    if feature_fill_values is not None:
        X_processed = X_processed.fillna(feature_fill_values)
    X_processed = X_processed.fillna(0.0)
    logger.info(
        "Construct %s: applied shared preprocessing (coercion + fillna) before saved-model inference",
        construct,
    )

    encoded_preds = model.predict(X_processed)
    all_pred_labels = pd.Series(
        encoder.inverse_transform(encoded_preds), index=X_processed.index
    )
    result["pred_labels_all"] = all_pred_labels

    if not df_labeled.empty:
        labeled_preds = all_pred_labels.loc[df_labeled.index]
        mapping = ORDER_MAP[construct]
        y_true_codes = df_labeled["gt_label"].map(mapping)
        y_pred_codes = labeled_preds.map(mapping)
        result["kappa_saved"] = cohen_kappa_score(y_true_codes, y_pred_codes)
        result["confusion_saved"] = apply_confusion_pseudocounts(
            construct_confusion_matrix(construct, df_labeled["gt_label"], labeled_preds)
        )

    return result


def _count_null_insertions(annotation: Any) -> int:
    if not isinstance(annotation, dict):
        return 0

    def _normalize_candidates(value: Any) -> List[Any]:
        if value is None:
            return [None]
        if isinstance(value, (list, tuple, set)):
            return list(value)
        return [value]

    candidates: Iterable[Any] = []
    if "entries" in annotation:
        candidates = _normalize_candidates(annotation.get("entries"))
    elif "minute_entries" in annotation:
        candidates = _normalize_candidates(annotation.get("minute_entries"))
    elif "entry" in annotation:
        candidates = [annotation.get("entry")]
    elif "minute_entry" in annotation:
        candidates = [annotation.get("minute_entry")]

    return sum(1 for item in candidates if item is None)


def report_null_insertions(transcript_paths: List[Path]) -> None:
    print("\n=== Null insertions per annotation (per JSON) ===")
    for path in transcript_paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # pragma: no cover - defensive logging only
            logging.warning("Unable to read %s for null insertion audit: %s", path, exc)
            continue

        annotations = data.get("annotations")
        if annotations:
            print(f"{path.name}:")
            for idx, annotation in enumerate(annotations):
                null_count = _count_null_insertions(annotation)
                print(f"  annotation {idx}: {null_count} null insertion(s)")
            continue

        transcript_level = data.get("transcript") or data.get("minutes") or []
        total_nulls = 0
        for entry in transcript_level:
            total_nulls += _count_null_insertions(entry)
            if not isinstance(entry, dict):
                continue

            for key in ("entries", "minute_entries"):
                nested_candidates = entry.get(key)
                if isinstance(nested_candidates, list):
                    for nested in nested_candidates:
                        total_nulls += _count_null_insertions(nested)

            for nested_key in ("entry", "minute_entry"):
                nested_obj = entry.get(nested_key)
                total_nulls += _count_null_insertions(nested_obj)

        print(f"{path.name}: {total_nulls} null insertion(s) (transcript-level scan)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run minimal inference with saved models and write predictions."
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help=(
            "Use XGBoost models saved by minimal_inference.py (trained_models*/ directories) "
            "instead of the default trained_models_transcripts/minutes set."
        ),
    )
    minutes_group = parser.add_mutually_exclusive_group()
    minutes_group.add_argument(
        "--minutes",
        action="store_true",
        help="Use minutes-style transcripts and matching saved models.",
    )
    minutes_group.add_argument(
        "--all",
        action="store_true",
        help=(
            "Process both minutes and transcript JSONs together using the default"
            " (non-minutes) saved models."
        ),
    )
    parser.add_argument(
        "--logit",
        action="store_true",
        help="Use multinomial logistic regression models instead of XGBoost.",
    )
    parser.add_argument(
        "--norm",
        action="store_true",
        help=(
            "Normalize selected features to within-document percentiles before applying saved models."
        ),
    )
    parser.add_argument(
        "--training",
        action="store_true",
        help="Process training annotation files (paired with --minutes if desired).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing saved construct models. Defaults to"
            " trained_models_transcripts or trained_models_minutes based on"
            " --minutes."
        ),
    )
    parser.add_argument(
        "--confusion-output-dir",
        type=Path,
        default=Path("confusion_matrices"),
        help="Directory for per-construct confusion matrix JSON outputs.",
    )
    parser.add_argument(
        "--skip-existing-confusions",
        action="store_true",
        help="Do not overwrite existing confusion matrix JSON files.",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help=(
            "Optional subset of prediction JSON files to process. Accepts the"
            " same file filters forwarded by orchestrate_inference_pipeline.py."
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
    )

    minutes_mode = args.minutes and not args.all
    remove_constructiveness_base_feature_for_minutes(minutes_mode)

    requested_model_type = "logit" if args.logit else "xgb"
    model_dir = args.model_dir
    if model_dir is None:
        if args.test:
            if args.logit:
                model_dir = (
                    Path("trained_models_logit_minutes")
                    if minutes_mode
                    else Path("trained_models_logit")
                )
            else:
                model_dir = (
                    Path("trained_models_minutes")
                    if minutes_mode
                    else Path("trained_models")
                )
        else:
            if args.logit:
                model_dir = (
                    DEFAULT_MODEL_DIR_LOGIT_MINUTES
                    if minutes_mode
                    else DEFAULT_MODEL_DIR_LOGIT
                )
            else:
                model_dir = (
                    DEFAULT_MODEL_DIR_MINUTES if minutes_mode else DEFAULT_MODEL_DIR
                )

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
        allowed_files=args.files,
    )
    report_null_insertions(transcript_paths)
    model_artifacts: Dict[str, Optional[Dict[str, Any]]] = {}
    require_percentiles = bool(args.norm)
    for construct in LABEL_SETS:
        artifact = load_model_artifacts(
            construct,
            model_dir,
            minutes_mode=minutes_mode,
            expected_model_type=requested_model_type,
        )
        model_artifacts[construct] = artifact
        if artifact and artifact.get("use_document_percentiles"):
            require_percentiles = True

    if require_percentiles:
        transcript_rows = apply_document_percentiles(
            transcript_rows, DOCUMENT_PERCENTILE_FEATURES
        )

    logging.info("Applying saved NLP-only models from %s", model_dir)

    preds_by_construct: Dict[str, Optional[pd.Series]] = {}
    print("=== Minimal construct-level inference (saved models) ===")
    print(f"Sentiment model path: {sentiment_path}")
    print(f"Model type: {requested_model_type}")
    print(f"Document percentile normalization: {require_percentiles}")
    for construct in LABEL_SETS:
        artifact = model_artifacts.get(construct)
        if artifact is None:
            preds_by_construct[construct] = None
            continue

        res = predict_with_artifact(construct, transcript_rows, artifact)
        preds_by_construct[construct] = res.get("pred_labels_all")
        print(f"\nConstruct: {construct}")
        print(f"  Labeled examples: {res.get('n', 0)}")
        print(f"  Model type: {res.get('model_type')}")
        if res.get("source_files"):
            files = ", ".join(res["source_files"])
            print(f"  Source files: {files}")
        print(f"  κ (saved model):   {res.get('kappa_saved')}")
        print("  Confusion (saved model):")
        print("\n".join(format_confusion_lines(res.get("confusion_saved"))))

        output_path = args.confusion_output_dir / f"{construct}_confusion.json"
        if args.skip_existing_confusions and output_path.exists():
            logging.info(
                "Skipping write for %s confusion matrix because %s exists",
                construct,
                output_path,
            )
        else:
            save_confusion_matrix_json(
                construct,
                res.get("confusion_saved"),
                args.confusion_output_dir,
                metadata={
                    "kappa_saved": res.get("kappa_saved"),
                    "labeled_examples": res.get("n"),
                    "source_files": res.get("source_files"),
                    "minutes_mode": minutes_mode,
                    "training_mode": args.training,
                    "model_dir": str(model_dir),
                    "sentiment_model_path": str(sentiment_path),
                    "model_type": res.get("model_type"),
                    "use_document_percentiles": require_percentiles,
                },
            )

    pred_lookup = build_prediction_lookup(transcript_rows, preds_by_construct)
    if pred_lookup:
        apply_predictions_to_files(pred_lookup, transcript_paths)


if __name__ == "__main__":
    main()
