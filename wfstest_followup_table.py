"""Extract follow-up passages from ``wfstest_predictions.jsonl``.

The script flattens the ``followup_passages`` field written by ``wfstest.py``
into a tab-separated table of sentiment quintiles and ``followup_content``.
Duplicate passages (common when windows overlap) are skipped per source file
so the table keeps one copy of each follow-up passage in order.

It also emits a second TSV pairing each target passage with its follow-up
passages and the ``addressed_probability`` bucketed into qualitative labels.

JSON mirrors of both tables are written alongside the TSV files for easier
post-processing.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Sequence, Tuple

FollowupRow = Tuple[float | None, str]
LabeledFollowupRow = Tuple[str | None, str]
PredictionRow = Dict[str, Any]
PairRow = Tuple[str, str, str]


def percentile(sorted_scores: Sequence[float], fraction: float) -> float:
    """Return the percentile value using linear interpolation."""

    if not 0 <= fraction <= 1:
        raise ValueError("Fraction must be between 0 and 1 inclusive.")

    if not sorted_scores:
        raise ValueError("Cannot compute percentiles of an empty list.")

    if len(sorted_scores) == 1:
        return sorted_scores[0]

    position = (len(sorted_scores) - 1) * fraction
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_scores) - 1)

    lower_value = sorted_scores[lower_index]
    upper_value = sorted_scores[upper_index]
    weight = position - lower_index

    if upper_index == lower_index:
        return lower_value

    return lower_value + (upper_value - lower_value) * weight


def compute_quintile_thresholds(scores: Sequence[float]) -> List[float]:
    """Compute score thresholds that split the data into five quintiles."""

    if not scores:
        return []

    sorted_scores = sorted(scores)
    return [percentile(sorted_scores, fraction) for fraction in (0.2, 0.4, 0.6, 0.8)]


def score_to_quintile_label(score: float, thresholds: Sequence[float]) -> str:
    labels = ["Very negative", "Negative", "Neutral", "Positive", "Very positive"]

    if not thresholds:
        return ""

    q1, q2, q3, q4 = thresholds

    if score <= q1:
        return labels[0]
    if score <= q2:
        return labels[1]
    if score <= q3:
        return labels[2]
    if score <= q4:
        return labels[3]
    return labels[4]


def addressed_probability_label(probability: float | None) -> str | None:
    """Map an addressed probability into qualitative buckets.

    The scale mirrors five evenly spaced ranges so the resulting labels align
    with the quintile-style sentiment buckets used elsewhere in the script.
    """

    if probability is None:
        return None

    clamped = max(0.0, min(1.0, probability))
    if clamped <= 0.2:
        return "Very low"
    if clamped <= 0.4:
        return "Low"
    if clamped <= 0.6:
        return "Ambiguous"
    if clamped <= 0.8:
        return "High"
    return "Very high"


def label_followups_by_quintile(rows: Sequence[FollowupRow]) -> List[LabeledFollowupRow]:
    """Replace raw scores with a quintile label spanning five sentiment buckets."""

    scores = [score for score, _ in rows if isinstance(score, (int, float))]
    thresholds = compute_quintile_thresholds(scores)

    labeled_rows: List[LabeledFollowupRow] = []
    for score, content in rows:
        if score is None:
            labeled_rows.append((None, content))
            continue
        labeled_rows.append((score_to_quintile_label(score, thresholds), content))
    return labeled_rows


def load_predictions(path: Path) -> List[PredictionRow]:
    """Read JSONL predictions created by ``wfstest.py``.

    Empty lines are ignored so ad-hoc edits do not break parsing.
    """

    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")

    rows: List[PredictionRow] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def iter_unique_followups(predictions: Sequence[PredictionRow]) -> Iterator[FollowupRow]:
    """Yield follow-up passages while skipping duplicates per file."""

    seen_by_file: Dict[str, set[str]] = {}

    for row in predictions:
        file_key = str(row.get("file") or "")
        seen = seen_by_file.setdefault(file_key, set())

        for passage in row.get("followup_passages", []):
            content = passage.get("followup_content")
            if not isinstance(content, str):
                continue
            normalized = content.strip()
            if not normalized or normalized in seen:
                continue

            seen.add(normalized)
            yield passage.get("sentiment_score"), normalized


def iter_target_followup_pairs(predictions: Sequence[PredictionRow]) -> Iterator[PairRow]:
    """Yield target/follow-up pairs with addressed probability labels."""

    for row in predictions:
        target = row.get("target passage")
        if not isinstance(target, str) or not target.strip():
            continue

        for passage in row.get("followup_passages", []):
            followup_content = passage.get("followup_content")
            if not isinstance(followup_content, str):
                continue

            label = addressed_probability_label(passage.get("addressed_probability"))
            yield target, followup_content, label or ""


def _sanitize_cell(value: str) -> str:
    return value.replace("\t", " ").replace("\n", " ").strip()


def write_table(rows: Iterable[LabeledFollowupRow], output_path: Path) -> int:
    """Write a TSV with ``sentiment_label`` and ``followup_content`` columns.

    Newlines and tabs within content are flattened so each passage sits on a
    single line in the output table. The function returns the number of rows
    written (excluding the header).
    """

    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        f.write("sentiment_label\tfollowup_content\n")
        for score, content in rows:
            count += 1
            safe_content = _sanitize_cell(content)
            score_str = "" if score is None else str(score)
            f.write(f"{score_str}\t{safe_content}\n")
    return count


def write_table_json(rows: Iterable[LabeledFollowupRow], output_path: Path) -> int:
    """Write a JSON array mirroring the follow-up TSV output."""

    serialized = [
        {
            "sentiment_label": "" if score is None else score,
            "followup_content": _sanitize_cell(content),
        }
        for score, content in rows
    ]

    output_path.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(serialized)


def write_pair_table(rows: Iterable[PairRow], output_path: Path) -> int:
    """Write a TSV with target/follow-up pairs and addressed labels."""

    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        f.write("target_passage\tfollowup_content\taddressed_probability\n")
        for target, followup, addressed in rows:
            count += 1
            safe_target = _sanitize_cell(target)
            safe_followup = _sanitize_cell(followup)
            f.write(f"{safe_target}\t{safe_followup}\t{addressed}\n")
    return count


def write_pair_table_json(rows: Iterable[PairRow], output_path: Path) -> int:
    """Write a JSON array mirroring the pair TSV output."""

    serialized = [
        {
            "target_passage": _sanitize_cell(target),
            "followup_content": _sanitize_cell(followup),
            "addressed_probability": addressed,
        }
        for target, followup, addressed in rows
    ]

    output_path.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(serialized)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Flatten follow-up passages from wfstest predictions into a table."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("wfstest_predictions.jsonl"),
        help="Path to wfstest_predictions.jsonl (JSONL with followup_passages).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("wfstest_followup_table.tsv"),
        help="Where to write the TSV table of follow-up passages.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path("wfstest_followup_table.json"),
        help="Where to write a JSON array mirroring the follow-up TSV table.",
    )
    parser.add_argument(
        "--pairs-output",
        type=Path,
        default=Path("wfstest_followup_pairs.tsv"),
        help=(
            "Where to write the TSV table pairing target passages with follow-up "
            "responses and addressed probability buckets."
        ),
    )
    parser.add_argument(
        "--pairs-json-output",
        type=Path,
        default=Path("wfstest_followup_pairs.json"),
        help=(
            "Where to write a JSON array mirroring the target/follow-up pairs table."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions = load_predictions(args.predictions)
    if not predictions:
        raise SystemExit("No predictions found in the input file.")

    rows = list(iter_unique_followups(predictions))
    if not rows:
        raise SystemExit("No follow-up passages present in predictions.")

    labeled_rows = label_followups_by_quintile(rows)
    count = write_table(labeled_rows, args.output)
    print(f"Wrote {count} follow-up passages to {args.output}")

    json_count = write_table_json(labeled_rows, args.json_output)
    print(f"Wrote {json_count} follow-up passages to {args.json_output}")

    pairs = list(iter_target_followup_pairs(predictions))
    if not pairs:
        raise SystemExit("No target/follow-up pairs present in predictions.")

    pair_count = write_pair_table(pairs, args.pairs_output)
    print(f"Wrote {pair_count} target/follow-up pairs to {args.pairs_output}")

    pair_json_count = write_pair_table_json(pairs, args.pairs_json_output)
    print(
        f"Wrote {pair_json_count} target/follow-up pairs to {args.pairs_json_output}"
    )


if __name__ == "__main__":
    main()
