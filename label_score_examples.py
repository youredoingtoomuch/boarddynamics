#!/usr/bin/env python3
"""
Find label-score agreement examples across redundancy, focus, importance,
and response valence constructs.

The script walks ``generated_transcripts_with_predictions`` (or a custom
``--input-dir``) for JSON payloads, computes construct-aligned scores,
assigns percentile ranks, and surfaces entries where the label agrees with
the percentile band:
- High labels (e.g., ``redundant``) -> 90th percentile or above
- Low labels (e.g., ``topic_novel``) -> 10th percentile or below
- Intermediate labels (e.g., ``incremental``) -> 40–60th percentile

Output examples capture the target passage plus contextual snippets
(preceding for redundancy/focus, following for importance/valence) to aid
manual review.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_INPUT_DIR = Path("generated_transcripts_with_predictions")
DEFAULT_OUTPUT = Path("label_score_examples.json")

HIGH_PCT = 0.9
LOW_PCT = 0.1
MID_LOW_PCT = 0.4
MID_HIGH_PCT = 0.6

REDUNDANCY_FIELDS = [
    "topic_novelty",
    "rehash",
    "redundant_words",
    "recent_similarity_ratio",
    "embed_sim",
    "score_topic_shift",
]

CONTEXT_FIELDS = ["target_passage", "target_sentence", "minute", "content"]
CONTEXT_WINDOW = 3


def normalize_file_base(filename: Optional[str]) -> str:
    if not filename:
        return ""
    name = Path(filename).name
    return name.split(".", 1)[0]


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        if isinstance(value, bool):
            return None
        result = float(value)
        if math.isnan(result):
            return None
        return result
    except (TypeError, ValueError):
        return None


def extract_passage(entry: Dict[str, Any]) -> Optional[str]:
    for field in CONTEXT_FIELDS:
        value = entry.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return None


def serialize_speaker_context(entry: Dict[str, Any]) -> Dict[str, Any]:
    context: Dict[str, Any] = {"speaker": entry.get("speaker")}
    passage = extract_passage(entry)
    if passage:
        context["passage"] = passage
    comment = entry.get("comment")
    if isinstance(comment, str) and comment.strip():
        context["comment"] = comment
    return context


def previous_speakers(entries: List[Dict[str, Any]], idx: int, limit: int = CONTEXT_WINDOW) -> List[Dict[str, Any]]:
    speakers: List[Dict[str, Any]] = []
    cursor = idx - 1
    while cursor >= 0 and len(speakers) < limit:
        speakers.append(serialize_speaker_context(entries[cursor]))
        cursor -= 1
    return speakers


def following_speakers(entries: List[Dict[str, Any]], idx: int, limit: int = CONTEXT_WINDOW) -> List[Dict[str, Any]]:
    speakers: List[Dict[str, Any]] = []
    cursor = idx + 1
    while cursor < len(entries) and len(speakers) < limit:
        speakers.append(serialize_speaker_context(entries[cursor]))
        cursor += 1
    return speakers


def percentile_ranks(values: Sequence[Optional[float]]) -> List[Optional[float]]:
    enumerated = [(idx, v) for idx, v in enumerate(values) if v is not None and not math.isnan(v)]
    n = len(enumerated)
    if n == 0:
        return [None] * len(values)

    sorted_vals = sorted(enumerated, key=lambda pair: pair[1])
    result: List[Optional[float]] = [None] * len(values)

    pos = 0
    while pos < n:
        start = pos
        current = sorted_vals[pos][1]
        while pos < n and sorted_vals[pos][1] == current:
            pos += 1
        end = pos - 1
        avg_rank = ((start + end) / 2) + 1
        percentile = avg_rank / n
        for i in range(start, end + 1):
            original_idx = sorted_vals[i][0]
            result[original_idx] = percentile

    return result


def pick_entries(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    if "transcript" in payload:
        return payload["transcript"]
    if "minutes" in payload:
        return payload["minutes"]
    return []


def ensure_file_bases(entries: List[Dict[str, Any]], default_base: str) -> None:
    for entry in entries:
        if entry.get("file_base"):
            continue
        candidate = entry.get("base_file") or entry.get("source_file")
        entry["file_base"] = normalize_file_base(candidate or default_base)


def compute_rescaled_fields(entries: List[Dict[str, Any]]) -> Dict[str, List[Optional[float]]]:
    field_values: Dict[str, List[Optional[float]]] = {field: [] for field in REDUNDANCY_FIELDS}
    file_bases = [entry.get("file_base", "") for entry in entries]

    for entry in entries:
        for field in REDUNDANCY_FIELDS:
            raw = entry.get(field)
            field_values[field].append(safe_float(raw))

    rescaled: Dict[str, List[Optional[float]]] = {}
    for field in ("topic_novelty", "rehash", "redundant_words"):
        values = field_values[field]
        rescaled[field] = document_percentiles(values, file_bases)

    return {**field_values, **rescaled}


def document_percentiles(values: Sequence[Optional[float]], file_bases: Sequence[str]) -> List[Optional[float]]:
    result: List[Optional[float]] = [None] * len(values)
    grouped: Dict[str, List[int]] = {}

    for idx, base in enumerate(file_bases):
        if values[idx] is None or (isinstance(values[idx], float) and math.isnan(values[idx])):
            continue
        grouped.setdefault(base, []).append(idx)

    for indices in grouped.values():
        subset = [values[i] for i in indices]
        subset_ranks = percentile_ranks(subset)
        for local_idx, global_idx in enumerate(indices):
            result[global_idx] = subset_ranks[local_idx]

    return result


def compute_redundancy_scores(entries: List[Dict[str, Any]], field_values: Dict[str, List[Optional[float]]]) -> List[Optional[float]]:
    scores: List[Optional[float]] = []
    for idx, _ in enumerate(entries):
        topic_pct = field_values.get("topic_novelty", [None] * len(entries))[idx]
        rehash_pct = field_values.get("rehash", [None] * len(entries))[idx]
        redundant_pct = field_values.get("redundant_words", [None] * len(entries))[idx]
        recent_ratio = field_values.get("recent_similarity_ratio", [None] * len(entries))[idx]
        embed_sim = field_values.get("embed_sim", [None] * len(entries))[idx]
        topic_shift = field_values.get("score_topic_shift", [None] * len(entries))[idx]

        if topic_pct is None and all(
            value is None for value in (rehash_pct, redundant_pct, recent_ratio, embed_sim, topic_shift)
        ):
            scores.append(None)
            continue

        score = (topic_pct or 0.0)
        score -= rehash_pct or 0.0
        score -= redundant_pct or 0.0
        score -= recent_ratio or 0.0
        score -= embed_sim or 0.0
        score += topic_shift or 0.0
        scores.append(score)
    return scores


def compute_importance_scores(entries_with_context: List[Dict[str, Any]]) -> List[Optional[float]]:
    fields = ["forward_clusters", "forward_words", "future_name_mentions", "influence"]
    per_field_values: Dict[str, List[Optional[float]]] = {field: [] for field in fields}
    for ctx in entries_with_context:
        entry = ctx["entry"]
        for field in fields:
            per_field_values[field].append(safe_float(entry.get(field)))

    per_field_percentiles = {field: percentile_ranks(values) for field, values in per_field_values.items()}

    scores: List[Optional[float]] = []
    for idx in range(len(entries_with_context)):
        components = [per_field_percentiles[field][idx] for field in fields]
        if all(val is None for val in components):
            scores.append(None)
            continue
        scores.append(sum(val or 0.0 for val in components))
    return scores


def compute_valence_scores(entries_with_context: List[Dict[str, Any]]) -> List[Optional[float]]:
    fields = ["weighted_future_sentiment", "valence_words"]
    per_field_values: Dict[str, List[Optional[float]]] = {field: [] for field in fields}
    for ctx in entries_with_context:
        entry = ctx["entry"]
        for field in fields:
            per_field_values[field].append(safe_float(entry.get(field)))

    per_field_percentiles = {field: percentile_ranks(values) for field, values in per_field_values.items()}

    scores: List[Optional[float]] = []
    for idx in range(len(entries_with_context)):
        components = [per_field_percentiles[field][idx] for field in fields]
        if all(val is None for val in components):
            scores.append(None)
            continue
        scores.append(sum(val or 0.0 for val in components))
    return scores


def compute_expertise_scores(
    entries_with_context: List[Dict[str, Any]]
) -> Tuple[
    List[Optional[float]],
    List[Optional[float]],
    List[Optional[float]],
    List[Optional[float]],
    List[Optional[float]],
    List[Optional[float]],
]:
    def sum_components(components: Sequence[Tuple[Optional[float], float]]) -> Optional[float]:
        values = [value * weight for value, weight in components if value is not None]
        if not values:
            return None
        return sum(values)

    expertise_entries: List[Dict[str, Any]] = []
    for idx, ctx in enumerate(entries_with_context):
        entry = ctx["entry"]
        if entry.get("expertise") is None:
            continue
        vagueness = entry.get("vagueness_score")
        if vagueness is None:
            vagueness = entry.get("vagueness")
        expertise_entries.append(
            {
                "entry": entry,
                "index": idx,
                "expertise_label": str(entry.get("expertise")).lower(),
                "dbpedia": safe_float(entry.get("dbpedia_coverage_strict")),
                "substantiveness": safe_float(entry.get("substantiveness_score")),
                "length_chars": safe_float(entry.get("length_chars")),
                "key_words": safe_float(entry.get("key_words")),
                "vagueness": safe_float(vagueness),
                "ack_alignment": safe_float(entry.get("constructiveness_score_acknowledgement_alignment")),
                "speaker_words": safe_float(entry.get("speaker_words")),
            }
        )

    if not expertise_entries:
        return (
            [None] * len(entries_with_context),
            [None] * len(entries_with_context),
            [None] * len(entries_with_context),
            [None] * len(entries_with_context),
            [None] * len(entries_with_context),
            [None] * len(entries_with_context),
        )

    dbpedia_pct = percentile_ranks([entry["dbpedia"] for entry in expertise_entries])
    substantiveness_pct = percentile_ranks([entry["substantiveness"] for entry in expertise_entries])
    length_pct = percentile_ranks([entry["length_chars"] for entry in expertise_entries])
    key_words_pct = percentile_ranks([entry["key_words"] for entry in expertise_entries])
    vagueness_pct = percentile_ranks([entry["vagueness"] for entry in expertise_entries])
    ack_alignment_pct = percentile_ranks([entry["ack_alignment"] for entry in expertise_entries])
    speaker_words_pct = percentile_ranks([entry["speaker_words"] for entry in expertise_entries])

    expertise_scores: List[Optional[float]] = []
    for idx, _ in enumerate(expertise_entries):
        expertise_scores.append(
            sum_components(
                [
                    (dbpedia_pct[idx], 1.0),
                    (substantiveness_pct[idx], 1.0),
                    (length_pct[idx], 1.0),
                    (ack_alignment_pct[idx], 1.0),
                    (key_words_pct[idx], -1.0),
                    (vagueness_pct[idx], -1.0),
                ]
            )
        )

    expertise_percentiles = percentile_ranks(expertise_scores)

    incisive_scores: List[Optional[float]] = []
    mistake_scores: List[Optional[float]] = []
    for idx, score in enumerate(expertise_scores):
        if score is None:
            incisive_scores.append(None)
            mistake_scores.append(None)
            continue
        incisive_scores.append(sum_components([(score, 1.0), (speaker_words_pct[idx], -1.0)]))
        mistake_scores.append(sum_components([(score, 1.0), (speaker_words_pct[idx], 1.0)]))

    incisive_percentiles = percentile_ranks(incisive_scores)
    mistake_percentiles = percentile_ranks(mistake_scores)

    scores_out: List[Optional[float]] = [None] * len(entries_with_context)
    percentiles_out: List[Optional[float]] = [None] * len(entries_with_context)
    incisive_out: List[Optional[float]] = [None] * len(entries_with_context)
    incisive_pct_out: List[Optional[float]] = [None] * len(entries_with_context)
    mistake_out: List[Optional[float]] = [None] * len(entries_with_context)
    mistake_pct_out: List[Optional[float]] = [None] * len(entries_with_context)

    for idx, entry in enumerate(expertise_entries):
        target_idx = entry["index"]
        scores_out[target_idx] = expertise_scores[idx]
        percentiles_out[target_idx] = expertise_percentiles[idx]
        incisive_out[target_idx] = incisive_scores[idx]
        incisive_pct_out[target_idx] = incisive_percentiles[idx]
        mistake_out[target_idx] = mistake_scores[idx]
        mistake_pct_out[target_idx] = mistake_percentiles[idx]

    return (
        scores_out,
        percentiles_out,
        incisive_out,
        incisive_pct_out,
        mistake_out,
        mistake_pct_out,
    )


def select_best_example(
    candidates: List[Dict[str, Any]], strategy: str = "max_percentile"
) -> List[Dict[str, Any]]:
    if not candidates:
        return []

    if strategy == "max_percentile":
        key_fn = lambda item: (item.get("score_percentile") or float("-inf"), item.get("score") or float("-inf"))
        best = max(candidates, key=key_fn)
    elif strategy == "min_percentile":
        key_fn = lambda item: (item.get("score_percentile") or float("inf"), item.get("score") or float("inf"))
        best = min(candidates, key=key_fn)
    elif strategy == "mid_percentile":
        key_fn = lambda item: (abs((item.get("score_percentile") or 0.5) - 0.5),)
        best = min(candidates, key=key_fn)
    else:
        best = candidates[0]

    return [best]


def reduce_to_single_examples(
    results: Dict[str, List[Dict[str, Any]]], strategies: Dict[str, str]
) -> Dict[str, List[Dict[str, Any]]]:
    return {label: select_best_example(entries, strategies.get(label, "max_percentile")) for label, entries in results.items()}


def apply_label_fallback(
    primary: Dict[str, List[Dict[str, Any]]], fallback: Dict[str, List[Dict[str, Any]]]
) -> Dict[str, List[Dict[str, Any]]]:
    merged: Dict[str, List[Dict[str, Any]]] = {}
    for label in primary:
        merged[label] = primary[label] if primary[label] else fallback.get(label, [])
    return merged


def build_redundancy_examples(
    entries_with_context: List[Dict[str, Any]], percentiles: List[Optional[float]]
) -> Dict[str, List[Dict[str, Any]]]:
    results: Dict[str, List[Dict[str, Any]]] = {"redundant": [], "topic_novel": [], "incremental": []}
    fallback: Dict[str, List[Dict[str, Any]]] = {"redundant": [], "topic_novel": [], "incremental": []}
    for idx, ctx in enumerate(entries_with_context):
        label = str(ctx["entry"].get("redundancy") or "").lower()
        score_pct = percentiles[idx]
        score_val = ctx.get("redundancy_score")
        if score_pct is None or score_val is None:
            continue
        preceding = previous_speakers(ctx["entries"], ctx["index"])
        if len(preceding) < CONTEXT_WINDOW:
            continue

        if label not in results:
            continue
        example = {
            "file": Path(ctx["file"]).name,
            "entry_index": ctx["entry"].get("entry_idx", ctx["entry"].get("index")),
            "score": score_val,
            "score_percentile": score_pct,
            "target_passage": extract_passage(ctx["entry"]),
            "target_speaker": ctx["entry"].get("speaker"),
            "preceding_passages": preceding,
        }
        fallback[label].append(example)
        if label == "redundant" and score_pct >= HIGH_PCT:
            results["redundant"].append(example)
        if label == "topic_novel" and score_pct <= LOW_PCT:
            results["topic_novel"].append(example)
        if label == "incremental" and MID_LOW_PCT <= score_pct <= MID_HIGH_PCT:
            results["incremental"].append(example)
    merged = apply_label_fallback(results, fallback)
    return reduce_to_single_examples(
        merged,
        {"redundant": "max_percentile", "topic_novel": "min_percentile", "incremental": "mid_percentile"},
    )


def build_focus_examples(
    entries_with_context: List[Dict[str, Any]],
    percentiles: List[Optional[float]],
    scores: List[Optional[float]],
) -> Dict[str, List[Dict[str, Any]]]:
    results: Dict[str, List[Dict[str, Any]]] = {"on_topic": [], "tangent": [], "callback": [], "sidetracked": []}
    fallback: Dict[str, List[Dict[str, Any]]] = {"on_topic": [], "tangent": [], "callback": [], "sidetracked": []}
    for idx, ctx in enumerate(entries_with_context):
        label = str(ctx["entry"].get("focus") or "").lower()
        score_pct = percentiles[idx]
        score_val = scores[idx]
        if score_pct is None or score_val is None:
            continue
        preceding = previous_speakers(ctx["entries"], ctx["index"])
        if len(preceding) < CONTEXT_WINDOW:
            continue

        if label not in results:
            continue

        example = {
            "file": Path(ctx["file"]).name,
            "entry_index": ctx["entry"].get("entry_idx", ctx["entry"].get("index")),
            "score": score_val,
            "score_percentile": score_pct,
            "focus": label,
            "target_passage": extract_passage(ctx["entry"]),
            "target_speaker": ctx["entry"].get("speaker"),
            "preceding_passages": preceding,
        }
        fallback[label].append(example)

        if label == "on_topic" and score_pct >= HIGH_PCT:
            results["on_topic"].append(example)
        elif label in {"tangent", "callback", "sidetracked"} and score_pct <= LOW_PCT:
            results[label].append(example)
    merged = apply_label_fallback(results, fallback)
    return reduce_to_single_examples(
        merged,
        {
            "on_topic": "max_percentile",
            "tangent": "min_percentile",
            "callback": "min_percentile",
            "sidetracked": "min_percentile",
        },
    )


def compute_focus_scores(
    entries_with_context: List[Dict[str, Any]]
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    def sum_components(components: Sequence[Tuple[Optional[float], float]]) -> Optional[float]:
        values = [value * weight for value, weight in components if value is not None]
        if not values:
            return None
        return sum(values)

    focus_entries: List[Dict[str, Any]] = []
    for idx, ctx in enumerate(entries_with_context):
        entry = ctx["entry"]
        if entry.get("focus") is None:
            continue
        constructiveness = entry.get("constructiveness_score_topic_shift")
        if constructiveness is None and isinstance(entry.get("constructiveness_scores"), dict):
            constructiveness = entry["constructiveness_scores"].get("topic_shift")
        vagueness = entry.get("vagueness")
        if vagueness is None:
            vagueness = entry.get("vagueness_score")
        is_minutes = entry.get("minute") is not None and not entry.get("content")
        focus_entries.append(
            {
                "entry": entry,
                "index": idx,
                "focus_label": str(entry.get("focus")).lower(),
                "constructiveness": safe_float(constructiveness),
                "focus_score": safe_float(entry.get("focus_score")),
                "rehash": safe_float(entry.get("rehash")),
                "embed_sim": safe_float(entry.get("embed_sim")),
                "topic_novelty": safe_float(entry.get("topic_novelty")),
                "vagueness": safe_float(vagueness),
                "is_minutes": is_minutes,
                "decision_resolution": safe_float(entry.get("constructiveness_score_decision_resolution")),
                "analysis_explanation": safe_float(entry.get("constructiveness_score_analysis_explanation")),
                "action_assignment": safe_float(entry.get("constructiveness_score_action_assignment")),
                "info_only_status": safe_float(entry.get("constructiveness_score_info_only_status")),
                "recent_similarity_ratio": safe_float(entry.get("recent_similarity_ratio")),
            }
        )

    if not focus_entries:
        return [None] * len(entries_with_context), [None] * len(entries_with_context)

    focus_score_pct = percentile_ranks([entry["focus_score"] for entry in focus_entries])
    rehash_pct = percentile_ranks([entry["rehash"] for entry in focus_entries])
    embed_sim_pct = percentile_ranks([entry["embed_sim"] for entry in focus_entries])
    topic_novelty_pct = percentile_ranks([entry["topic_novelty"] for entry in focus_entries])
    vagueness_pct = percentile_ranks([entry["vagueness"] for entry in focus_entries])

    tangent_scores: List[Optional[float]] = []
    callback_scores: List[Optional[float]] = []
    sidetracked_scores: List[Optional[float]] = []
    on_topic_scores: List[Optional[float]] = []

    for idx, entry in enumerate(focus_entries):
        constr = entry["constructiveness"]
        fs_pct = focus_score_pct[idx]
        rh_pct = rehash_pct[idx]
        es_pct = embed_sim_pct[idx]
        tn_pct = topic_novelty_pct[idx]
        vg_pct = vagueness_pct[idx]
        tangent_score = sum_components([(constr, 1.0), (fs_pct, -1.0), (rh_pct, -1.0), (es_pct, -1.0)])
        callback_score = sum_components([(rh_pct, 1.0), (tn_pct, -1.0), (vg_pct, -1.0), (es_pct, 1.0)])
        sidetracked_score = sum_components([(fs_pct, 1.0), (constr, -1.0), (es_pct, -1.0)])

        if entry["is_minutes"]:
            on_topic_adjust = sum_components(
                [
                    (entry["decision_resolution"], 2.0),
                    (entry["analysis_explanation"], 1.0),
                    (entry["action_assignment"], -1.0),
                ]
            )
            callback_adjust = sum_components(
                [(entry["decision_resolution"], 1.0), (entry["recent_similarity_ratio"], 1.0)]
            )
            sidetracked_adjust = sum_components(
                [(entry["info_only_status"], 1.0), (entry["decision_resolution"], -1.0)]
            )
            tangent_adjust = sum_components(
                [(entry["info_only_status"], -1.0), (entry["recent_similarity_ratio"], -1.0)]
            )
            tangent_score = sum_components([(tangent_score, 1.0), (tangent_adjust, 1.0)])
            callback_score = sum_components([(callback_score, 1.0), (callback_adjust, 1.0)])
            sidetracked_score = sum_components([(sidetracked_score, 1.0), (sidetracked_adjust, 1.0)])
            entry["on_topic_adjust"] = on_topic_adjust
        else:
            entry["on_topic_adjust"] = None

        tangent_scores.append(tangent_score)
        callback_scores.append(callback_score)
        sidetracked_scores.append(sidetracked_score)

    tangent_pct = percentile_ranks(tangent_scores)
    callback_pct = percentile_ranks(callback_scores)
    sidetracked_pct = percentile_ranks(sidetracked_scores)

    for idx, entry in enumerate(focus_entries):
        fs_pct = focus_score_pct[idx]
        on_topic_score = sum_components(
            [
                (fs_pct, 1.0),
                (sidetracked_scores[idx], -1.0),
                (tangent_scores[idx], -1.0),
                (callback_scores[idx], -1.0),
                (entry.get("on_topic_adjust"), 1.0),
            ]
        )
        on_topic_scores.append(on_topic_score)

    on_topic_pct = percentile_ranks(on_topic_scores)

    scores: List[Optional[float]] = [None] * len(entries_with_context)
    score_percentiles: List[Optional[float]] = [None] * len(entries_with_context)

    for idx, entry in enumerate(focus_entries):
        label = entry["focus_label"]
        target_idx = entry["index"]
        if label == "tangent":
            scores[target_idx] = tangent_scores[idx]
            score_percentiles[target_idx] = tangent_pct[idx]
        elif label == "callback":
            scores[target_idx] = callback_scores[idx]
            score_percentiles[target_idx] = callback_pct[idx]
        elif label == "sidetracked":
            scores[target_idx] = sidetracked_scores[idx]
            score_percentiles[target_idx] = sidetracked_pct[idx]
        elif label == "on_topic":
            scores[target_idx] = on_topic_scores[idx]
            score_percentiles[target_idx] = on_topic_pct[idx]

    return scores, score_percentiles


def build_importance_examples(
    entries_with_context: List[Dict[str, Any]], percentiles: List[Optional[float]], scores: List[Optional[float]]
) -> Dict[str, List[Dict[str, Any]]]:
    results: Dict[str, List[Dict[str, Any]]] = {"high": [], "ignored": [], "medium": []}
    fallback: Dict[str, List[Dict[str, Any]]] = {"high": [], "ignored": [], "medium": []}
    for idx, ctx in enumerate(entries_with_context):
        label = str(ctx["entry"].get("importance") or "").lower()
        score_pct = percentiles[idx]
        score_val = scores[idx]
        if score_pct is None or score_val is None:
            continue
        following = following_speakers(ctx["entries"], ctx["index"])
        if len(following) < CONTEXT_WINDOW:
            continue

        if label == "high":
            target_bucket = "high"
        elif label in {"ignored", "low"}:
            target_bucket = "ignored"
        elif label == "medium":
            target_bucket = "medium"
        else:
            continue

        example = {
            "file": Path(ctx["file"]).name,
            "entry_index": ctx["entry"].get("entry_idx", ctx["entry"].get("index")),
            "score": score_val,
            "score_percentile": score_pct,
            "importance": label,
            "target_passage": extract_passage(ctx["entry"]),
            "target_speaker": ctx["entry"].get("speaker"),
            "following_passages": following,
        }
        fallback[target_bucket].append(example)

        if label == "high" and score_pct >= HIGH_PCT:
            results["high"].append(example)
        elif label in {"ignored", "low"} and score_pct <= LOW_PCT:
            results["ignored"].append(example)
        elif label == "medium" and MID_LOW_PCT <= score_pct <= MID_HIGH_PCT:
            results["medium"].append(example)
    merged = apply_label_fallback(results, fallback)
    return reduce_to_single_examples(
        merged,
        {"high": "max_percentile", "ignored": "min_percentile", "medium": "mid_percentile"},
    )


def build_valence_examples(
    entries_with_context: List[Dict[str, Any]], percentiles: List[Optional[float]], scores: List[Optional[float]]
) -> Dict[str, List[Dict[str, Any]]]:
    results: Dict[str, List[Dict[str, Any]]] = {"popular": [], "unpopular": [], "neutral": [], "mixed_response": []}
    fallback: Dict[str, List[Dict[str, Any]]] = {"popular": [], "unpopular": [], "neutral": [], "mixed_response": []}
    for idx, ctx in enumerate(entries_with_context):
        label = str(ctx["entry"].get("response_valence_triggered") or "").lower()
        score_pct = percentiles[idx]
        score_val = scores[idx]
        if score_pct is None or score_val is None:
            continue
        following = following_speakers(ctx["entries"], ctx["index"])
        if len(following) < CONTEXT_WINDOW:
            continue

        if label not in results:
            continue

        example = {
            "file": Path(ctx["file"]).name,
            "entry_index": ctx["entry"].get("entry_idx", ctx["entry"].get("index")),
            "score": score_val,
            "score_percentile": score_pct,
            "response_valence": label,
            "target_passage": extract_passage(ctx["entry"]),
            "target_speaker": ctx["entry"].get("speaker"),
            "following_passages": following,
        }
        fallback[label].append(example)

        if label == "popular" and score_pct >= HIGH_PCT:
            results["popular"].append(example)
        elif label == "unpopular" and score_pct <= LOW_PCT:
            results["unpopular"].append(example)
        elif label in {"neutral", "mixed_response"} and MID_LOW_PCT <= score_pct <= MID_HIGH_PCT:
            results[label].append(example)
    merged = apply_label_fallback(results, fallback)
    return reduce_to_single_examples(
        merged,
        {
            "popular": "max_percentile",
            "unpopular": "min_percentile",
            "neutral": "mid_percentile",
            "mixed_response": "mid_percentile",
        },
    )


def build_expertise_examples(
    entries_with_context: List[Dict[str, Any]],
    percentiles: List[Optional[float]],
    scores: List[Optional[float]],
    incisive_percentiles: List[Optional[float]],
    incisive_scores: List[Optional[float]],
    mistake_percentiles: List[Optional[float]],
    mistake_scores: List[Optional[float]],
) -> Dict[str, List[Dict[str, Any]]]:
    results: Dict[str, List[Dict[str, Any]]] = {
        "domain_expert": [],
        "reasonable": [],
        "vague": [],
        "incisive": [],
        "mistake": [],
    }
    fallback: Dict[str, List[Dict[str, Any]]] = {
        "domain_expert": [],
        "reasonable": [],
        "vague": [],
        "incisive": [],
        "mistake": [],
    }
    for idx, ctx in enumerate(entries_with_context):
        label = str(ctx["entry"].get("expertise") or "").lower()
        score_pct = percentiles[idx]
        score_val = scores[idx]
        preceding = previous_speakers(ctx["entries"], ctx["index"])
        if len(preceding) < CONTEXT_WINDOW:
            continue

        if score_pct is not None and score_val is not None and label in {"domain_expert", "reasonable", "vague"}:
            example = {
                "file": Path(ctx["file"]).name,
                "entry_index": ctx["entry"].get("entry_idx", ctx["entry"].get("index")),
                "score": score_val,
                "score_percentile": score_pct,
                "expertise": label,
                "target_passage": extract_passage(ctx["entry"]),
                "target_speaker": ctx["entry"].get("speaker"),
                "preceding_passages": preceding,
            }
            fallback[label].append(example)
            if label == "domain_expert" and score_pct >= HIGH_PCT:
                results["domain_expert"].append(example)
            elif label == "vague" and score_pct <= LOW_PCT:
                results["vague"].append(example)
            elif label == "reasonable" and MID_LOW_PCT <= score_pct <= MID_HIGH_PCT:
                results["reasonable"].append(example)

        incisive_pct = incisive_percentiles[idx]
        incisive_score = incisive_scores[idx]
        if label == "incisive" and incisive_pct is not None and incisive_score is not None:
            incisive_example = {
                "file": Path(ctx["file"]).name,
                "entry_index": ctx["entry"].get("entry_idx", ctx["entry"].get("index")),
                "score": incisive_score,
                "score_percentile": incisive_pct,
                "expertise": label,
                "target_passage": extract_passage(ctx["entry"]),
                "target_speaker": ctx["entry"].get("speaker"),
                "preceding_passages": preceding,
            }
            fallback["incisive"].append(incisive_example)
            if incisive_pct >= HIGH_PCT:
                results["incisive"].append(incisive_example)

        mistake_pct = mistake_percentiles[idx]
        mistake_score = mistake_scores[idx]
        if label == "mistake" and mistake_pct is not None and mistake_score is not None:
            mistake_example = {
                "file": Path(ctx["file"]).name,
                "entry_index": ctx["entry"].get("entry_idx", ctx["entry"].get("index")),
                "score": mistake_score,
                "score_percentile": mistake_pct,
                "expertise": label,
                "target_passage": extract_passage(ctx["entry"]),
                "target_speaker": ctx["entry"].get("speaker"),
                "preceding_passages": preceding,
            }
            fallback["mistake"].append(mistake_example)
            if mistake_pct >= HIGH_PCT:
                results["mistake"].append(mistake_example)

    merged = apply_label_fallback(results, fallback)
    return reduce_to_single_examples(
        merged,
        {
            "domain_expert": "max_percentile",
            "reasonable": "mid_percentile",
            "vague": "min_percentile",
            "incisive": "max_percentile",
            "mistake": "max_percentile",
        },
    )


def gather_entries(input_dir: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for json_file in sorted(input_dir.iterdir()):
        if json_file.suffix != ".json" or not json_file.is_file():
            continue
        payload = json.loads(json_file.read_text(encoding="utf-8"))
        entries = pick_entries(payload)
        if not entries:
            continue

        ensure_file_bases(entries, normalize_file_base(payload.get("source_file") or json_file.name))
        field_values = compute_rescaled_fields(entries)
        redundancy_scores = compute_redundancy_scores(entries, field_values)
        records.append({"file": json_file, "entries": entries, "redundancy_scores": redundancy_scores})
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.input_dir.exists():
        raise SystemExit(f"Input directory not found: {args.input_dir}")

    files_with_entries = gather_entries(args.input_dir)
    entries_with_context: List[Dict[str, Any]] = []
    for record in files_with_entries:
        entries = record["entries"]
        redundancy_scores = record["redundancy_scores"]
        for idx, entry in enumerate(entries):
            entries_with_context.append(
                {
                    "file": record["file"],
                    "entries": entries,
                    "entry": entry,
                    "index": idx,
                    "redundancy_score": redundancy_scores[idx],
                }
            )

    redundancy_percentiles = percentile_ranks([ctx.get("redundancy_score") for ctx in entries_with_context])
    focus_scores, focus_percentiles = compute_focus_scores(entries_with_context)

    importance_scores = compute_importance_scores(entries_with_context)
    importance_percentiles = percentile_ranks(importance_scores)

    valence_scores = compute_valence_scores(entries_with_context)
    valence_percentiles = percentile_ranks(valence_scores)

    (
        expertise_scores,
        expertise_percentiles,
        incisive_scores,
        incisive_percentiles,
        mistake_scores,
        mistake_percentiles,
    ) = compute_expertise_scores(entries_with_context)

    redundancy_examples = build_redundancy_examples(entries_with_context, redundancy_percentiles)
    focus_examples = build_focus_examples(entries_with_context, focus_percentiles, focus_scores)
    importance_examples = build_importance_examples(
        entries_with_context, importance_percentiles, importance_scores
    )
    valence_examples = build_valence_examples(entries_with_context, valence_percentiles, valence_scores)
    expertise_examples = build_expertise_examples(
        entries_with_context,
        expertise_percentiles,
        expertise_scores,
        incisive_percentiles,
        incisive_scores,
        mistake_percentiles,
        mistake_scores,
    )

    output_payload = {
        "redundancy": redundancy_examples,
        "focus": focus_examples,
        "importance": importance_examples,
        "response_valence": valence_examples,
        "expertise": expertise_examples,
    }

    args.output.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
    print(
        "Wrote examples to"
        f" {args.output} using {len(entries_with_context)} entries across {len(files_with_entries)} files"
    )


if __name__ == "__main__":
    main()
