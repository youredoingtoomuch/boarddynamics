#!/usr/bin/env python3
"""
Score transcript entries for redundancy and surface novel/redundant candidates.

The script also surfaces extreme focus examples (tangent, callback, sidetracked,
and on-topic ground truths) using percentile-based feature blends and returns
context windows alongside each flagged passage.

The script walks ``generated_transcripts_with_predictions`` (or a custom
``--input-dir``) for JSON files and computes a redundancy-inspired score for each
entry that includes a ground-truth construct. Scores combine percentile-scaled
novelty features in a manner consistent with ``minimal_inference`` percentiles
and the redundancy feature mix described in ``embed_merged2``.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_INPUT_DIR = Path("generated_transcripts_with_predictions")
DEFAULT_OUTPUT = Path("redundancy_score_extremes.json")


REDUNDANCY_FIELDS = [
    "topic_novelty",
    "rehash",
    "redundant_words",
    "recent_similarity_ratio",
    "embed_sim",
    "score_topic_shift",
]

GROUND_TRUTH_FIELDS = [
    "response_valence_triggered",
    "importance",
    "focus",
    "redundancy",
    "expertise",
]

CONTEXT_FIELDS = ["target_passage", "target_sentence", "minute", "content"]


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


def previous_speakers(entries: List[Dict[str, Any]], idx: int, limit: int = 4) -> List[Dict[str, Any]]:
    speakers: List[Dict[str, Any]] = []
    cursor = idx - 1
    while cursor >= 0 and len(speakers) < limit:
        speakers.append(serialize_speaker_context(entries[cursor]))
        cursor -= 1
    return speakers


def previous_passages(entries: List[Dict[str, Any]], idx: int, limit: int = 4) -> List[str]:
    passages: List[str] = []
    cursor = idx - 1
    while cursor >= 0 and len(passages) < limit:
        passage = extract_passage(entries[cursor])
        if passage:
            passages.append(passage)
        cursor -= 1
    return passages


def following_speakers(entries: List[Dict[str, Any]], idx: int, limit: int = 4) -> List[Dict[str, Any]]:
    speakers: List[Dict[str, Any]] = []
    cursor = idx + 1
    while cursor < len(entries) and len(speakers) < limit:
        speakers.append(serialize_speaker_context(entries[cursor]))
        cursor += 1
    return speakers


def percentile_ranks(values: Sequence[Optional[float]]) -> List[Optional[float]]:
    """Return percentile ranks (0-1) using average ranks for ties.

    Mirrors the logic used by ``minimal_inference.apply_document_percentiles``
    but implemented without pandas for lightweight use.
    """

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


def document_percentiles(values: Sequence[Optional[float]], file_bases: Sequence[str]) -> List[Optional[float]]:
    """Compute within-document percentile ranks mirroring ``minimal_inference``."""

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


def compute_scores(entries: List[Dict[str, Any]], field_values: Dict[str, List[Optional[float]]]) -> List[Optional[float]]:
    """Compute redundancy-oriented scores using percentile-scaled features."""
    scores: List[Optional[float]] = []
    for idx, entry in enumerate(entries):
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


def analyze_focus(
    files_with_entries: List[Dict[str, Any]], use_preds: bool = False
) -> Dict[str, List[Dict[str, Any]]]:
    focus_entries: List[Dict[str, Any]] = []
    for record in files_with_entries:
        entries = record["entries"]
        for idx, entry in enumerate(entries):
            if entry.get("focus") is None:
                continue
            if use_preds:
                pred_focus = entry.get("pred_focus")
                if pred_focus is None:
                    continue
                true_label = str(entry.get("focus")).lower()
                pred_label = str(pred_focus).lower()
                if true_label == pred_label:
                    continue
                focus_entries.append(
                    {
                        "entry": entry,
                        "entries": entries,
                        "index": idx,
                        "file": record["file"],
                        "focus_label": true_label,
                        "pred_focus": pred_focus,
                    }
                )
                continue

            constructiveness = entry.get("constructiveness_score_topic_shift")
            if constructiveness is None and isinstance(entry.get("constructiveness_scores"), dict):
                constructiveness = entry["constructiveness_scores"].get("topic_shift")
            vagueness = entry.get("vagueness")
            if vagueness is None:
                vagueness = entry.get("vagueness_score")
            focus_entries.append(
                {
                    "entry": entry,
                    "entries": entries,
                    "index": idx,
                    "file": record["file"],
                    "focus_label": str(entry.get("focus")).lower(),
                    "constructiveness": safe_float(constructiveness),
                    "focus_score": safe_float(entry.get("focus_score")),
                    "rehash": safe_float(entry.get("rehash")),
                    "embed_sim": safe_float(entry.get("embed_sim")),
                    "topic_novelty": safe_float(entry.get("topic_novelty")),
                    "vagueness": safe_float(vagueness),
                }
            )

    if not focus_entries:
        return {"tangent": [], "callback": [], "sidetracked": [], "on_topic": []}

    if use_preds:
        def make_focus_candidate(idx: int, category: str) -> Dict[str, Any]:
            entry = focus_entries[idx]
            return {
                "file": Path(entry["file"]).name,
                "entry_index": entry["entry"].get("entry_idx", entry["entry"].get("index")),
                "category": category,
                "pred_focus": entry.get("pred_focus"),
                "focus": entry["focus_label"],
                "focus_label": entry["focus_label"],
                "target_passage": extract_passage(entry["entry"]),
                "target_speaker": entry["entry"].get("speaker"),
                "previous_speakers": previous_speakers(entry["entries"], entry["index"]),
                "previous_passages": previous_passages(entry["entries"], entry["index"]),
            }

        results = {"tangent": [], "callback": [], "sidetracked": [], "on_topic": []}
        for idx, entry in enumerate(focus_entries):
            label = entry["focus_label"]
            if label in results:
                results[label].append(make_focus_candidate(idx, f"{label}_ground_truth"))
        return results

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

        if None in (constr, fs_pct, rh_pct, es_pct):
            tangent_scores.append(None)
        else:
            tangent_scores.append(constr - fs_pct - rh_pct - es_pct)

        if None in (rh_pct, tn_pct, vg_pct, es_pct):
            callback_scores.append(None)
        else:
            callback_scores.append(rh_pct - tn_pct - vg_pct + es_pct)

        if None in (fs_pct, constr, es_pct):
            sidetracked_scores.append(None)
        else:
            sidetracked_scores.append(fs_pct - constr - es_pct)

    tangent_pct = percentile_ranks(tangent_scores)
    callback_pct = percentile_ranks(callback_scores)
    sidetracked_pct = percentile_ranks(sidetracked_scores)

    for idx, entry in enumerate(focus_entries):
        fs_pct = focus_score_pct[idx]
        if None in (fs_pct, sidetracked_scores[idx], tangent_scores[idx], callback_scores[idx]):
            on_topic_scores.append(None)
        else:
            on_topic_scores.append(fs_pct - sidetracked_scores[idx] - tangent_scores[idx] - callback_scores[idx])

    on_topic_pct = percentile_ranks(on_topic_scores)

    def make_focus_candidate(
        entry_idx: int,
        category: str,
        score: Optional[float],
        score_percentile: Optional[float],
        percentile_key: str,
    ) -> Optional[Dict[str, Any]]:
        if score is None or score_percentile is None:
            return None
        entry = focus_entries[entry_idx]
        return {
            "file": Path(entry["file"]).name,
            "entry_index": entry["entry"].get("entry_idx", entry["entry"].get("index")),
            "category": category,
            percentile_key: score_percentile,
            "focus": entry["focus_label"],
            "focus_label": entry["focus_label"],
            "target_passage": extract_passage(entry["entry"]),
            "target_speaker": entry["entry"].get("speaker"),
            "previous_speakers": previous_speakers(entry["entries"], entry["index"]),
            "previous_passages": previous_passages(entry["entries"], entry["index"]),
        }

    tangent_candidates = [
        cand
        for i, cand in enumerate(
            make_focus_candidate(
                i,
                "tangent_ground_truth",
                tangent_scores[i],
                tangent_pct[i],
                "tangent_score_percentile",
            )
            for i in range(len(focus_entries))
        )
        if cand and focus_entries[i]["focus_label"] == "tangent" and tangent_pct[i] is not None and tangent_pct[i] < 0.2
    ]

    callback_candidates = [
        cand
        for i, cand in enumerate(
            make_focus_candidate(
                i,
                "callback_ground_truth",
                callback_scores[i],
                callback_pct[i],
                "callback_score_percentile",
            )
            for i in range(len(focus_entries))
        )
        if cand and focus_entries[i]["focus_label"] == "callback" and callback_pct[i] is not None and callback_pct[i] < 0.2
    ]

    sidetracked_candidates = [
        cand
        for i, cand in enumerate(
            make_focus_candidate(
                i,
                "sidetracked_ground_truth",
                sidetracked_scores[i],
                sidetracked_pct[i],
                "sidetracked_score_percentile",
            )
            for i in range(len(focus_entries))
        )
        if cand and focus_entries[i]["focus_label"] == "sidetracked" and sidetracked_pct[i] is not None and sidetracked_pct[i] < 0.1
    ]

    on_topic_candidates = [
        cand
        for i, cand in enumerate(
            make_focus_candidate(
                i,
                "on_topic_ground_truth",
                on_topic_scores[i],
                on_topic_pct[i],
                "on_topic_score_percentile",
            )
            for i in range(len(focus_entries))
        )
        if cand and focus_entries[i]["focus_label"] == "on_topic" and on_topic_pct[i] is not None and on_topic_pct[i] < 0.2
    ]

    return {
        "tangent": tangent_candidates,
        "callback": callback_candidates,
        "sidetracked": sidetracked_candidates,
        "on_topic": on_topic_candidates,
    }


def compute_field_percentiles(
    entries_with_context: List[Dict[str, Any]], fields: Sequence[str]
) -> Dict[str, List[Optional[float]]]:
    percentiles: Dict[str, List[Optional[float]]] = {}
    for field in fields:
        values = [safe_float(ctx["entry"].get(field)) for ctx in entries_with_context]
        percentiles[field] = percentile_ranks(values)
    return percentiles


def expertise_extremes(
    entries_with_context: List[Dict[str, Any]], use_preds: bool = False
) -> Dict[str, List[Dict[str, Any]]]:
    if not entries_with_context:
        return {"domain_expert": [], "vague": [], "reasonable": []}

    if use_preds:
        results = {"domain_expert": [], "vague": [], "reasonable": []}

        for idx, ctx in enumerate(entries_with_context):
            entry = ctx["entry"]
            if entry.get("expertise") is None or entry.get("pred_expertise") is None:
                continue
            true_label = str(entry.get("expertise")).lower()
            pred_label = str(entry.get("pred_expertise")).lower()
            if true_label == pred_label or true_label not in results:
                continue

            results[true_label].append(
                {
                    "file": Path(ctx["file"]).name,
                    "entry_index": entry.get("entry_idx", entry.get("index")),
                    "expertise": entry.get("expertise"),
                    "pred_expertise": entry.get("pred_expertise"),
                    "target_passage": extract_passage(entry),
                    "target_speaker": entry.get("speaker"),
                    "previous_passages": previous_passages(ctx["entries"], ctx["index"]),
                }
            )

        return results

    fields = [
        "substantiveness_score",
        "dbpedia_coverage",
        "dbpedia_coverage_strict",
        "vagueness_words",
        "vagueness_score",
    ]
    percentiles = compute_field_percentiles(entries_with_context, fields)

    scores: List[Optional[float]] = []
    for idx in range(len(entries_with_context)):
        sub_pct = percentiles["substantiveness_score"][idx]
        dbp_pct = percentiles["dbpedia_coverage"][idx]
        dbp_strict_pct = percentiles["dbpedia_coverage_strict"][idx]
        vag_words_pct = percentiles["vagueness_words"][idx]
        vag_score_pct = percentiles["vagueness_score"][idx]

        if all(val is None for val in (sub_pct, dbp_pct, dbp_strict_pct, vag_words_pct, vag_score_pct)):
            scores.append(None)
            continue

        score = (sub_pct or 0.0) + (dbp_pct or 0.0) + (dbp_strict_pct or 0.0)
        score -= vag_words_pct or 0.0
        score -= vag_score_pct or 0.0
        scores.append(score)

    score_percentiles = percentile_ranks(scores)

    def make_candidate(idx: int) -> Dict[str, Any]:
        ctx = entries_with_context[idx]
        return {
            "file": Path(ctx["file"]).name,
            "entry_index": ctx["entry"].get("entry_idx", ctx["entry"].get("index")),
            "expertise": str(ctx["entry"].get("expertise")),
            "expertise_score_percentile": score_percentiles[idx],
            "target_passage": extract_passage(ctx["entry"]),
            "target_speaker": ctx["entry"].get("speaker"),
            "previous_passages": previous_passages(ctx["entries"], ctx["index"]),
        }

    results = {"domain_expert": [], "vague": [], "reasonable": []}
    for idx, ctx in enumerate(entries_with_context):
        label = str(ctx["entry"].get("expertise", "")).lower()
        score_pct = score_percentiles[idx]
        score_val = scores[idx]
        if score_pct is None or score_val is None:
            continue

        if label in {"domain_expert", "incisive_comment"} and score_pct < 0.2:
            results["domain_expert"].append(make_candidate(idx))
        if label == "vague" and score_pct > 0.8:
            results["vague"].append(make_candidate(idx))
        if label == "reasonable" and (score_pct < 0.05 or score_pct > 0.95):
            results["reasonable"].append(make_candidate(idx))

    return results


def importance_extremes(
    entries_with_context: List[Dict[str, Any]], use_preds: bool = False
) -> Dict[str, List[Dict[str, Any]]]:
    if not entries_with_context:
        return {"high": [], "ignored": [], "medium": []}

    if use_preds:
        results = {"high": [], "ignored": [], "medium": []}
        for idx, ctx in enumerate(entries_with_context):
            entry = ctx["entry"]
            if entry.get("importance") is None or entry.get("pred_importance") is None:
                continue
            true_label = str(entry.get("importance")).lower()
            pred_label = str(entry.get("pred_importance")).lower()
            if true_label == pred_label or true_label not in results:
                continue

            results[true_label].append(
                {
                    "file": Path(ctx["file"]).name,
                    "entry_index": entry.get("entry_idx", entry.get("index")),
                    "importance": entry.get("importance"),
                    "pred_importance": entry.get("pred_importance"),
                    "target_passage": extract_passage(entry),
                    "target_speaker": entry.get("speaker"),
                    "following_speakers": following_speakers(ctx["entries"], ctx["index"], limit=4),
                    "previous_passages": previous_passages(ctx["entries"], ctx["index"]),
                }
            )
        return results

    fields = ["forward_clusters", "forward_words", "future_name_mentions", "influence"]
    percentiles = compute_field_percentiles(entries_with_context, fields)

    scores: List[Optional[float]] = []
    for idx in range(len(entries_with_context)):
        fwd_clusters = percentiles["forward_clusters"][idx]
        fwd_words = percentiles["forward_words"][idx]
        future_mentions = percentiles["future_name_mentions"][idx]
        influence = percentiles["influence"][idx]

        if all(val is None for val in (fwd_clusters, fwd_words, future_mentions, influence)):
            scores.append(None)
            continue

        score = (fwd_clusters or 0.0) + (fwd_words or 0.0) + (future_mentions or 0.0) + (influence or 0.0)
        scores.append(score)

    score_percentiles = percentile_ranks(scores)

    def make_candidate(idx: int) -> Dict[str, Any]:
        ctx = entries_with_context[idx]
        return {
            "file": Path(ctx["file"]).name,
            "entry_index": ctx["entry"].get("entry_idx", ctx["entry"].get("index")),
            "importance": str(ctx["entry"].get("importance")),
            "importance_score_percentile": score_percentiles[idx],
            "target_passage": extract_passage(ctx["entry"]),
            "target_speaker": ctx["entry"].get("speaker"),
            "following_speakers": following_speakers(ctx["entries"], ctx["index"], limit=4),
            "previous_passages": previous_passages(ctx["entries"], ctx["index"]),
        }

    results = {"high": [], "ignored": [], "medium": []}
    for idx, ctx in enumerate(entries_with_context):
        label = str(ctx["entry"].get("importance", "")).lower()
        score_pct = score_percentiles[idx]
        score_val = scores[idx]
        if score_pct is None or score_val is None:
            continue

        if label == "high" and score_pct < 0.2:
            results["high"].append(make_candidate(idx))
        if label == "ignored" and score_pct > 0.8:
            results["ignored"].append(make_candidate(idx))
        if label == "medium" and (score_pct < 0.05 or score_pct > 0.95):
            results["medium"].append(make_candidate(idx))

    return results


def response_valence_extremes(
    entries_with_context: List[Dict[str, Any]], use_preds: bool = False
) -> Dict[str, List[Dict[str, Any]]]:
    if not entries_with_context:
        return {"popular": [], "unpopular": [], "neutral_mixed": []}

    if use_preds:
        results = {"popular": [], "unpopular": [], "neutral_mixed": []}
        for idx, ctx in enumerate(entries_with_context):
            entry = ctx["entry"]
            true_valence = entry.get("response_valence_triggered")
            pred_valence = entry.get("pred_response_valence_triggered")
            if true_valence is None or pred_valence is None:
                continue
            true_label = str(true_valence).lower()
            pred_label = str(pred_valence).lower()
            normalized_key = "neutral_mixed" if true_label in {"neutral", "mixed_response"} else true_label
            if normalized_key not in results or true_label == pred_label:
                continue

            results[normalized_key].append(
                {
                    "file": Path(ctx["file"]).name,
                    "entry_index": entry.get("entry_idx", entry.get("index")),
                    "response_valence": true_valence,
                    "pred_response_valence_triggered": pred_valence,
                    "target_passage": extract_passage(entry),
                    "target_speaker": entry.get("speaker"),
                    "following_speakers": following_speakers(ctx["entries"], ctx["index"], limit=4),
                    "previous_passages": previous_passages(ctx["entries"], ctx["index"]),
                }
            )
        return results

    fields = ["weighted_future_sentiment", "valence_words"]
    percentiles = compute_field_percentiles(entries_with_context, fields)

    scores: List[Optional[float]] = []
    for idx in range(len(entries_with_context)):
        future_sent = percentiles["weighted_future_sentiment"][idx]
        valence_words_pct = percentiles["valence_words"][idx]

        if all(val is None for val in (future_sent, valence_words_pct)):
            scores.append(None)
            continue

        score = (future_sent or 0.0) + (valence_words_pct or 0.0)
        scores.append(score)

    score_percentiles = percentile_ranks(scores)

    def make_candidate(idx: int) -> Dict[str, Any]:
        ctx = entries_with_context[idx]
        return {
            "file": Path(ctx["file"]).name,
            "entry_index": ctx["entry"].get("entry_idx", ctx["entry"].get("index")),
            "response_valence": str(ctx["entry"].get("response_valence_triggered")),
            "response_valence_score_percentile": score_percentiles[idx],
            "target_passage": extract_passage(ctx["entry"]),
            "target_speaker": ctx["entry"].get("speaker"),
            "following_speakers": following_speakers(ctx["entries"], ctx["index"], limit=4),
            "previous_passages": previous_passages(ctx["entries"], ctx["index"]),
        }

    results = {"popular": [], "unpopular": [], "neutral_mixed": []}
    for idx, ctx in enumerate(entries_with_context):
        label = str(ctx["entry"].get("response_valence_triggered", "")).lower()
        score_pct = score_percentiles[idx]
        score_val = scores[idx]
        if score_pct is None or score_val is None:
            continue

        if label == "popular" and score_pct < 0.2:
            results["popular"].append(make_candidate(idx))
        if label == "unpopular" and score_pct > 0.8:
            results["unpopular"].append(make_candidate(idx))
        if label in {"neutral", "mixed_response"} and (score_pct < 0.05 or score_pct > 0.95):
            results["neutral_mixed"].append(make_candidate(idx))

    return results


def build_candidates(
    filename: Path,
    entries: List[Dict[str, Any]],
    scores: List[Optional[float]],
    score_percentiles: List[Optional[float]],
    use_preds: bool = False,
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for idx, (entry, score, percentile) in enumerate(zip(entries, scores, score_percentiles)):
        redundancy_label = entry.get("redundancy")
        if use_preds:
            pred_label = entry.get("pred_redundancy")
            if redundancy_label is None or pred_label is None:
                continue
            if str(redundancy_label).lower() == str(pred_label).lower():
                continue
            candidates.append(
                {
                    "file": filename.name,
                    "entry_index": entry.get("entry_idx", entry.get("index")),
                    "category": f"{str(redundancy_label).lower()}_ground_truth",
                    "redundancy": redundancy_label,
                    "pred_redundancy": pred_label,
                    "target_passage": extract_passage(entry),
                    "target_speaker": entry.get("speaker"),
                    "previous_speakers": previous_speakers(entries, idx),
                    "previous_passages": previous_passages(entries, idx),
                }
            )
            continue

        if score is None or percentile is None or redundancy_label is None:
            continue
        entry_categories: List[str] = []
        if percentile < 0.2:
            entry_categories.append("prospective_topic_novel")
        if percentile > 0.8:
            entry_categories.append("redundant_candidate")

        redundancy_lower = str(redundancy_label).lower()
        if redundancy_lower == "incremental" and (percentile < 0.05 or percentile > 0.95):
            if percentile < 0.05:
                entry_categories.append("incremental_low_redundancy_score")
            else:
                entry_categories.append("incremental_high_redundancy_score")

        if not entry_categories:
            continue

        candidate_base = {
            "file": filename.name,
            "entry_index": entry.get("entry_idx", entry.get("index")),
            "redundancy_score_percentile": percentile,
            "redundancy": redundancy_label,
            "target_passage": extract_passage(entry),
            "target_speaker": entry.get("speaker"),
            "previous_speakers": previous_speakers(entries, idx),
            "previous_passages": previous_passages(entries, idx),
        }

        for category in entry_categories:
            candidates.append({**candidate_base, "category": category})
    return candidates


def process_file(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = pick_entries(payload)
    if not entries:
        return {"entries": [], "scores": []}

    ensure_file_bases(entries, normalize_file_base(payload.get("source_file") or path.name))
    field_values = compute_rescaled_fields(entries)
    scores = compute_scores(entries, field_values)
    return {"entries": entries, "scores": scores}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--preds",
        action="store_true",
        help="Flag records whose predicted labels differ from their ground truth counterparts",
    )
    args = parser.parse_args()

    if not args.input_dir.exists():
        raise SystemExit(f"Input directory not found: {args.input_dir}")

    files_with_entries: List[Dict[str, Any]] = []
    all_scores: List[Optional[float]] = []
    for json_file in sorted(args.input_dir.iterdir()):
        if json_file.suffix != ".json" or not json_file.is_file():
            continue
        result = process_file(json_file)
        if result["entries"]:
            files_with_entries.append(
                {"file": json_file, "entries": result["entries"], "scores": result["scores"]}
            )
            all_scores.extend(result["scores"])

    score_percentiles = percentile_ranks(all_scores)

    all_candidates: List[Dict[str, Any]] = []
    offset = 0
    for record in files_with_entries:
        entry_count = len(record["entries"])
        record_percentiles = score_percentiles[offset : offset + entry_count]
        offset += entry_count
        candidates = build_candidates(
            record["file"],
            record["entries"],
            record["scores"],
            record_percentiles,
            use_preds=args.preds,
        )
        all_candidates.extend(candidates)

    focus_candidates = analyze_focus(files_with_entries, use_preds=args.preds)

    entries_with_context: List[Dict[str, Any]] = []
    for record in files_with_entries:
        entries = record["entries"]
        for idx, entry in enumerate(entries):
            entries_with_context.append({"file": record["file"], "entries": entries, "entry": entry, "index": idx})

    expertise_candidates = expertise_extremes(entries_with_context, use_preds=args.preds)
    importance_candidates = importance_extremes(entries_with_context, use_preds=args.preds)
    response_valence_candidates = response_valence_extremes(
        entries_with_context, use_preds=args.preds
    )

    output_payload = {
        "candidates": all_candidates,
        "redundancy_candidates": all_candidates,
        "focus_candidates": focus_candidates,
        "expertise_extremes": expertise_candidates,
        "importance_extremes": importance_candidates,
        "response_valence_extremes": response_valence_candidates,
    }

    args.output.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
    print(
        "Wrote "
        f"{len(all_candidates)} redundancy candidates and "
        f"{sum(len(cands) for cands in focus_candidates.values())} focus candidates to {args.output}"
    )


if __name__ == "__main__":
    main()
