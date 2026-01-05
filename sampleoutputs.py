#!/usr/bin/env python3
"""
Process prediction outputs and create summary plots.

Supported inputs:
1) ``board_eval_predictions.jsonl`` (default, llama-server branch):
   - Composite index plot across speakers (0–100 y-axis).
   - Per-speaker metric plots (overall).
   - Per-speaker, per-topic metric plots derived from prediction labels.
   - Per-construct accuracy bar chart from detailed JSONL predictions.
2) ``analysis3_predictions.json`` (OpenRouter API branch):
   - Per-construct label frequency plots aggregated across all annotated
     entries.
   - Per-speaker metric plots plus per-speaker, per-topic plots derived from
     API predictions.

Metrics (overall and per-topic) use predicted labels mapped to numeric
scores:
  - expertise (0–2, plotted as /2)
  - popularity = response_valence_triggered (0–2, plotted as /2)
  - importance (0–2, plotted as /2)
  - relevance (redundancy prediction mean, 0–2, plotted as /2)
  - focus (0–2)
  - contribution_frac: contribution_i / sum_j contribution_j (within scope: global or topic)

Composite index (global only):
    relevance_i = redundancy_pred_mean_i

    index_i = (
        contribution_frac_i * expertise_i * popularity_i * importance_i / 2
        + relevance_i
        + 2 * focus_i
    ) * 12.5
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import requests


DEFAULT_PLOTS_DIR = Path(__file__).parent / "board_plots"
ASSESSMENT_WORKERS = int(os.getenv("ASSESSMENT_WORKERS", "6"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create sample plots from prediction outputs (board_eval_predictions.jsonl or analysis3_predictions.json).",
    )
    parser.add_argument(
        "predictions",
        nargs="?",
        default="board_eval_predictions.jsonl",
        help=(
            "Path to the prediction output file. Supports board_eval_predictions.jsonl "
            "or analysis3_predictions.json."
        ),
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        default=str(DEFAULT_PLOTS_DIR),
        help="Directory to save plots (default: script_dir/board_plots)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print index, file, response text, and speaker for each processed entry.",
    )
    return parser.parse_args()


BASE_FIELDS = ["expertise", "response_valence_triggered", "importance", "redundancy", "focus"]

ORDER_MAP: Dict[str, Dict[str, int]] = {
    "redundancy": {
        "topic_novel": 2,
        "perspective_novel": 2,
        "incremental": 1,
        "redundant": 0,
    },
    "focus": {"on_topic": 1, "sidetracked": 0, "tangent": 0, "callback": 0},
    "importance": {"ignored": 0, "medium": 1, "high": 2},
    "expertise": {
        "mistake": 0,
        "vague": 0,
        "reasonable": 1,
        "incisive": 2,
        "domain_expert": 2,
    },
    "response_valence_triggered": {
        "popular": 2,
        "mixed_response": 1,
        "neutral": 1,
        "unpopular": 0,
    },
}

MODEL_NAME = os.getenv("OPENROUTER_MODEL", "gpt-5-mini")
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "120"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))


def make_index_simple_plot(indices_dict, out_dir: Path, filename: str = "index_per_speaker_simple.png") -> None:
    """Simple index plot: 0–100 y-axis, navy bars."""
    valid_items = [
        (spk, val) for spk, val in indices_dict.items() if isinstance(val, (int, float))
    ]
    if not valid_items:
        print("[warn] No valid index data, skipping simple index plot.")
        return

    spks = [s for s, _ in valid_items]
    vals = np.array([v for _, v in valid_items], dtype=float)

    x = np.arange(len(spks))

    fig, ax = plt.subplots(figsize=(max(6, len(spks) * 0.8), 5))
    ax.bar(x, vals, color="navy")

    ax.set_xticks(x)
    ax.set_xticklabels(spks, rotation=45, ha="right")
    ax.set_title("Composite Index per Speaker")
    ax.set_ylabel("Index (0–100)")
    ax.set_ylim(0, 100)

    fig.tight_layout()
    out_path = out_dir / filename
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[done] Saved simple index plot -> {out_path}")


def make_per_speaker_metric_plot(
    speaker,
    metric_values,
    metric_avgs,
    out_dir: Path,
    filename,
    title=None,
):
    """
    Per-speaker metric display:
      – Navy base bar fills FULL value.
      – Above-average region: white → solid teal (#009972).
      – Below-average region: white → red @ 30% opacity.
      – Y axis forced to 0–1.

    metric_values keys: expertise, popularity, importance, relevance, focus, contribution_frac
    """

    items = [(m, v) for m, v in metric_values.items() if isinstance(v, (int, float))]
    if not items:
        print(f"[warn] No metric data for speaker '{speaker}', skipping per-speaker plot.")
        return

    metrics = [m for m, _ in items]
    vals = np.array([v for _, v in items], dtype=float)
    avgs = np.array([metric_avgs[m] for m in metrics], dtype=float)

    # Scale some metrics for plotting (0–1)
    for i, m in enumerate(metrics):
        if m in ("expertise", "popularity", "importance", "novelty"):
            vals[i] /= 2.0
            avgs[i] /= 2.0

    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(max(8, len(metrics) * 1.4), 5))

    TEAL = "#009972"          # above-average color
    RED_ALPHA = (1.0, 0.0, 0.0, 0.3)  # 30% opacity red

    for xi, (v, avg) in enumerate(zip(vals, avgs)):
        # Navy base bar to full value
        ax.bar(
            x[xi],
            v,
            color="navy",
            linewidth=0,
            zorder=1,
        )

        if v > avg:
            # Above-average: white then teal (solid)
            ax.bar(
                x[xi],
                v - avg,
                bottom=avg,
                color="white",
                linewidth=0,
                zorder=2,
            )
            ax.bar(
                x[xi],
                v - avg,
                bottom=avg,
                color=TEAL,
                linewidth=0,
                zorder=3,
            )
        elif v < avg:
            # Below-average: white then semi-transparent red
            ax.bar(
                x[xi],
                avg - v,
                bottom=v,
                color="white",
                linewidth=0,
                zorder=2,
            )
            ax.bar(
                x[xi],
                avg - v,
                bottom=v,
                color=RED_ALPHA,
                linewidth=0,
                zorder=3,
            )

        ax.hlines(
            y=avg,
            xmin=xi - 0.35,
            xmax=xi + 0.35,
            colors="black",
            linestyles="--",
            linewidth=1.3,
            zorder=4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=45, ha="right")
    ax.set_ylabel("Score (0–1)")
    ax.set_ylim(0, 1)
    ax.set_title(title or f"Per-metric scores for {speaker}")

    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0], [0], color="navy", linewidth=10, label="Score"),
        Line2D([0], [0], color=TEAL, linewidth=10, label="Above average"),
        Line2D([0], [0], color="red", alpha=0.3, linewidth=10, label="Below average"),
        Line2D([0], [0], color="black", linestyle="--", label="Metric average"),
    ]
    ax.legend(
        handles=legend_items,
        bbox_to_anchor=(1.05, 0.5),
        loc="center left",
    )

    fig.tight_layout(rect=[0, 0, 0.8, 1])
    out_path = out_dir / filename
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[done] Saved per-speaker plot for '{speaker}' -> {out_path}")

def _extract_label_value(candidate: object) -> str | None:
    """Extract a label string from either a string or nested dict payload."""

    if isinstance(candidate, str):
        return candidate
    if isinstance(candidate, dict):
        for key in ("label", "value", "prediction"):
            if isinstance(candidate.get(key), str):
                return candidate[key]
    return None


def _analysis3_label_counts(payload: dict) -> dict:
    """Flatten analysis3 prediction payload into per-construct counts."""

    pair_to_constructs = {
        "importance_valence": ("importance", "response_valence_triggered"),
        "redundancy_focus": ("redundancy", "focus"),
        "expertise_topics": ("expertise",),
    }

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for record in payload.get("records", []):
        for result in record.get("results", []):
            for pair, constructs in pair_to_constructs.items():
                response = result.get(pair, {}).get("response", {})
                if not isinstance(response, dict):
                    continue
                for construct in constructs:
                    label = _extract_label_value(response.get(construct))
                    if label:
                        counts[construct][label] += 1
    return counts


def _safe_index(value: object) -> Optional[int]:
    try:
        if value is None:
            return None
        idx = int(value)
        return idx if idx >= 0 else None
    except (TypeError, ValueError):
        return None


def _topic_slug(topic: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", topic).strip("_").lower()


def _parse_target_from_window(prompt_window: str, fallback_speaker: str = "") -> Tuple[str, str]:
    """Extract the target speaker and text from the prompt window string.

    If the prompt window does not encode a target speaker (or the regex fails),
    fall back to the provided ``fallback_speaker`` value so we still attribute
    metrics and debug output to the right person when the payload already
    carries a ``speaker`` field.
    """

    speaker = ""
    text = ""
    match = re.search(r"Target \[[^\]]+\]:\s*(.+?):\s*(.*)$", prompt_window, re.MULTILINE)
    if match:
        speaker = match.group(1).strip()
        text = match.group(2).strip()
    elif fallback_speaker:
        speaker = fallback_speaker.strip()
    return speaker or "Unknown", text


def _resolve_speaker_and_text(
    file_value: Optional[str],
    index: Optional[int],
    prompt_window: Optional[str],
    fallback_speaker: str,
    fallback_text: str = "",
) -> Tuple[str, str]:
    speaker_from_file = ""
    text_from_file = ""

    idx = _safe_index(index)
    if file_value and idx is not None:
        entries = _load_entries_for_file(str(file_value))
        if 0 <= idx < len(entries):
            entry = entries[idx]
            speaker_from_file, _, text_from_file = _extract_entry_context(entry)

    speaker_prompt, text_prompt = _parse_target_from_window(
        prompt_window or "", fallback_speaker
    )

    speaker = fallback_speaker or speaker_from_file or speaker_prompt
    text = fallback_text or text_from_file or text_prompt
    return speaker or "Unknown", text


def _topics_for_analysis3_entry(
    entry: dict, file_value: Optional[str]
) -> List[str]:
    topics: List[str] = []

    expertise_payload = entry.get("expertise_topics", {})
    if isinstance(expertise_payload, dict):
        response = expertise_payload.get("response", {})
        if isinstance(response, dict):
            resp_topics = response.get("topics_discussed")
            if isinstance(resp_topics, (list, tuple)):
                topics.extend([t for t in resp_topics if isinstance(t, str)])
            elif isinstance(resp_topics, str):
                topics.append(resp_topics)

    if not topics:
        idx = entry.get("index") if entry.get("index") is not None else entry.get("entry_idx")
        idx_int = _safe_index(idx)
        if file_value and idx_int is not None:
            entries = _load_entries_for_file(str(file_value))
            if 0 <= idx_int < len(entries):
                _, topics_from_entry, _ = _extract_entry_context(entries[idx_int])
                topics.extend([t for t in topics_from_entry if isinstance(t, str)])

    return [t.strip() for t in topics if isinstance(t, str) and t.strip()]


def _aggregate_analysis3_metrics(payload: dict) -> Tuple[dict, dict, dict]:
    """Aggregate per-speaker and per-topic metric values from analysis3 predictions."""

    pair_to_constructs = {
        "importance_valence": ("importance", "response_valence_triggered"),
        "redundancy_focus": ("redundancy", "focus"),
        "expertise_topics": ("expertise",),
    }

    per_speaker_stats: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(
        lambda: {"sum": defaultdict(float), "cnt": defaultdict(int), "contribution": 0.0}
    )
    topic_stats: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(
        lambda: defaultdict(
            lambda: {"sum": defaultdict(float), "cnt": defaultdict(int), "contribution": 0.0}
        )
    )

    for record in payload.get("records", []):
        file_value = record.get("source_file") or record.get("file")
        for entry in record.get("results", []):
            prompt_window = None
            for pair in pair_to_constructs:
                if pair in entry:
                    prompt_window = entry[pair].get("prompt_window")
                    if prompt_window:
                        break

            speaker, target_text = _resolve_speaker_and_text(
                file_value,
                entry.get("index") if entry.get("index") is not None else entry.get("entry_idx"),
                prompt_window,
                entry.get("speaker") or entry.get("attribution") or "",
                entry.get("target_text")
                or entry.get("content")
                or entry.get("utterance")
                or entry.get("text")
                or "",
            )
            label_scores: Dict[str, float] = {}
            for pair, constructs in pair_to_constructs.items():
                response = entry.get(pair, {}).get("response", {})
                if not isinstance(response, dict):
                    continue
                for construct in constructs:
                    label = _extract_label_value(response.get(construct))
                    if not label:
                        continue
                    score = ORDER_MAP.get(construct, {}).get(label)
                    if score is None:
                        continue
                    label_scores[construct] = float(score)

            topics = _topics_for_analysis3_entry(entry, file_value)

            stats = per_speaker_stats[speaker]
            if target_text:
                stats["contribution"] += len(target_text)
            for construct, score in label_scores.items():
                stats["sum"][construct] += score
                stats["cnt"][construct] += 1

            for topic in topics:
                tstats = topic_stats[topic]
                if speaker not in tstats:
                    tstats[speaker] = {"sum": defaultdict(float), "cnt": defaultdict(int), "contribution": 0.0}
                topic_entry = tstats[speaker]
                if target_text:
                    topic_entry["contribution"] += len(target_text)
                for construct, score in label_scores.items():
                    topic_entry["sum"][construct] += score
                    topic_entry["cnt"][construct] += 1

    if not per_speaker_stats:
        return {}, {}, {}

    speakers = sorted(per_speaker_stats.keys())
    per_speaker_means: Dict[str, Dict[str, Optional[float]]] = {}
    contributions = {}
    for speaker in speakers:
        stats = per_speaker_stats[speaker]
        contributions[speaker] = stats["contribution"]
        means = {}
        for construct in BASE_FIELDS:
            total = stats["sum"].get(construct, 0.0)
            count = stats["cnt"].get(construct, 0)
            means[construct] = (total / count) if count else None
        per_speaker_means[speaker] = means

    total_contrib = sum(contributions.values()) or 0.0
    contrib_frac = {
        speaker: (contributions[speaker] / total_contrib if total_contrib else 0.0)
        for speaker in speakers
    }

    def _avg_from_dict(d: Dict[str, Optional[float]]) -> float:
        vals = [v for v in d.values() if isinstance(v, (int, float))]
        return float(np.mean(vals)) if vals else np.nan

    metrics_by_speaker = {}
    for speaker in speakers:
        means = per_speaker_means[speaker]
        metrics_by_speaker[speaker] = {
            "expertise": means.get("expertise"),
            "popularity": means.get("response_valence_triggered"),
            "importance": means.get("importance"),
            "novelty": means.get("redundancy"),
            "focus": means.get("focus"),
            "contribution_frac": contrib_frac[speaker],
        }

    board_avgs = {
        "expertise": _avg_from_dict({s: metrics_by_speaker[s]["expertise"] for s in speakers}),
        "popularity": _avg_from_dict({s: metrics_by_speaker[s]["popularity"] for s in speakers}),
        "importance": _avg_from_dict({s: metrics_by_speaker[s]["importance"] for s in speakers}),
        "novelty": _avg_from_dict({s: metrics_by_speaker[s]["novelty"] for s in speakers}),
        "focus": _avg_from_dict({s: metrics_by_speaker[s]["focus"] for s in speakers}),
        "contribution_frac": _avg_from_dict({s: metrics_by_speaker[s]["contribution_frac"] for s in speakers}),
    }

    return metrics_by_speaker, board_avgs, topic_stats


def _prepare_topic_metric_details(
    topic_stats: Dict[str, Dict[str, Dict[str, float]]]
) -> Dict[str, dict]:
    if not topic_stats:
        return {}

    def _avg_from_dict(d: Dict[str, Optional[float]]) -> float:
        vals = [v for v in d.values() if isinstance(v, (int, float))]
        return float(np.mean(vals)) if vals else np.nan

    def get_relevance_from_means(means: dict) -> float | None:
        return means.get("redundancy")

    topic_details: Dict[str, dict] = {}
    for topic, speakers_dict in topic_stats.items():
        if not speakers_dict:
            continue

        topic_speakers = sorted(speakers_dict.keys())

        per_spk_topic_means = {}
        relevance_topic = {}
        contributions_topic = {}

        for spk in topic_speakers:
            stats = speakers_dict[spk]
            means = {}
            for field in BASE_FIELDS:
                num = stats["sum"][field]
                cnt = stats["cnt"][field]
                means[field] = (num / cnt) if cnt > 0 else None
            per_spk_topic_means[spk] = means

            relevance_topic[spk] = get_relevance_from_means(means)
            contributions_topic[spk] = stats["contribution"]

        total_contrib_topic = sum(contributions_topic.values()) or 0.0
        contrib_frac_topic = {
            spk: (contributions_topic[spk] / total_contrib_topic if total_contrib_topic > 0 else 0.0)
            for spk in topic_speakers
        }

        expertise_vals_t = {
            spk: per_spk_topic_means[spk]["expertise"] for spk in topic_speakers
        }
        popularity_vals_t = {
            spk: per_spk_topic_means[spk]["response_valence_triggered"] for spk in topic_speakers
        }
        importance_vals_t = {spk: per_spk_topic_means[spk]["importance"] for spk in topic_speakers}
        relevance_vals_t = {spk: relevance_topic[spk] for spk in topic_speakers}
        focus_vals_t = {spk: per_spk_topic_means[spk]["focus"] for spk in topic_speakers}
        contrib_frac_vals_t = {spk: contrib_frac_topic[spk] for spk in topic_speakers}

        metric_avgs_topic = {
            "expertise": _avg_from_dict(expertise_vals_t),
            "popularity": _avg_from_dict(popularity_vals_t),
            "importance": _avg_from_dict(importance_vals_t),
            "novelty": _avg_from_dict(relevance_vals_t),
            "focus": _avg_from_dict(focus_vals_t),
            "contribution_frac": _avg_from_dict(contrib_frac_vals_t),
        }

        topic_details[_topic_slug(topic)] = {
            "topic": topic,
            "board_averages": metric_avgs_topic,
            "speaker_metrics": {
                spk: {
                    "expertise": per_spk_topic_means[spk]["expertise"],
                    "popularity": per_spk_topic_means[spk]["response_valence_triggered"],
                    "importance": per_spk_topic_means[spk]["importance"],
                    "novelty": relevance_topic[spk],
                    "focus": per_spk_topic_means[spk]["focus"],
                    "contribution_frac": contrib_frac_topic[spk],
                }
                for spk in topic_speakers
            },
        }

    return topic_details


def _plot_topic_metrics(
    topic_details: Dict[str, dict],
    out_dir: Path,
    *,
    filename_prefix: str = "metrics_for_",
    title_prefix: str = "",
) -> None:
    if not topic_details:
        print("[warn] No per-topic stats available; skipping topic plots.")
        return

    for topic_slug, topic_payload in topic_details.items():
        topic = topic_payload.get("topic") or topic_slug
        metrics_by_speaker = topic_payload.get("speaker_metrics") or {}
        board_avgs_topic = topic_payload.get("board_averages") or {}
        if not metrics_by_speaker:
            continue

        for spk, metric_values_spk_topic in metrics_by_speaker.items():
            has_any = any(
                isinstance(v, (int, float)) and not np.isnan(v)
                for v in metric_values_spk_topic.values()
            )
            if not has_any:
                continue

            fname = f"{filename_prefix}{spk.replace(' ', '_')}_topic_{topic_slug}.png"
            title_topic = f"{spk} – {topic}" if not title_prefix else f"{title_prefix}{spk} – {topic}"
            make_per_speaker_metric_plot(
                spk,
                metric_values_spk_topic,
                board_avgs_topic,
                out_dir=out_dir,
                filename=fname,
                title=title_topic,
            )


def _load_doc_contributions(doc_path: Path) -> dict:
    if not doc_path.exists():
        print(f"[warn] Document-level contributions file not found at {doc_path}")
        return {}
    try:
        return json.loads(doc_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - runtime safety
        print(f"[warn] Failed to load {doc_path}: {exc}")
        return {}


def _speaker_key(name: Optional[str]) -> str:
    return (name or "").strip().casefold()


def _collect_doc_assessments(doc_payload: dict) -> Dict[str, dict]:
    """Collect per-speaker assessments from the document-level payload."""

    speaker_map: Dict[str, dict] = {}
    for record in doc_payload.get("records", []):
        doc_assessments = record.get("document_assessments", {}) or {}
        constructs = doc_assessments.get("constructs", {}) or {}
        for construct, payload in constructs.items():
            response = payload.get("response", {}) or {}
            assessments = response.get("speaker_assessments") or response.get("speaker_overviews") or []
            if not isinstance(assessments, list):
                continue
            for assessment in assessments:
                if not isinstance(assessment, dict):
                    continue
                speaker = (assessment.get("speaker") or "Unknown").strip()
                key = _speaker_key(speaker or "Unknown") or "unknown"
                entry = speaker_map.setdefault(
                    key,
                    {
                        "speaker": speaker or "Unknown",
                        "constructs": {},
                    },
                )
                entry["speaker"] = speaker or entry.get("speaker") or "Unknown"
                entry["constructs"][construct] = {
                    "assessment": assessment.get("assessment"),
                    "passages": assessment.get("passages") or [],
                }
    return speaker_map


def _chat_completion(messages: List[Dict[str, str]]) -> str:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set; cannot call API")

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": TEMPERATURE,
    }
    resp = requests.post(
        OPENROUTER_API_URL, json=payload, headers=headers, timeout=REQUEST_TIMEOUT
    )
    resp.raise_for_status()
    data = resp.json()
    return data.get("choices", [{}])[0].get("message", {}).get("content", "")


def _format_metric_line(metric: str, value: Optional[float], avg: Optional[float]) -> str:
    def _fmt(val: Optional[float]) -> str:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return "n/a"
        return f"{val:.2f}"

    display_metric = "novelty" if metric == "redundancy" else metric
    return f"- {display_metric}: {_fmt(value)} (board avg {_fmt(avg)})"


def _build_member_prompt(
    speaker: str,
    metrics: Dict[str, Optional[float]],
    board_avgs: Dict[str, Optional[float]],
    doc_assessment: Dict[str, dict],
) -> List[Dict[str, str]]:
    lines: List[str] = []
    lines.append(
        "You are preparing a short narrative evaluating a board member's contributions at a board meeting."
    )
    lines.append(
        "Write in a candid tone: celebrate strengths while naming shortcomings and how they showed up."
    )
    lines.append("Explain each metric score in detail, then provide a holistic assessment that ties the evidence together.")
    lines.append(
        "Refer to the novelty metric (shown in the plots) rather than using the term redundancy, and avoid presenting any tables so the narrative complements the visuals without repeating them."
    )
    lines.append("Metrics (model-derived averages):")
    for metric in ("expertise", "popularity", "importance", "novelty", "focus", "contribution_frac"):
        lines.append(_format_metric_line(metric, metrics.get(metric), board_avgs.get(metric)))

    constructs = doc_assessment.get("constructs") or {}
    if constructs:
        lines.append("\nDocument-level assessments and passages:")
    for construct, payload in constructs.items():
        assessment = payload.get("assessment") or ""
        lines.append(f"- {construct}: {assessment}")
        passages = payload.get("passages") or []
        if passages:
            lines.append("  passages:")
        for passage in passages:
            if isinstance(passage, dict):
                idx = passage.get("index")
                snippet = passage.get("passage") or passage.get("text") or ""
                prefix = f"    [{idx}]" if idx is not None else "    -"
                lines.append(f"{prefix} {snippet}")
            else:
                lines.append(f"    - {passage}")

    user_content = "\n".join(lines)
    system = {
        "role": "system",
        "content": (
            "You are a thoughtful board performance coach. Keep responses concise (2-3 paragraphs)."
        ),
    }
    user = {"role": "user", "content": user_content}
    return [system, user]


def _run_member_assessments(
    metrics_by_speaker: Dict[str, Dict[str, Optional[float]]],
    board_avgs: Dict[str, Optional[float]],
    doc_assessments: Dict[str, dict],
    out_dir: Path,
) -> List[dict]:
    if not metrics_by_speaker:
        print("[warn] No per-speaker metrics found; skipping board member assessments.")
        return
    if not doc_assessments:
        print("[warn] No document-level assessments found; skipping board member assessments.")
        return
    if not OPENROUTER_API_KEY:
        print("[warn] OPENROUTER_API_KEY not set; cannot call API for board member assessments.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    tasks: List[tuple] = []
    for speaker, metrics in metrics_by_speaker.items():
        key = _speaker_key(speaker)
        doc_payload = doc_assessments.get(key)
        if not doc_payload:
            continue
        tasks.append((speaker, metrics, doc_payload))

    if not tasks:
        print("[warn] No matching document assessments found for board member summaries.")
        return []

    worker_count = min(len(tasks), max(1, ASSESSMENT_WORKERS))
    print(
        f"[info] Generating {len(tasks)} board member summaries with {worker_count} worker(s)..."
    )

    outputs: List[dict] = []

    def _assess(args: tuple) -> Optional[dict]:
        speaker, metrics, doc_payload = args
        try:
            messages = _build_member_prompt(speaker, metrics, board_avgs, doc_payload)
            response = _chat_completion(messages)
            return {
                "speaker": speaker,
                "metrics": metrics,
                "board_averages": board_avgs,
                "document_assessment": doc_payload,
                "response": response,
            }
        except Exception as exc:  # pragma: no cover - runtime safety
            print(f"[warn] Failed to generate assessment for {speaker}: {exc}")
            return None

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for result in executor.map(_assess, tasks):
            if result:
                outputs.append(result)
                print(f"[done] Generated board member summary for {result['speaker']}")

    if outputs:
        out_path = out_dir / "analysis3_board_member_assessments.json"
        out_path.write_text(json.dumps({"board_member_assessments": outputs}, indent=2), encoding="utf-8")
        print(f"[done] Saved board member assessments -> {out_path}")

    return outputs


def _holistic_assessment_lookup(member_assessments: List[dict]) -> Dict[str, dict]:
    lookup: Dict[str, dict] = {}
    for entry in member_assessments:
        speaker_key = _speaker_key(entry.get("speaker") if isinstance(entry, dict) else None)
        if not speaker_key:
            continue
        lookup[speaker_key] = entry
    return lookup


def _collect_topic_passages(
    analysis_payload: dict, max_passages: int = 3
) -> Dict[str, Dict[str, List[dict]]]:
    passages: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))

    for record in analysis_payload.get("records", []):
        file_value = record.get("source_file") or record.get("file")
        entries = _load_entries_for_file(str(file_value)) if file_value else []
        for entry in record.get("results", []):
            idx_raw = entry.get("index") if entry.get("index") is not None else entry.get("entry_idx")
            idx = _safe_index(idx_raw)
            if idx is None or not file_value:
                continue

            transcript_entries = entries if entries else []
            transcript_entry = transcript_entries[idx] if 0 <= idx < len(transcript_entries) else None
            if not transcript_entry:
                continue

            speaker, topics, content = _extract_entry_context(transcript_entry)
            if not content or not topics:
                continue

            speaker_key = _speaker_key(speaker)
            topic_keys = {(_topic_slug(t), t) for t in topics if isinstance(t, str) and t.strip()}
            for topic_slug, topic_label in topic_keys:
                bucket = passages[topic_slug][speaker_key]
                if len(bucket) >= max_passages:
                    continue
                bucket.append(
                    {
                        "index": idx,
                        "text": content,
                        "topic": topic_label,
                        "speaker": speaker,
                        "file": file_value,
                    }
                )

    return passages


def _build_topic_prompt(
    speaker: str,
    topic: str,
    metrics: Dict[str, Optional[float]],
    board_avgs: Dict[str, Optional[float]],
    holistic_assessment: str,
    passages: List[dict],
) -> List[Dict[str, str]]:
    lines: List[str] = []
    lines.append(
        "Write a concise, single-paragraph assessment of how this board member performed on the given topic."
    )
    lines.append(
        "Incorporate the topic metrics, contrast them with board averages, and connect back to the holistic view without repeating it verbatim."
    )
    lines.append("Avoid bullet points or numbered lists.")
    lines.append("\nBoard member: {0}".format(speaker))
    lines.append(f"Topic: {topic}")
    lines.append("\nTopic metrics (model-derived averages):")
    for metric in ("expertise", "popularity", "importance", "novelty", "focus", "contribution_frac"):
        lines.append(_format_metric_line(metric, metrics.get(metric), board_avgs.get(metric)))

    holistic = holistic_assessment.strip()
    if holistic:
        lines.append("\nHolistic all-topic assessment:")
        lines.append(holistic)

    if passages:
        lines.append("\nReference passages from the transcript (matching speaker and topic):")
    for passage in passages[:3]:
        idx = passage.get("index")
        text = (passage.get("text") or "").strip()
        prefix = f"[{idx}]" if idx is not None else "-"
        if text:
            lines.append(f"{prefix} {text}")

    system = {
        "role": "system",
        "content": (
            "You are a concise board performance evaluator. Respond with exactly one paragraph."
        ),
    }
    user = {"role": "user", "content": "\n".join(lines)}
    return [system, user]


def _run_topic_assessments(
    topic_details: Dict[str, dict],
    member_assessments: List[dict],
    topic_passages: Dict[str, Dict[str, List[dict]]],
    out_dir: Path,
) -> None:
    if not topic_details:
        print("[warn] No per-topic stats available; skipping topic-level assessments.")
        return
    if not member_assessments:
        print("[warn] No holistic member assessments available; skipping topic-level assessments.")
        return
    if not OPENROUTER_API_KEY:
        print("[warn] OPENROUTER_API_KEY not set; cannot call API for topic-level assessments.")
        return

    holistic_lookup = _holistic_assessment_lookup(member_assessments)
    tasks: List[tuple] = []
    for topic_slug, topic_payload in topic_details.items():
        topic_label = topic_payload.get("topic") or topic_slug
        metrics_by_speaker = topic_payload.get("speaker_metrics") or {}
        board_avgs = topic_payload.get("board_averages") or {}
        for speaker, metrics in metrics_by_speaker.items():
            speaker_key = _speaker_key(speaker)
            holistic_entry = holistic_lookup.get(speaker_key)
            if not holistic_entry:
                continue
            if not metrics:
                continue
            tasks.append(
                (
                    speaker,
                    topic_label,
                    topic_slug,
                    metrics,
                    board_avgs,
                    holistic_entry.get("response", ""),
                    topic_passages.get(topic_slug, {}).get(speaker_key, []),
                )
            )

    if not tasks:
        print("[warn] No topic-level assessment tasks to run.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: List[dict] = []

    def _assess(args: tuple) -> Optional[dict]:
        (
            speaker,
            topic_label,
            topic_slug,
            metrics,
            board_avgs,
            holistic_text,
            passages,
        ) = args
        try:
            messages = _build_topic_prompt(
                speaker, topic_label, metrics, board_avgs, holistic_text or "", passages
            )
            response = _chat_completion(messages)
            return {
                "speaker": speaker,
                "topic": topic_label,
                "topic_slug": topic_slug,
                "metrics": metrics,
                "board_averages": board_avgs,
                "passages": passages[:3],
                "holistic_response": holistic_text or "",
                "response": response,
            }
        except Exception as exc:  # pragma: no cover - runtime safety
            print(f"[warn] Failed to generate topic assessment for {speaker} / {topic_label}: {exc}")
            return None

    worker_count = min(len(tasks), max(1, ASSESSMENT_WORKERS))
    print(f"[info] Generating {len(tasks)} topic-level assessments with {worker_count} worker(s)...")
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for result in executor.map(_assess, tasks):
            if result:
                outputs.append(result)
                print(
                    f"[done] Generated topic assessment for {result['speaker']} on {result['topic']}"
                )

    if outputs:
        out_path = out_dir / "analysis3_board_member_topic_assessments.json"
        out_path.write_text(json.dumps({"topic_assessments": outputs}, indent=2), encoding="utf-8")
        print(f"[done] Saved topic-level assessments -> {out_path}")

def _iter_analysis3_records(
    analysis_payload: dict,
) -> Iterable[Tuple[Optional[int], Optional[str], str, str]]:
    for record in analysis_payload.get("records", []):
        file_value = record.get("source_file") or record.get("file")
        for entry in record.get("results", []) or []:
            if not isinstance(entry, dict):
                continue
            prompt_window = None
            for pair in ("importance_valence", "redundancy_focus", "expertise_topics"):
                payload = entry.get(pair) or {}
                if not isinstance(payload, dict):
                    continue
                prompt_window = payload.get("prompt_window") or prompt_window
                if prompt_window:
                    break

            speaker, target_text = _resolve_speaker_and_text(
                file_value,
                entry.get("index") if entry.get("index") is not None else entry.get("entry_idx"),
                prompt_window,
                entry.get("speaker") or entry.get("attribution") or "",
                entry.get("target_text")
                or entry.get("content")
                or entry.get("utterance")
                or entry.get("text")
                or "",
            )
            yield (
                entry.get("index")
                if entry.get("index") is not None
                else entry.get("entry_idx"),
                file_value,
                speaker,
                target_text,
            )


def process_analysis3_predictions(
    analysis_payload: dict,
    out_dir: Path,
    input_path: Optional[Path] = None,
    debug: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if debug:
        for idx, file_value, speaker, response in _iter_analysis3_records(analysis_payload):
            file_display = file_value or "<UNKNOWN>"
            print(
                f"[debug] index={idx}, file={file_display}, speaker={speaker}, response={response}"
            )
    counts = _analysis3_label_counts(analysis_payload)
    if not counts:
        print("[warn] No construct labels detected in analysis3 payload; skipping plots.")
        return

    for construct, counter in counts.items():
        labels, values = zip(*sorted(counter.items(), key=lambda kv: kv[0]))
        fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.2), 4))
        ax.bar(labels, values, color="navy")
        ax.set_title(f"analysis3 predicted label counts – {construct}")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=35, labelsize=9)
        fig.tight_layout()
        out_path = out_dir / f"analysis3_{construct}_label_counts.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        print(f"[done] Saved label frequency plot for {construct} -> {out_path}")

    metrics_by_speaker, board_avgs, topic_stats = _aggregate_analysis3_metrics(
        analysis_payload
    )
    topic_details = _prepare_topic_metric_details(topic_stats)
    if metrics_by_speaker:
        for speaker, metric_values in metrics_by_speaker.items():
            fname = f"analysis3_metrics_for_{speaker.replace(' ', '_')}.png"
            make_per_speaker_metric_plot(
                speaker,
                metric_values,
                board_avgs,
                out_dir=out_dir,
                filename=fname,
                title=f"Per-metric scores for {speaker}",
            )
    else:
        print("[warn] No per-speaker metrics found; skipping board-member construct plots.")

    _plot_topic_metrics(
        topic_details,
        out_dir,
        filename_prefix="analysis3_metrics_for_",
        title_prefix="",
    )

    doc_path = None
    if input_path:
        doc_path = input_path.with_name("analysis3_doc_contributions.json")
        if not doc_path.exists():
            doc_path = Path("analysis3_doc_contributions.json")
    else:
        doc_path = Path("analysis3_doc_contributions.json")

    doc_payload = _load_doc_contributions(doc_path)
    doc_assessments = _collect_doc_assessments(doc_payload)
    member_assessments = _run_member_assessments(
        metrics_by_speaker, board_avgs, doc_assessments, out_dir
    )

    topic_passages = _collect_topic_passages(analysis_payload)
    _run_topic_assessments(
        topic_details,
        member_assessments or [],
        topic_passages,
        out_dir,
    )


def _normalize_file_base(filename: str) -> str:
    if not filename:
        return ""
    name = Path(filename).name
    return name.split(".", 1)[0]


_TRANSCRIPT_ENTRY_CACHE: Dict[str, List[dict]] = {}


def _load_entries_for_file(file_value: str) -> List[dict]:
    if file_value in _TRANSCRIPT_ENTRY_CACHE:
        return _TRANSCRIPT_ENTRY_CACHE[file_value]

    search_roots: List[Path] = []
    seen_roots = set()
    for root in (
        Path("generated_transcripts_with_predictions"),
        Path("generated_transcripts"),
        Path("minutes_transcripts"),
        Path("merged_minutes"),
        Path("."),
    ):
        if root not in seen_roots:
            search_roots.append(root)
            seen_roots.add(root)

    resolved = _resolve_transcript_path(file_value, search_roots)
    if resolved:
        _TRANSCRIPT_ENTRY_CACHE[file_value] = _load_transcript_entries(resolved)
    else:
        _TRANSCRIPT_ENTRY_CACHE[file_value] = []
    return _TRANSCRIPT_ENTRY_CACHE[file_value]


def _resolve_transcript_path(file_value: str, search_roots: List[Path]) -> Optional[Path]:
    candidate = Path(file_value)
    if candidate.exists():
        return candidate

    filename = candidate.name
    for root in search_roots:
        if not root:
            continue
        direct = root / filename
        if direct.exists():
            return direct

    for root in search_roots:
        if not root or not root.exists():
            continue
        try:
            match = next(root.rglob(filename))
        except StopIteration:
            continue
        return match
    return None


def _load_transcript_entries(path: Path) -> List[dict]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []

    for key in ("transcript", "minutes", "entries"):
        entries = payload.get(key)
        if isinstance(entries, list):
            return [entry for entry in entries if isinstance(entry, dict)]
    return []


def _extract_entry_context(entry: dict) -> Tuple[str, List[str], str]:
    speaker = entry.get("speaker") or entry.get("attribution") or "<UNKNOWN>"
    topics = (
        entry.get("topics_discussed_pred")
        or entry.get("topics_discussed")
        or entry.get("topics")
        or []
    )
    if isinstance(topics, str):
        topics = [topics]
    topics = [t for t in topics if isinstance(t, str)]
    content = entry.get("content") or entry.get("text") or entry.get("utterance") or ""
    return speaker, topics, content


def _score_from_label(construct: str, label: str) -> Optional[float]:
    lookup = ORDER_MAP.get(construct)
    if not lookup or not isinstance(label, str):
        return None
    label_clean = label.strip()
    if label_clean in lookup:
        return float(lookup[label_clean])
    lowered = label_clean.lower()
    for key, val in lookup.items():
        if key.lower() == lowered:
            return float(val)
    return None


def process_board_eval_predictions(pred_path: Path, out_dir: Path, debug: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    totals: dict[str, int] = defaultdict(int)
    correct: dict[str, int] = defaultdict(int)

    predictions: List[dict] = []
    files_seen: set[str] = set()

    with pred_path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            construct = obj.get("construct")
            gold = obj.get("gold_label")
            pred = obj.get("pred_label")
            file_value = obj.get("file") or obj.get("file_base")
            entry_index = obj.get("entry_index")
            speaker = obj.get("speaker") or obj.get("attribution")
            target_text = obj.get("target_text") or obj.get("content") or ""

            if isinstance(construct, str) and isinstance(gold, str) and isinstance(pred, str):
                totals[construct] += 1
                if gold == pred:
                    correct[construct] += 1

            if not (isinstance(construct, str) and isinstance(pred, str)):
                continue
            if file_value is None:
                continue
            try:
                idx_int = int(entry_index)
            except Exception:
                continue

            files_seen.add(str(file_value))
            predictions.append(
                {
                    "construct": construct,
                    "pred_label": pred,
                    "file_value": str(file_value),
                    "entry_index": idx_int,
                    "speaker": speaker,
                    "target_text": target_text,
                }
            )

    if totals:
        constructs = sorted(totals.keys())
        accuracies = [correct[c] / totals[c] if totals[c] else 0.0 for c in constructs]

        fig, ax = plt.subplots(figsize=(max(6, len(constructs) * 1.4), 4))
        ax.bar(constructs, accuracies, color="navy")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Accuracy")
        ax.set_title("Per-construct accuracy (board_eval)")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        out_path = out_dir / "board_eval_accuracy.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        print(f"[done] Saved board_eval accuracy plot -> {out_path}")

    if not predictions:
        print("[warn] No usable rows found in board_eval_predictions.jsonl; skipping plots.")
        return

    search_roots: List[Path] = []
    seen_roots = set()
    for root in (
        pred_path.parent,
        Path("."),
        Path("generated_transcripts"),
        Path("generated_transcripts_with_predictions"),
        Path("minutes_transcripts"),
        Path("merged_minutes"),
        Path("generated_transcripts/raw_transcripts"),
    ):
        if root and root not in seen_roots:
            search_roots.append(root)
            seen_roots.add(root)

    entries_by_base: Dict[str, List[dict]] = {}
    for file_value in files_seen:
        base = _normalize_file_base(file_value)
        if base in entries_by_base:
            continue
        resolved = _resolve_transcript_path(file_value, search_roots)
        if not resolved:
            print(f"[warn] Could not locate transcript for {file_value}; skipping entries.")
            entries_by_base[base] = []
            continue
        entries_by_base[base] = _load_transcript_entries(resolved)

    per_entry_payload: Dict[Tuple[str, int], dict] = {}
    skipped_missing_context = 0
    for pred in predictions:
        base = _normalize_file_base(pred["file_value"])
        entries = entries_by_base.get(base) or []
        idx = pred["entry_index"]

        entry = entries[idx] if 0 <= idx < len(entries) else None
        if entry is None:
            skipped_missing_context += 1

        speaker, topics, content = _extract_entry_context(entry or {})
        speaker = speaker or pred.get("speaker") or "<UNKNOWN>"
        content = content or pred.get("target_text") or ""
        key = (base, idx)
        payload = per_entry_payload.setdefault(
            key,
            {
                "speaker": speaker,
                "topics": topics,
                "content": content,
                "preds": {},
            },
        )
        if debug and payload["preds"] == {}:
            print(
                f"[debug] index={idx}, file={pred['file_value']}, speaker={speaker}, response={content}"
            )
        payload["preds"][pred["construct"]] = pred["pred_label"]

    if skipped_missing_context:
        print(
            f"[warn] Skipped {skipped_missing_context} predictions without transcript context."
        )

    if not per_entry_payload:
        print("[warn] No predictions could be matched to transcript entries; skipping plots.")
        return

    per_speaker_stats = defaultdict(
        lambda: {"sum": defaultdict(float), "cnt": defaultdict(int), "contribution": 0.0}
    )
    topic_stats = defaultdict(
        lambda: defaultdict(
            lambda: {"sum": defaultdict(float), "cnt": defaultdict(int), "contribution": 0.0}
        )
    )

    for payload in per_entry_payload.values():
        speaker = payload.get("speaker") or "<UNKNOWN>"
        topics = payload.get("topics") or []
        content = payload.get("content") or ""
        preds = payload.get("preds") or {}

        contrib_len = len(content) if isinstance(content, str) else 0
        spk_stats = per_speaker_stats[speaker]
        spk_stats["contribution"] += contrib_len

        for construct, label in preds.items():
            score = _score_from_label(construct, label)
            if score is None:
                continue
            spk_stats["sum"][construct] += score
            spk_stats["cnt"][construct] += 1

        for topic in topics:
            ts = topic_stats[topic][speaker]
            ts["contribution"] += contrib_len
            for construct, label in preds.items():
                score = _score_from_label(construct, label)
                if score is None:
                    continue
                ts["sum"][construct] += score
                ts["cnt"][construct] += 1

    speakers = sorted(per_speaker_stats.keys())

    per_speaker_means = {
        spk: {
            field: (
                per_speaker_stats[spk]["sum"][field]
                / per_speaker_stats[spk]["cnt"][field]
                if per_speaker_stats[spk]["cnt"][field] > 0
                else None
            )
            for field in BASE_FIELDS
        }
        for spk in speakers
    }

    def get_relevance_from_means(means: dict) -> float | None:
        return means.get("redundancy")

    contributions = {spk: per_speaker_stats[spk]["contribution"] for spk in speakers}
    total_contrib = sum(contributions.values())
    contrib_frac = {
        spk: (contributions[spk] / total_contrib if total_contrib > 0 else 0.0)
        for spk in speakers
    }

    indices = {}
    for spk in speakers:
        cfrac = contrib_frac[spk]
        exp_ = per_speaker_means[spk]["expertise"]
        pop_ = per_speaker_means[spk]["response_valence_triggered"]
        imp_ = per_speaker_means[spk]["importance"]
        rel_ = get_relevance_from_means(per_speaker_means[spk])
        foc_ = per_speaker_means[spk]["focus"]

        if None in (exp_, pop_, imp_, rel_, foc_):
            indices[spk] = None
        else:
            idx_val = (cfrac * exp_ * pop_ * imp_ / 2.0 + rel_ + 2.0 * foc_) * 12.5
            indices[spk] = idx_val

    def _avg_from_dict(d):
        vals = [v for v in d.values() if isinstance(v, (int, float))]
        return float(np.mean(vals)) if vals else np.nan

    expertise_vals = {spk: per_speaker_means[spk]["expertise"] for spk in speakers}
    popularity_vals = {
        spk: per_speaker_means[spk]["response_valence_triggered"] for spk in speakers
    }
    importance_vals = {spk: per_speaker_means[spk]["importance"] for spk in speakers}
    relevance_vals = {
        spk: get_relevance_from_means(per_speaker_means[spk]) for spk in speakers
    }
    focus_vals = {spk: per_speaker_means[spk]["focus"] for spk in speakers}
    contrib_frac_vals = {spk: contrib_frac[spk] for spk in speakers}

    metric_avgs_global = {
        "expertise": _avg_from_dict(expertise_vals),
        "popularity": _avg_from_dict(popularity_vals),
        "importance": _avg_from_dict(importance_vals),
        "novelty": _avg_from_dict(relevance_vals),
        "focus": _avg_from_dict(focus_vals),
        "contribution_frac": _avg_from_dict(contrib_frac_vals),
    }

    make_index_simple_plot(indices, out_dir=out_dir, filename="index_per_speaker_simple.png")

    for spk in speakers:
        metric_values_for_spk = {
            "expertise": per_speaker_means[spk]["expertise"],
            "popularity": per_speaker_means[spk]["response_valence_triggered"],
            "importance": per_speaker_means[spk]["importance"],
            "novelty": get_relevance_from_means(per_speaker_means[spk]),
            "focus": per_speaker_means[spk]["focus"],
            "contribution_frac": contrib_frac[spk],
        }

        filename = f"metrics_for_{spk.replace(' ', '_')}.png"
        make_per_speaker_metric_plot(
            spk,
            metric_values_for_spk,
            metric_avgs_global,
            out_dir=out_dir,
            filename=filename,
            title=f"Per-metric scores for {spk}",
        )

    _plot_topic_metrics(topic_stats, out_dir)

    print("[done] Generated prediction-derived plots in", out_dir)


def main() -> None:
    args = parse_args()
    input_path = Path(args.predictions)
    out_dir = Path(args.output_dir).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if input_path.suffix.lower() == ".jsonl":
        process_board_eval_predictions(input_path, out_dir, debug=args.debug)
        return

    # JSON payloads
    with input_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict) and "records" in payload:
        process_analysis3_predictions(
            payload, out_dir, input_path=input_path, debug=args.debug
        )
    else:
        raise ValueError(
            "Unrecognized input format: expected analysis3_predictions.json with 'records' "
            "or board_eval_predictions.jsonl."
        )


if __name__ == "__main__":
    main()
