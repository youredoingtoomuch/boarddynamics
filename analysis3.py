#!/usr/bin/env python3
"""
Paired-label inference pipeline tailored for standard transcripts.

Key behaviors:
- Consumes plain transcripts/minutes ("transcript" or "minutes") without
  merged-training "type" markers.
- Uses 10-entry context windows anchored to multiples of five with per-construct
  start rules.
- Bundles related annotations into three paired API requests:
  * importance + response_valence_triggered
  * redundancy + focus
  * expertise + topics_discussed
- Provides a minutes-aware prompt variant and optionally includes likely-label
  hints derived from confusion matrices (following generate_training_data2.py).
- Drops agenda prediction entirely.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import time

import requests
from topics_config import load_allowed_topics, save_allowed_topics

# ----------------- Config -----------------
MODEL_NAME = os.getenv("OPENROUTER_MODEL", "gpt-5-mini")
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "120"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1200"))
DOC_MAX_TOKENS = 3000
NUM_WORKERS = int(os.getenv("NUM_WORKERS", "20"))
JSON_SNIPPET_LEN = 1200
DEFAULT_INPUT_DIR = Path("generated_transcripts")
DEFAULT_OUTPUT_FILE = Path("analysis3_predictions.json")
DEFAULT_DOC_OUTPUT_FILE = Path("analysis3_doc_contributions.json")
CONFUSION_DIR_TRANSCRIPTS = Path("confusion_matrices_transcript")
CONFUSION_DIR_MINUTES = Path("confusion_matrices_minutes")
LIKELY_LABEL_THRESHOLD = 0.1
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
RETRY_DELAY_SECONDS = float(os.getenv("RETRY_DELAY_SECONDS", "2"))

ALLOWED_TOPICS = load_allowed_topics()

LABEL_SETS: Dict[str, List[str]] = {
    "redundancy": ["topic_novel", "perspective_novel", "incremental", "redundant"],
    "focus": ["on_topic", "sidetracked", "tangent", "callback"],
    "importance": ["ignored", "medium", "high"],
    "response_valence_triggered": ["unpopular", "mixed_response", "neutral", "popular"],
    "expertise": ["mistake", "vague", "reasonable", "incisive", "domain_expert"],
}

DOC_CONSTRUCTS = [
    "redundancy",
    "focus",
    "importance",
    "expertise",
    "response_valence_triggered",
]

CONTRIBUTION_DEFINITIONS = {
    "redundancy": (
        "• redundancy ∈ {topic_novel, perspective_novel, incremental, redundant}\n"
        "    - topic_novel: introduces genuinely new substantive topic content not yet discussed for this agenda item.\n"
        "    - perspective_novel: stays on same topic but adds a clearly new angle, analysis, trade-off, metric, or implication.\n"
        "    - incremental: adds only a small extra nuance or detail beyond what was already said.\n"
        "    - redundant: adds zero new information; restates earlier content (e.g. 'I agree with X') with trivial rephrasing.\n"
        "    - If multiple seem plausible, prefer: topic_novel > perspective_novel > incremental > redundant.\n"
    ),
    "focus": (
        "• focus ∈ {on_topic, sidetracked, tangent, callback}\n"
        "    - on_topic: main thrust directly advances the current agenda item.\n"
        "    - sidetracked: still about the current agenda item, but lost in narrow details or procedural weeds.\n"
        "    - tangent: main thrust is a digression far from the current agenda (story, unrelated pet topic, etc.).\n"
        "    - callback: returns to a previously concluded agenda item or earlier point that the board has moved on from.\n"
    ),
    "importance": (
        "• importance ∈ {ignored, medium, high}\n"
        "    - ignored: no later passage meaningfully engages with this remark (no explicit build, endorsement, or challenge).\n"
        "    - medium: receives some later engagement (support, questions, or mild pushback) but is not central.\n"
        "    - high: becomes a focal point that is referenced or debated multiple times later.\n"
        "    - Both medium and high MUST have at least one later passage that clearly engages with the remark.\n"
    ),
    "expertise": (
        "• expertise ∈ {mistake, vague, reasonable, incisive, domain_expert}\n"
        "    - mistake: contains clear factual error, misreading of metrics, or obviously flawed logic.\n"
        "    - vague: generic, fuzzy, buzzword-heavy; not clearly wrong but not analytically substantive.\n"
        "    - reasonable: plausible and basically correct, but surface-level.\n"
        "    - incisive: clearly correct, well-structured analysis, but not relying on specialized technical/regulatory knowledge.\n"
        "    - domain_expert: incisive + explicit, correct use of specialized technical/regulatory knowledge.\n"
        "    - If both 'mistake' and 'vague' seem plausible, choose 'mistake'. If both 'incisive' and 'domain_expert' apply, choose 'domain_expert'.\n"
    ),
    "response_valence_triggered": (
        "• response_valence_triggered ∈ {unpopular, mixed_response, neutral, popular}\n"
        "    - unpopular: later engagement clearly challenges or pushes back on the substance of this remark.\n"
        "    - popular: later engagement clearly endorses or builds on this remark positively.\n"
        "    - mixed_response: later engagement is ambivalent; a SINGLE response may mix positive and negative elements\n"
    ),
}

DEFINITIONS = {
    "topics_discussed": "Subset of 0-2 allowed themes explicitly discussed in the entry (or empty).",
    "redundancy": (
        "topic_novel|perspective_novel|incremental|redundant. "
        "topic_novel = introduces a genuinely new substantive topic; "
        "perspective_novel = a major new angle/analysis on an existing topic; "
        "incremental = a modest new idea, nuance, or detail; "
        "redundant = recycles or restates previous points."
    ),
    "focus": (
        "on_topic|sidetracked|tangent|callback. Grade a bit harshly."
        "on_topic = directly advances current agenda item; "
        "sidetracked = still on the agenda topic but lost in minor/procedural weeds and doesn't push agenda forward; "
        "tangent = digression from current agenda such as an anecdote, tenuously relevant complaint, etc.; "
        "callback = returns to a previous agenda item or earlier point."
    ),
    "importance": (
        "ignored|medium|high (impact on subsequent discussion). "
        "ignored = largely ignored. No direct reaction to this comment; "
        "medium = gets some follow-up (support, questions, or mild pushback) but not pivotal; "
        "high = becomes a focal point that shapes later discussion. Very few comments should be 'high'."
    ),
    "expertise": (
        "mistake|vague|reasonable|incisive|domain_expert. Grade a bit harshly. "
        "mistake = clear factual or logical error; "
        "vague = handwavy with little analytic content or specific details; "
        "reasonable = plausible and basically correct but surface-level; "
        "incisive = excellent, clear-eyed analysis; "
        "domain_expert = Clear evidence of specialized technical or regulatory knowledge."
    ),
    "response_valence_triggered": (
        "unpopular|mixed_response|neutral|popular (how this passage was received later). Use popular sparingly. "
        "popular = clearly endorsed or built on positively later. No pushback or qualifications; "
        "unpopular = clearly challenged later; "
        "mixed_response = later engagement is ambivalent (a single response mixing positives and negatives, "
        "or a clear mixture of supportive and critical reactions overall); "
        "neutral = little or no evaluative reaction, or engagement that is informational rather than approving/disapproving."
    ),
}

_api_calls_made = 0
_API_CALL_LIMIT: Optional[int] = None
_planned_api_calls: Optional[int] = None
_progress_path: Optional[Path] = None
_api_call_lock = Lock()

# ----------------- Confusion matrix helpers -----------------


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except Exception:
        return 0


def _safe_index(value: Any) -> Optional[int]:
    try:
        return int(value)
    except Exception:
        return None


def _normalize_speaker(name: Any) -> str:
    if name is None:
        return ""
    return str(name).strip()


def _speaker_key(name: Any) -> str:
    return _normalize_speaker(name).casefold()


def _load_confusion_likelihoods(confusion_dir: Path) -> Dict[str, Dict[str, List[str]]]:
    """Load pred_label -> likely true labels map per construct."""

    lookup: Dict[str, Dict[str, List[str]]] = {}
    if not confusion_dir.exists():
        return lookup

    for path in confusion_dir.glob("*_confusion.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        construct = payload.get("construct") or path.stem.replace("_confusion", "")
        confusion = payload.get("confusion", {})
        labels = confusion.get("labels") or []
        matrix = confusion.get("matrix") or []
        if not labels or not matrix:
            continue

        mapping: Dict[str, List[str]] = {}
        for pred_idx, pred_label in enumerate(labels):
            total = 0
            row: List[Tuple[str, int]] = []
            for true_idx, true_label in enumerate(labels):
                column = matrix[true_idx] if true_idx < len(matrix) else []
                count = _safe_int(column[pred_idx]) if pred_idx < len(column) else 0
                row.append((true_label, count))
                total += count

            if not total:
                continue

            over_threshold = [
                label for label, count in row if total and (count / total) > LIKELY_LABEL_THRESHOLD
            ]
            if over_threshold:
                mapping[pred_label] = over_threshold

        if mapping:
            lookup[construct] = mapping

    return lookup


def _load_confusion_payloads(confusion_dir: Path) -> List[Dict[str, Any]]:
    """Return raw confusion-matrix payloads for downstream reporting."""

    if not confusion_dir.exists():
        return []

    payloads: List[Dict[str, Any]] = []
    for path in sorted(confusion_dir.glob("*_confusion.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        payloads.append({"source": str(path), "payload": payload})

    return payloads


# ----------------- Window helpers -----------------


def _entry_index(entry: Dict[str, Any]) -> int:
    for key in ("index", "entry_idx", "original_index"):
        value = entry.get(key)
        try:
            return int(value)
        except Exception:
            continue
    return 0


def _text_value(entry: Dict[str, Any], minutes: bool) -> str:
    if minutes:
        text = entry.get("minute") or entry.get("content") or ""
    else:
        text = entry.get("content") or ""
    return str(text).strip()


def _speaker(entry: Dict[str, Any]) -> str:
    for key in ("speaker", "speaker_name"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "Unknown"


def _window_bounds(target_idx: int, pair: str) -> Tuple[int, int]:
    if pair == "importance_valence":
        start = (target_idx // 5) * 5
    elif pair == "redundancy_focus":
        start = ((target_idx - 10) // 5 + 1) * 5
    else:  # expertise_topics
        start = ((target_idx - 7) // 5 + 1) * 5
    if start < 0:
        start = 0
    end = start + 9
    return start, end


def _window(entries: Sequence[Dict[str, Any]], start: int, end: int, *, minutes: bool) -> List[Dict[str, Any]]:
    filtered = [e for e in entries if start <= _entry_index(e) <= end]
    filtered.sort(key=_entry_index)
    return filtered


def _window_text(entries: List[Dict[str, Any]], *, minutes: bool) -> str:
    lines: List[str] = []
    for entry in entries:
        idx = _entry_index(entry)
        speaker = _speaker(entry)
        text = _text_value(entry, minutes)
        lines.append(f"[{idx}] {speaker}: {text}")
    return "\n".join(lines)


def _document_text(entries: List[Dict[str, Any]], *, minutes: bool) -> str:
    ordered = sorted(entries, key=_entry_index)
    return _window_text(ordered, minutes=minutes)


def _passage_lookup(entries: Sequence[Dict[str, Any]], *, minutes: bool) -> Dict[int, str]:
    """Map entry indices to formatted passages for later lookup."""

    lookup: Dict[int, str] = {}
    for entry in entries:
        idx = _entry_index(entry)
        speaker = _speaker(entry) or "Unknown"
        text = _text_value(entry, minutes)
        lookup[idx] = f"[{idx}] {speaker}: {text}"
    return lookup


def _board_members(entries: List[Dict[str, Any]]) -> List[str]:
    members = {_speaker(entry) for entry in entries}
    return sorted(member for member in members if member)


# ----------------- Prompt assembly -----------------


def _predicted_label(entry: Dict[str, Any], construct: str) -> Optional[str]:
    candidates = [
        entry.get(f"{construct}_pred_label"),
        entry.get(f"pred_{construct}"),
        entry.get(f"predicted_{construct}"),
        entry.get("pred_label"),
    ]
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def _likely_label_hint(entry: Dict[str, Any], construct: str, lookup: Dict[str, Dict[str, List[str]]]) -> str:
    predicted = _predicted_label(entry, construct)
    if not predicted:
        return ""

    construct_lookup = lookup.get(construct, {})
    likely = construct_lookup.get(predicted)
    if not likely:
        return ""

    likely_str = ", ".join(likely)
    return f"Likely true labels when pred_label={predicted!r}: {likely_str}."


def _pair_instructions(pair: str) -> Tuple[List[str], str]:
    if pair == "importance_valence":
        fields = ["importance", "response_valence_triggered"]
        summary = (
            "Provide importance (ignored|medium|high) and response_valence_triggered "
            "(unpopular|mixed_response|neutral|popular)."
        )
    elif pair == "redundancy_focus":
        fields = ["redundancy", "focus"]
        summary = (
            "Provide redundancy (topic_novel|perspective_novel|incremental|redundant) "
            "and focus (on_topic|sidetracked|tangent|callback)."
        )
    else:
        fields = ["expertise", "topics_discussed"]
        summary = (
            "Provide expertise (mistake|vague|reasonable|incisive|domain_expert) and topics_discussed "
            "(0-2 from the allowed list)."
        )
    return fields, summary


def _build_prompt(
    pair: str,
    entry: Dict[str, Any],
    window_entries: List[Dict[str, Any]],
    *,
    minutes: bool,
    likely_lookup: Dict[str, Dict[str, List[str]]],
) -> Tuple[List[Dict[str, str]], str]:
    fields, summary = _pair_instructions(pair)
    allowed_desc = "\n".join([f"- {name}: {DEFINITIONS[name]}" for name in fields if name in DEFINITIONS])
    target_text = _text_value(entry, minutes)
    target_idx = _entry_index(entry)
    window_text = _window_text(window_entries, minutes=minutes)

    hints: List[str] = []
    for field in fields:
        hint = _likely_label_hint(entry, field, likely_lookup)
        if hint:
            hints.append(f"{field}: {hint}")

    minutes_tag = "minutes" if minutes else "transcript"
    system = {
        "role": "system",
        "content": (
            "You are a careful rater for board discussions. "
            "Return a compact JSON object with the requested fields only; do not add commentary."
        ),
    }
    instructions = (
        f"Label the target {minutes_tag} passage and its 10-entry context. {summary}\n"
        f"Only use the allowed labels. Do not predict agenda items."
    )
    user_lines = [instructions]
    if allowed_desc:
        user_lines.append("Allowed label definitions:\n" + allowed_desc)
    if hints:
        user_lines.append("Likely labels (from confusion data):\n" + "\n".join(hints))
    user_lines.append(f"Allowed topics: {', '.join(ALLOWED_TOPICS)}")
    user_lines.append(f"Context window ({pair}) entries:\n{window_text}")
    user_lines.append(f"Target [{target_idx}]: {_speaker(entry)}: {target_text}")
    user_lines.append(
        "Respond with JSON: {" + ", ".join([f'\"{f}\"' for f in fields]) + "}."
    )

    return [system, {"role": "user", "content": "\n\n".join(user_lines)}], window_text


def _build_document_prompt(
    construct: str, doc_text: str, members: List[str], *, minutes: bool
) -> List[Dict[str, str]]:
    definition = CONTRIBUTION_DEFINITIONS.get(construct, "")
    minutes_tag = "minutes" if minutes else "transcript"

    system = {
        "role": "system",
        "content": (
            "You are a careful rater for board discussions. "
            "Return a compact JSON object and no extra commentary."
        ),
    }

    member_line = ", ".join(members) if members else "Unknown"
    user_lines = [
        (
            f"Assess the entire {minutes_tag} for construct '{construct}'. Provide ~one paragraph per board member "
            "summarizing how their contributions reflect this construct across the discussion. For each speaker, also "
            "list 2-4 entry numbers (indexes) under a field named 'passages' that most strongly illustrate the "
            "assessment. Use only numbers; do not include excerpts."
        ),
        "Use the definition below for grounding, but do not assign labels or scores.",
        definition,
        f"Board members observed: {member_line}",
        (
            "Return JSON: {\"construct\": \""
            + construct
            + (
                "\", \"speaker_assessments\": [{\"speaker\": <name>, \"assessment\": <~1 paragraph summary>, "
                "\"passages\": [<int>]}] }"
            )
        ),
        "If a speaker is unknown, use the name 'Unknown'.",
        (
            "Only include passage numbers that match the named speaker. If an example was attributed to another "
            "speaker, drop it instead of reassigning."
        ),
        f"Full {minutes_tag} text:\n{doc_text}",
    ]

    return [system, {"role": "user", "content": "\n\n".join(user_lines)}]


def _build_overall_prompt(doc_text: str, members: List[str], *, minutes: bool) -> List[Dict[str, str]]:
    minutes_tag = "minutes" if minutes else "transcript"
    member_line = ", ".join(members) if members else "Unknown"
    system = {
        "role": "system",
        "content": (
            "You are a careful rater for board discussions. "
            "Return concise JSON only."
        ),
    }
    user_lines = [
        (
            f"Provide a holistic assessment of the full {minutes_tag} for each board member. "
            "For every speaker, supply ~one paragraph that captures their overall contribution to the meeting. Also include "
            "2-4 entry numbers under a 'passages' field that illustrate the holistic assessment. Use only the index numbers for the speaker (no excerpts)."
        ),
        "Do not provide scores or rankings.",
        f"Board members observed: {member_line}",
        (
            "Return JSON: {\"speaker_overviews\": [{\"speaker\": <name>, "
            "\"assessment\": <~1 paragraph holistic overview>, \"passages\": [<int>]}] }"
        ),
        "If a speaker is unknown, use the name 'Unknown'.",
        (
            "Only include passage numbers when they clearly correspond to the named speaker. Drop any example where the speaker label does not match."
        ),
        f"Full {minutes_tag} text:\n{doc_text}",
    ]
    return [system, {"role": "user", "content": "\n\n".join(user_lines)}]


# ----------------- API + parsing -----------------


def _set_api_call_limit(limit: Optional[int]) -> None:
    global _API_CALL_LIMIT, _api_calls_made
    with _api_call_lock:
        _API_CALL_LIMIT = limit
        _api_calls_made = 0


def _persist_progress_locked(completed_calls: int) -> None:
    global _planned_api_calls, _progress_path
    if _planned_api_calls is None or _progress_path is None:
        return

    payload = {
        "total_calls": _planned_api_calls,
        "completed_calls": min(completed_calls, _planned_api_calls),
        "updated_at": time.time(),
    }
    try:
        _progress_path.parent.mkdir(parents=True, exist_ok=True)
        _progress_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        return


def _configure_progress_tracking(total_calls: Optional[int], path: Path) -> None:
    global _planned_api_calls, _progress_path
    with _api_call_lock:
        previous_path = _progress_path
        _planned_api_calls = total_calls
        _progress_path = path if total_calls is not None else None
        if _progress_path is not None:
            _persist_progress_locked(_api_calls_made)
        elif previous_path is not None:
            try:
                previous_path.unlink()
            except FileNotFoundError:
                return


def _chat_completion(
    messages: List[Dict[str, str]], *, test_mode: bool = False, max_tokens: Optional[int] = None
) -> str:
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": max_tokens or MAX_TOKENS,
    }

    global _api_calls_made, _API_CALL_LIMIT
    with _api_call_lock:
        if _API_CALL_LIMIT is not None and _api_calls_made >= _API_CALL_LIMIT:
            raise RuntimeError("API call limit reached in test mode")
        _api_calls_made += 1
        call_number = _api_calls_made
        _persist_progress_locked(_api_calls_made)

    if test_mode:
        sanitized_headers = dict(headers)
        if "Authorization" in sanitized_headers:
            sanitized_headers["Authorization"] = "Bearer ***"
        print(
            "API request",
            json.dumps(
                {
                    "call": call_number,
                    "url": OPENROUTER_API_URL,
                    "headers": sanitized_headers,
                    "payload": payload,
                },
                ensure_ascii=False,
            ),
        )
    attempts = 0
    while True:
        attempts += 1
        try:
            resp = requests.post(
                OPENROUTER_API_URL, json=payload, headers=headers, timeout=REQUEST_TIMEOUT
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("choices", [{}])[0].get("message", {}).get("content", "")
        except (requests.Timeout, requests.exceptions.ReadTimeout) as exc:
            if attempts > MAX_RETRIES:
                raise
            if not test_mode:
                print(
                    f"API timeout on call {call_number} attempt {attempts}/{MAX_RETRIES + 1}; "
                    f"retrying after {RETRY_DELAY_SECONDS}s"
                )
            time.sleep(RETRY_DELAY_SECONDS)
        except requests.RequestException as exc:
            error_text = getattr(getattr(exc, "response", None), "text", "")
            if error_text:
                print(
                    f"API failure on call {call_number} attempt {attempts}/{MAX_RETRIES + 1}: {error_text}"
                )
            else:
                print(
                    f"API failure on call {call_number} attempt {attempts}/{MAX_RETRIES + 1}: {exc}"
                )
            raise
        except Exception:
            raise


def _normalize_json_response(text: str) -> str:
    """Strip common wrappers and isolate the first JSON object substring."""

    if not text:
        return ""

    stripped = text.strip()
    fence_match = re.search(r"```(?:json)?(.*?)```", stripped, re.IGNORECASE | re.DOTALL)
    if fence_match:
        stripped = fence_match.group(1).strip()

    in_string = False
    escape = False
    brace_level = 0
    start_idx: Optional[int] = None

    for idx, char in enumerate(stripped):
        if escape:
            escape = False
            continue

        if char == "\\":
            escape = True
            continue

        if char == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == "{":
            if brace_level == 0:
                start_idx = idx
            brace_level += 1
        elif char == "}":
            if brace_level:
                brace_level -= 1
                if brace_level == 0 and start_idx is not None:
                    return stripped[start_idx : idx + 1].strip()

    return stripped


def _parse_json_response(text: str) -> Dict[str, Any]:
    normalized = _normalize_json_response(text)
    try:
        return json.loads(normalized)
    except Exception:
        snippet = normalized[:JSON_SNIPPET_LEN]
        raise ValueError(f"Failed to parse JSON from response: {snippet}")


def _merge_passages_into_assessments(
    parsed: Dict[str, Any], passage_lookup: Optional[Dict[int, str]] = None
) -> Dict[str, Any]:
    """Attach passage indices (and optional text) to matching speaker assessments."""

    speaker_assessments = parsed.get("speaker_assessments")
    target_field = "speaker_assessments"
    if not isinstance(speaker_assessments, list):
        speaker_assessments = parsed.get("speaker_overviews")
        target_field = "speaker_overviews"
    if not isinstance(speaker_assessments, list):
        return parsed

    # Build a lookup of speaker keys to collect passage indices.
    passage_index_lookup: Dict[str, List[int]] = {}
    for assessment in speaker_assessments:
        if not isinstance(assessment, dict):
            continue
        speaker = _normalize_speaker(assessment.get("speaker") or "Unknown")
        if not speaker:
            speaker = "Unknown"
        key = _speaker_key(speaker)
        passage_index_lookup.setdefault(key, [])
        raw_passages = assessment.get("passages")
        if isinstance(raw_passages, str):
            candidates = re.split(r"[^0-9]+", raw_passages)
        elif isinstance(raw_passages, (list, tuple)):
            candidates = list(raw_passages)
        else:
            candidates = []

        for candidate in candidates:
            if candidate in (None, ""):
                continue
            idx = None
            if isinstance(candidate, dict):
                idx = candidate.get("index")
                passage_speaker = candidate.get("speaker")
                if passage_speaker and _speaker_key(passage_speaker) != key:
                    continue
            else:
                idx = candidate
            idx_value = _safe_index(idx)
            if idx_value is not None:
                passage_index_lookup[key].append(idx_value)

    # Example passages may still arrive separately; attach only when speakers match.
    example_passages = parsed.get("example_passages", [])
    for passage in example_passages:
        if not isinstance(passage, dict):
            continue
        passage_speaker = passage.get("speaker")
        passage_idx = passage.get("index")
        key = _speaker_key(passage_speaker)
        if key and key in passage_index_lookup:
            idx_value = _safe_index(passage_idx)
            if idx_value is not None:
                passage_index_lookup[key].append(idx_value)

    for assessment in speaker_assessments:
        if not isinstance(assessment, dict):
            continue
        speaker = _normalize_speaker(assessment.get("speaker") or "Unknown")
        key = _speaker_key(speaker)
        unique_passages = sorted(
            {idx for idx in passage_index_lookup.get(key, []) if idx is not None}
        )
        if passage_lookup:
            resolved = []
            for idx in unique_passages:
                payload = {"index": idx}
                passage_text = passage_lookup.get(idx)
                if passage_text:
                    payload["passage"] = passage_text
                resolved.append(payload)
            assessment["passages"] = resolved
        else:
            assessment["passages"] = unique_passages

    # Remove any now-redundant example list from the payload to keep outputs concise.
    parsed.pop("example_passages", None)
    parsed[target_field] = speaker_assessments
    return parsed


def _call_and_parse(
    messages: List[Dict[str, str]],
    *,
    description: str,
    test_mode: bool = False,
    max_tokens: Optional[int] = None,
) -> Tuple[Dict[str, Any], str]:
    parsed: Dict[str, Any] = {}
    response_text = ""
    attempts = 0
    try:
        while True:
            attempts += 1
            response_text = _chat_completion(
                messages, test_mode=test_mode, max_tokens=max_tokens
            )
            try:
                parsed = _parse_json_response(response_text)
                break
            except ValueError:
                if attempts > MAX_RETRIES:
                    print(
                        f"Final parse failure for {description}; last response: {response_text}"
                    )
                    raise
                if not test_mode:
                    print(
                        f"Parse failure on attempt {attempts}/{MAX_RETRIES + 1} for {description}; "
                        f"retrying after {RETRY_DELAY_SECONDS}s"
                    )
                print(f"Raw response for {description} attempt {attempts}: {response_text}")
                time.sleep(RETRY_DELAY_SECONDS)
                continue
    except Exception as exc:  # pragma: no cover - runtime safety
        if response_text:
            print(
                f"API or parsing failure for {description}; last response: {response_text}"
            )
        else:
            print(f"API or parsing failure for {description}: {exc}")
        parsed = {"error": str(exc), "raw": str(getattr(exc, "args", [""])[0])}
        if not response_text:
            response_text = str(exc)
    return parsed, response_text


# ----------------- Core processing -----------------


def _detect_minutes(data: Dict[str, Any]) -> Tuple[bool, List[Dict[str, Any]]]:
    if "minutes" in data:
        return True, data.get("minutes", [])
    for key in ("entries", "transcript"):
        if key in data:
            return False, data.get(key, [])
    return False, []


def _has_explicit_index(entry: Dict[str, Any]) -> bool:
    return any(key in entry for key in ("index", "entry_idx", "original_index"))


def _prepare_entries(entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Assign sequential indices when none are present."""

    use_sequential = not any(_has_explicit_index(e) for e in entries)
    prepared: List[Dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        copy = dict(entry)
        if use_sequential:
            copy.setdefault("index", idx)
        prepared.append(copy)
    return prepared


def _document_assessments(
    entries: List[Dict[str, Any]], *, minutes: bool, test_mode: bool = False
) -> Dict[str, Any]:
    passage_lookup = _passage_lookup(entries, minutes=minutes)
    doc_text = _document_text(entries, minutes=minutes)
    members = _board_members(entries)
    constructs: Dict[str, Any] = {}
    worker_count = 1 if test_mode else max(1, NUM_WORKERS)

    def _run_construct(construct: str) -> Tuple[str, Dict[str, Any]]:
        messages = _build_document_prompt(construct, doc_text, members, minutes=minutes)
        parsed, response_text = _call_and_parse(
            messages,
            description=f"document-level {construct}",
            test_mode=test_mode,
            max_tokens=DOC_MAX_TOKENS,
        )
        parsed = _merge_passages_into_assessments(parsed, passage_lookup)
        parsed.pop("construct", None)
        payload: Dict[str, Any] = {
            "definition": CONTRIBUTION_DEFINITIONS.get(construct, ""),
            "response": parsed,
        }
        if response_text != str(parsed):
            payload["raw_response"] = response_text
        return construct, payload

    def _run_overall() -> Tuple[Dict[str, Any], str]:
        overall_messages = _build_overall_prompt(
            doc_text, members, minutes=minutes
        )
        return _call_and_parse(
            overall_messages,
            description="document-level overall contribution",
            test_mode=test_mode,
            max_tokens=DOC_MAX_TOKENS,
        )

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        construct_futures = {
            executor.submit(_run_construct, construct): construct
            for construct in DOC_CONSTRUCTS
        }
        overall_future = executor.submit(_run_overall)

        for future in as_completed(construct_futures):
            construct_key, payload = future.result()
            constructs[construct_key] = payload

        overall_parsed, overall_raw = overall_future.result()

    overall_parsed = _merge_passages_into_assessments(overall_parsed, passage_lookup)

    if overall_raw != str(overall_parsed):
        overall_payload: Dict[str, Any] = {
            "response": overall_parsed,
            "raw_response": overall_raw,
        }
    else:
        overall_payload = {"response": overall_parsed}

    return {
        "board_members": members,
        "constructs": constructs,
        "overall_contribution": overall_payload,
    }


def annotate_file(
    path: Path,
    *,
    minutes_flag: Optional[bool] = None,
    likely_lookup: Optional[Dict[str, Dict[str, List[str]]]] = None,
    test_mode: bool = False,
    topdown: bool = False,
    first_entries: Optional[int] = None,
) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    detected_minutes, entries = _detect_minutes(payload)
    minutes = minutes_flag if minutes_flag is not None else detected_minutes
    likely_lookup = likely_lookup or {}
    source_file = str(path)

    prepared_entries = _prepare_entries(entries)
    limit_count = max(first_entries, 0) if first_entries is not None else None
    limited_entries = (
        prepared_entries[:limit_count] if limit_count is not None else prepared_entries
    )

    results: List[Dict[str, Any]] = []
    if topdown:
        print("--topdown enabled: skipping per-passage annotations.")
    else:
        if limit_count is not None:
            print(
                "--first flag active: limiting per-passage annotations to "
                f"{limit_count} entry(ies)."
            )
        entry_worker_count = 1 if test_mode else max(1, NUM_WORKERS)

        def _annotate_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
            target_idx = _entry_index(entry)
            entry_result: Dict[str, Any] = {
                "index": target_idx,
                "entry_idx": entry.get("entry_idx"),
                "speaker": _speaker(entry),
            }

            for pair in ("importance_valence", "redundancy_focus", "expertise_topics"):
                start, end = _window_bounds(target_idx, pair)
                window_entries = _window(prepared_entries, start, end, minutes=minutes)
                messages, window_text = _build_prompt(
                    pair, entry, window_entries, minutes=minutes, likely_lookup=likely_lookup
                )
                parsed, response_text = _call_and_parse(
                    messages,
                    description=f"index {target_idx} ({pair})",
                    test_mode=test_mode,
                )

                entry_result[pair] = {
                    "prompt_window": window_text,
                    "prompt_target_index": target_idx,
                    "prompt_source_file": source_file,
                    "response": parsed,
                }
                if response_text != str(parsed):
                    entry_result[pair]["raw_response"] = response_text

                print(
                    f"Processed index {target_idx} ({pair}): "
                    f"{json.dumps(parsed, ensure_ascii=False)}"
                )

            return entry_result

        with ThreadPoolExecutor(max_workers=entry_worker_count) as executor:
            for entry_result in executor.map(_annotate_entry, limited_entries):
                results.append(entry_result)

    document_assessments = _document_assessments(
        prepared_entries, minutes=minutes, test_mode=test_mode
    )
    print(
        f"Processed document-level summaries for {path}: "
        f"{json.dumps(list(document_assessments.get('constructs', {}).keys()))}"
    )

    return {
        "source_file": source_file,
        "minutes": minutes,
        "results": results,
        "document_assessments": document_assessments,
    }


def _count_entries_for_path(path: Path) -> int:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0

    _, entries = _detect_minutes(payload)
    if isinstance(entries, list):
        return len(entries)
    return 0


def _planned_calls_for_file(
    path: Path, *, topdown: bool = False, first_entries: Optional[int] = None
) -> int:
    entry_count = _count_entries_for_path(path)
    if first_entries is not None:
        entry_count = min(entry_count, max(first_entries, 0))

    doc_calls = len(DOC_CONSTRUCTS) + 1
    if topdown:
        return doc_calls

    return doc_calls + (entry_count * 3)


def _progress_path_for_output(output_path: Path) -> Path:
    if output_path.name == "analysis3_predictions.json":
        return output_path.with_name("analysis3_progress.json")
    return output_path.with_name(f"{output_path.stem}_progress.json")


def _estimate_planned_api_calls(
    inputs: Sequence[Path], *, topdown: bool = False, first_entries: Optional[int] = None
) -> Optional[int]:
    totals = [
        _planned_calls_for_file(path, topdown=topdown, first_entries=first_entries)
        for path in inputs
    ]
    return sum(totals) if totals else None


# ----------------- CLI -----------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired-label inference for merged data.")
    parser.add_argument("inputs", nargs="*", type=Path, help="Input JSON files to annotate.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory to search for embed_merged2 outputs when no files are provided.",
    )
    parser.add_argument(
        "--minutes",
        action="store_true",
        help="Force minutes prompt variant (otherwise auto-detected).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="Where to write paired-label predictions.",
    )
    parser.add_argument(
        "--doc-output",
        type=Path,
        default=DEFAULT_DOC_OUTPUT_FILE,
        help="Where to write document-level board member contribution summaries.",
    )
    parser.add_argument(
        "--confusion-dir",
        type=Path,
        default=None,
        help="Directory containing *_confusion.json files for likely-label hints.",
    )
    parser.add_argument(
        "--first",
        type=int,
        default=None,
        help="Only run per-passage annotations for the first N entries in each file.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Limit to the first 5 API calls and print each request payload.",
    )
    parser.add_argument(
        "--topdown",
        action="store_true",
        help="Skip per-passage annotations and only run document-level assessments.",
    )
    parser.add_argument(
        "--topics",
        nargs="+",
        help="Override the allowed topics list (comma or space separated).",
    )
    return parser.parse_args(argv)


def _normalize_topics_arg(raw_topics: Optional[List[str]]) -> Optional[List[str]]:
    if not raw_topics:
        return None

    parsed: List[str] = []
    for entry in raw_topics:
        for part in entry.split(","):
            part = part.strip()
            if part:
                parsed.append(part)

    return parsed or None


def _apply_topic_override(raw_topics: Optional[List[str]]) -> None:
    global ALLOWED_TOPICS
    normalized = _normalize_topics_arg(raw_topics)
    if normalized is None:
        ALLOWED_TOPICS = load_allowed_topics()
        return

    ALLOWED_TOPICS = save_allowed_topics(normalized)


def _discover_inputs(input_dir: Path, minutes: bool) -> List[Path]:
    pattern = "*minutes*.json" if minutes else "transcript*.json"
    return sorted(
        path
        for path in input_dir.glob(pattern)
        if path.is_file() and path.parent == input_dir
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    _apply_topic_override(args.topics)
    inputs = args.inputs
    minutes_flag = args.minutes if args.minutes else None
    worker_count = 1 if args.test else max(1, NUM_WORKERS)
    if not inputs:
        inputs = _discover_inputs(args.input_dir, minutes_flag or False)
        if not inputs:
            print(f"No input files found under {args.input_dir}.")
            return 1

    planned_total = _estimate_planned_api_calls(
        inputs, topdown=args.topdown, first_entries=args.first
    )

    confusion_dir = args.confusion_dir
    if confusion_dir is None:
        confusion_dir = CONFUSION_DIR_MINUTES if (minutes_flag or False) else CONFUSION_DIR_TRANSCRIPTS
    likely_lookup = _load_confusion_likelihoods(confusion_dir)
    confusion_payloads = _load_confusion_payloads(confusion_dir)
    if likely_lookup:
        print(
            f"Loaded likely-label hints for {len(likely_lookup)} construct(s) from {confusion_dir}."
        )
    else:
        print(f"No likely-label hints loaded from {confusion_dir} (missing or empty).")
    if confusion_payloads:
        print(f"Returning {len(confusion_payloads)} confusion matrix payload(s) after analysis.")

    if args.test:
        test_limit = max(5, len(DOC_CONSTRUCTS) + 4)
        _set_api_call_limit(test_limit)
        if planned_total is not None:
            planned_total = min(planned_total, test_limit)
        print(
            f"Test mode enabled: limiting to first {test_limit} API calls and echoing request payloads."
        )
    else:
        _set_api_call_limit(None)

    progress_path = _progress_path_for_output(args.output)
    _configure_progress_tracking(planned_total, progress_path)

    print(f"Using {worker_count} worker(s) to annotate {len(inputs)} file(s).")

    output_records: List[Dict[str, Any]] = []
    document_records: List[Dict[str, Any]] = []

    def _annotate(path: Path) -> Optional[Dict[str, Any]]:
        print(f"Annotating {path} ...")
        try:
            return annotate_file(
                path,
                minutes_flag=minutes_flag,
                likely_lookup=likely_lookup,
                test_mode=args.test,
                topdown=args.topdown,
                first_entries=args.first,
            )
        except Exception as exc:  # pragma: no cover - runtime safety
            print(f"Failed to annotate {path}: {exc}")
            return None

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for record in executor.map(_annotate, inputs):
            if record:
                output_records.append(record)
                document_records.append(
                    {
                        "source_file": record.get("source_file"),
                        "minutes": record.get("minutes"),
                        "document_assessments": record.get("document_assessments", {}),
                    }
                )

    if not args.topdown:
        output_payload = {
            "records": output_records,
            "confusion_matrices": confusion_payloads,
            "document_summaries": document_records,
        }
        args.output.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
        print(
            f"Wrote {len(output_records)} file(s) and {len(confusion_payloads)} confusion payload(s) to {args.output}"
        )
    else:
        print(
            "--topdown run: skipping paired-label output write to avoid overwriting existing predictions."
        )

    doc_payload = {"records": document_records}
    args.doc_output.write_text(json.dumps(doc_payload, indent=2), encoding="utf-8")
    print(
        f"Wrote document-level summaries for {len(document_records)} file(s) to {args.doc_output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
