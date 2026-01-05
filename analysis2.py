#!/usr/bin/env python3
"""
Analysis pipeline (multi-worker, cached definitions in system prompt) + STRING LABELS + KV PARSING.

Key differences from JSON version:
- Model outputs simple key=value lines, NOT JSON.
- Predicts STRING labels, not 0..5 numbers:
    redundancy: novel|mixed|redundant
    focus: offtopic|mixed|ontopic
    importance: ignored|medium|high
    expertise: poor|moderate|excellent
    response_valence_triggered: unpopular|neutral|popular
- topics+agenda call returns:
    topics=topic1 | topic2
    agenda=<one agenda item>
- Evaluation reports simple accuracy per string field, plus agenda accuracy and topics bitwise accuracy.
"""

from __future__ import annotations
import argparse
import os
import re
import json
import time
import random
import requests
from pathlib import Path
from typing import List, Dict, Any, Tuple, Set
from concurrent.futures import ThreadPoolExecutor, as_completed

# ----------------- Config -----------------
CHUNK_SUMMARY_FILE = Path("chunk_summaries.json")
TRANSCRIPT_FILE = Path("generated_transcripts")   # dir or file; picks most recent if dir
OUTPUT_PRED_FILE = Path("analysis_predictions.json")

MODEL_NAME = os.getenv("OPENROUTER_MODEL", "gpt-5-mini")
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

NUM_WORKERS = int(os.getenv("NUM_WORKERS", "10"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "800"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "120"))
USE_REASONING_MEDIUM = os.getenv("USE_REASONING_MEDIUM", "1") not in {"0", "false", "False"}
PRINT_PAYLOAD = os.getenv("PRINT_PAYLOAD", "1") not in {"0", "false", "False"}
PRINT_RESPONSE_SNIPPET = os.getenv("PRINT_RESPONSE_SNIPPET", "1") not in {"0", "false", "False"}
JSON_SNIPPET_LEN = 1024

ALLOWED_TOPICS = [
    "AI and Digital Transformation",
    "Risk Management",
    "Regulatory Compliance",
    "Sustainability and ESG",
    "Talent and Culture",
]

# ----------------- Label sets (prefer transcript_helpers2) -----------------
LABEL_SETS: Dict[str, List[str]] = {
        "redundancy": [
            "topic_novel",
            "perspective_novel",
            "incremental",
            "redundant",
        ],
        "focus": [
            "on_topic",
            "sidetracked",
            "tangent",
            "callback",
        ],
        "importance": [
            "ignored",
            "medium",
            "high",
        ],
        "response_valence_triggered": [
            "unpopular",
            "mixed_response",
            "neutral",
            "popular",
        ],
        "expertise": [
            "mistake",
            "vague",
            "reasonable",
            "incisive",
            "domain_expert",
        ],
    }

ALL_FIELDS: Set[str] = {
    "topics_discussed",
    "agenda",
    "redundancy",
    "focus",
    "importance",
    "expertise",
    "response_valence_triggered",
}
# ----------------- Definitions (short, for minimal user prompts) -----------------
DEFINITIONS = {
    "topics_discussed": "Subset of 0-2 allowed themes explicitly discussed in the entry (or empty).",
    "agenda": "Single agenda item best aligned to the entry’s main intent.",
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
        "neutral = little or no evaluative reaction, or engagement that is informational rather than approving/disapproving. This covers no engagement as well as engagement that does not explicitly endorse or challenge."
    ),
}


# ----------------- Utilities -----------------

import codecs

CTRL_PATTERN = re.compile(r'[\x00-\x1f\x7f-\x9f]')
def load_chunk_summaries(path: Path) -> List[Tuple[int, str]]:
    """
    Load precomputed 7-passage chunk summaries from chunk_summaries.json.

    Expected format:
    {
      "chunks": [
        {"start_index": 0, "summary": "..."},
        {"start_index": 3, "summary": "..."},
        ...
      ]
    }
    """
    if not path.exists():
        print(f"[warn] Chunk summary file not found, proceeding without summaries: {path}")
        return []

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[warn] Failed to load chunk summaries from {path}: {e}")
        return []

    chunks = data.get("chunks", [])
    pairs: List[Tuple[int, str]] = []
    for c in chunks:
        try:
            start_idx = int(c.get("start_index"))
            summary = str(c.get("summary", "")).strip()
            if summary:
                pairs.append((start_idx, summary))
        except Exception:
            continue

    pairs.sort(key=lambda x: x[0])
    return pairs


def get_context_summary(chunks: List[Tuple[int, str]], window_start: int) -> str | None:
    """
    For a 4-entry window starting at `window_start`, select the summary whose
    start_index is the largest value < window_start (strictly less).

    Returns the summary text or None if no earlier chunk exists.
    """
    best_summary: str | None = None
    for start_idx, summary in chunks:
        if start_idx < window_start:
            best_summary = summary
        else:
            break
    return best_summary


def empty_predictions() -> Dict[str, Dict[int, Any]]:
    return {field: {} for field in ALL_FIELDS}


def normalize_predictions(raw: Dict[str, Any]) -> Dict[str, Dict[int, Any]]:
    preds = empty_predictions()
    if not isinstance(raw, dict):
        return preds

    for field in preds.keys():
        entries = raw.get(field, {})
        if not isinstance(entries, dict):
            continue
        for key, value in entries.items():
            try:
                idx = int(key)
            except (TypeError, ValueError):
                continue
            preds[field][idx] = value
    return preds
def strip_ctrl(s: str) -> str:
    """Remove control characters to avoid provider sanitization weirdness."""
    if not isinstance(s, str):
        return ""
    s = CTRL_PATTERN.sub(' ', s)
    return ' '.join(s.split())

def _print_json_error_context(text: str, lineno: int, colno: int, span: int = 3) -> None:
    lines = text.splitlines()
    start = max(0, lineno - 1 - span)
    end   = min(len(lines), lineno - 1 + span + 1)
    for i in range(start, end):
        prefix = ">> " if (i == lineno - 1) else "   "
        print(f"{prefix}{i+1:5d}: {lines[i]}")
        if i == lineno - 1:
            caret = " " * (colno + 7)
            print(f"{' ' * 4}{caret}^")

def _strip_json_comments_and_trailing_commas(text: str) -> str:
    text = text.lstrip(codecs.BOM_UTF8.decode("utf-8")) if isinstance(text, str) else text
    text = re.sub(r"//.*?$", "", text, flags=re.MULTILINE)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r",\s*([\]}])", r"\1", text)
    text = re.sub(r",\s*,", ",", text)
    return text

def load_json_lenient(path: Path) -> dict:
    """Lenient loader for your transcript JSONs (NOT model output)."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[json] Strict parse failed for {path.name}: line {e.lineno}, col {e.colno}")
        _print_json_error_context(raw, e.lineno, e.colno)

        cleaned = _strip_json_comments_and_trailing_commas(raw)
        try:
            obj = json.loads(cleaned)
            print("[json] Parsed after sanitizing comments/trailing commas.")
            return obj
        except json.JSONDecodeError as e2:
            print(f"[json] Sanitized parse still failed: line {e2.lineno}, col {e2.colno}")
            _print_json_error_context(cleaned, e2.lineno, e2.colno)
            raise

def latest_json_in_dir(path: Path) -> Path:
    if path.is_file():
        return path
    cands = sorted(path.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No transcript JSONs found in {path}")
    return cands[0]

def sanitize_headers(h: Dict[str, str]) -> Dict[str, str]:
    h = dict(h)
    if "Authorization" in h:
        h["Authorization"] = "Bearer ***REDACTED***"
    return h

def first_n_words(text: str, n: int =20) -> str:
    words = (text or "").strip().split()
    return " ".join(words[:n]) + ("..." if len(words) > n else "")

def extract_content(data: Dict[str, Any]) -> str:
    """Get raw assistant content string from OpenRouter response."""
    try:
        ch = (data.get("choices") or [{}])[0]
        msg = ch.get("message", {}) or {}
        content = msg.get("content", "")
        return content if isinstance(content, str) else ""
    except Exception:
        return ""

def window_text(window_entries: List[Dict[str, Any]]) -> str:
    lines = []
    for idx, e in enumerate(window_entries):
        speaker = strip_ctrl(e.get("speaker", "Unknown"))
        content = strip_ctrl(e.get("content", ""))
        lines.append(f"[{idx}] {speaker}: {content}")
    return "\n".join(lines)

# ---- KV parsing helpers ----

def parse_kv_lines(text: str) -> Dict[str, str]:
    """
    Parse lines like:
        field=value
        topics=a | b
    into a dict of lowercased keys -> raw value (unmodified).
    """
    out: Dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip().lower()] = v.strip()
    return out

def parse_enum_field(content: str, field: str, allowed: List[str]) -> str | None:
    """
    Extract a single enum label from KV content.
    The model is instructed to return `field=<label>`, but we are tolerant:
    - If KV key missing, treat whole content as label.
    - Case-insensitive, substring-friendly matching against allowed.
    """
    mapping = {a.lower(): a for a in allowed}
    d = parse_kv_lines(content)
    raw = d.get(field.lower())
    if not raw:
        raw = content.strip()
    if not raw:
        return None
    raw_norm = raw.lower()

    # exact
    if raw_norm in mapping:
        return mapping[raw_norm]

    # startswith or contains
    for key, canonical in mapping.items():
        if raw_norm.startswith(key) or key in raw_norm:
            return canonical

    return None

def parse_topics_agenda(content: str, agenda_items: List[str]) -> Tuple[List[str], str | None]:
    """
    Expect:
        topics=topic1 | topic2
        agenda=<agenda item>
    but tolerate minor deviations.
    """
    d = parse_kv_lines(content)
    topics_str = d.get("topics") or d.get("topics_discussed") or ""
    topics: List[str] = []
    topics_map = {t.lower(): t for t in ALLOWED_TOPICS}

    for part in topics_str.split("|"):
        name = part.strip()
        if not name:
            continue
        key = name.lower()
        if key in topics_map:
            topics.append(topics_map[key])
        else:
            for tkey, canonical in topics_map.items():
                if tkey in key:
                    topics.append(canonical)
                    break

    if len(topics) > 2:
        topics = topics[:2]

    agenda_raw = d.get("agenda") or ""
    agenda_map = {a.lower(): a for a in agenda_items}
    ag: str | None = None
    key = agenda_raw.lower()

    if key in agenda_map:
        ag = agenda_map[key]
    else:
        for akey, canonical in agenda_map.items():
            if akey in key:
                ag = canonical
                break

    return topics, ag

# ----------------- System + task prompts -----------------

def system_context(agenda_items: List[str]) -> str:
    return (
        "You are analyzing a transcript of a bank board meeting.\n"
        "You receive a 4-entry window with only 'speaker' and 'content'. "
        "Your task is to assign the correct labels based on the passage, "
        "the overall agenda, and the definitions and interaction rules below.\n\n"

        "Allowed topics_discussed (subset of 0–2, or empty):\n"
        f"{ALLOWED_TOPICS}\n\n"

        "Agenda items (choose exactly one):\n"
        f"{agenda_items}\n\n"

        "=== CONSTRUCT DEFINITIONS ===\n"
        "• redundancy ∈ {topic_novel, perspective_novel, incremental, redundant}\n"
        "    - topic_novel: introduces genuinely new substantive topic content not yet discussed for this agenda item.\n"
        "    - perspective_novel: stays on same topic but adds a clearly new angle, analysis, trade-off, metric, or implication.\n"
        "    - incremental: adds only a small extra nuance or detail beyond what was already said.\n"
        "    - redundant: adds zero new information; restates earlier content (e.g. 'I agree with X') with trivial rephrasing.\n"
        "    - If multiple seem plausible, prefer: topic_novel > perspective_novel > incremental > redundant.\n"
        "• focus ∈ {on_topic, sidetracked, tangent, callback}\n"
        "    - on_topic: main thrust directly advances the current agenda item.\n"
        "    - sidetracked: still about the current agenda item, but lost in narrow details or procedural weeds.\n"
        "    - tangent: main thrust is a digression far from the current agenda (story, unrelated pet topic, etc.).\n"
        "    - callback: returns to a previously concluded agenda item or earlier point that the board has moved on from.\n"
        "• importance ∈ {ignored, medium, high}\n"
        "    - ignored: no later passage meaningfully engages with this remark (no explicit build, endorsement, or challenge).\n"
        "    - medium: receives some later engagement (support, questions, or mild pushback) but is not central.\n"
        "    - high: becomes a focal point that is referenced or debated multiple times later.\n"
        "    - Both medium and high MUST have at least one later passage that clearly engages with the remark.\n"
        "• expertise ∈ {mistake, vague, reasonable, incisive, domain_expert}\n"
        "    - mistake: contains clear factual error, misreading of metrics, or obviously flawed logic.\n"
        "    - vague: generic, fuzzy, buzzword-heavy; not clearly wrong but not analytically substantive.\n"
        "    - reasonable: plausible and basically correct, but surface-level.\n"
        "    - incisive: clearly correct, well-structured analysis, but not relying on specialized technical/regulatory knowledge.\n"
        "    - domain_expert: incisive + explicit, correct use of specialized technical/regulatory knowledge.\n"
        "    - If both 'mistake' and 'vague' seem plausible, choose 'mistake'. If both 'incisive' and 'domain_expert' apply, choose 'domain_expert'.\n"
        "• response_valence_triggered ∈ {unpopular, mixed_response, neutral, popular}\n"
        "    - unpopular: later engagement clearly challenges or pushes back on the substance of this remark.\n"
        "    - popular: later engagement clearly endorses or builds on this remark positively.\n"
        "    - mixed_response: later engagement is ambivalent; a SINGLE response may mix positive and negative elements "
        "(e.g. 'I like the direction, but I’m worried about X'), or the overall pattern of reactions is clearly mixed.\n"
        "    - neutral: later engagement (if any) is informational/technical rather than clearly endorsing or opposing, "
        "or the remark simply does not attract strong evaluative reactions.\n\n"

        "=== INTERACTION RULES ===\n"
        "• Often times, successive comments focus on the same topic. Thus, for both importance and response_valence_triggered for a passage, later comments discussing the topic do not automatically demonstrate engagement with that passage. The later responses must directly reference the speaker or unique content of the passage in question to show it was not ignored.\n"
        "• importance='ignored' MUST pair with response_valence_triggered='neutral'.\n"
        "• Any non-neutral valence ('popular', 'unpopular', 'mixed_response') requires importance ∈ {medium, high} (never ignored).\n"
        "• medium and high importance MUST have at least one later passage that explicitly engages with this remark.\n"
        "• unpopular → a later entry must clearly challenge this remark.\n"
        "• popular → a later entry must clearly support or build on this remark.\n"
        "• mixed_response → at least one later response should be ambivalent (both positive and negative elements in a single remark) "
        "or there should be a clear mixture of positive and negative reactions overall.\n"
        "• Redundant remarks are usually on_topic or callback; tangents and sidetracked remarks are more likely to be topic_novel or perspective_novel.\n"
        "• Mistake-level expertise must include visible, non-subtle errors; do not label as 'mistake' for tiny ambiguities.\n"
        "• Focus='tangent' requires a real digression that does not materially advance the current agenda item.\n"
        "• Focus='sidetracked' = still on the agenda item, but bogged down in narrow or procedural details.\n"
        "• Importance is about whether later speakers explicitly engage with THIS remark, not just share the same topic.\n"
        "• When persona and labels conflict, ALWAYS label according to the text and these definitions, not persona.\n\n"

        "=== OUTPUT POLICY ===\n"
        "Return ONLY a JSON object with the fields:\n"
        "    { redundancy, focus, importance, expertise, response_valence_triggered,\n"
        "      topics_discussed, agenda }\n"
        "No explanations, no extra keys.\n"
    )

def task_topics_agenda(snippet_second: str) -> str:
    return (
        "Task: Label the SECOND entry (index 1).\n"
        f"Reference snippet: \"{snippet_second}\"\n"
        f"Definition (topics_discussed): {DEFINITIONS['topics_discussed']}\n"
        f"Definition (agenda): {DEFINITIONS['agenda']}\n"
        "Return EXACTLY TWO lines, nothing else:\n"
        "  topics=<0 to 3 topics from the allowed list, separated by ' | ' if more than one>\n"
        "  agenda=<one agenda item verbatim from the agenda list>\n"
        "Do not add commentary or extra lines."
    )

def task_string_enum(field: str, which: str, snippet: str, enum_vals: List[str]) -> str:
    return (
        f"Task: For the {which} entry, choose exactly ONE label for {field} from {enum_vals}.\n"
        f"Reference snippet: \"{snippet}\"\n"
        f"Definition ({field}): {DEFINITIONS.get(field, '')}\n"
        f"Output format: a SINGLE line\n"
        f"  {field}=<one of {enum_vals}>\n"
        "No extra text, no JSON, no explanation."
    )

# ----------------- OpenRouter call (returns plain text) -----------------

def call_openrouter(messages: List[Dict[str, str]]) -> str:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not set. Set env var OPENROUTER_API_KEY.")

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "HTTP-Referer": "https://example.com",
        "Content-Type": "application/json",
    }

    def do_call(payload: Dict[str, Any]) -> Dict[str, Any]:
        if PRINT_PAYLOAD:
            print("\n--- API PAYLOAD ---")
            print(json.dumps(
                {"url": OPENROUTER_API_URL,
                 "headers": sanitize_headers(headers),
                 "json": payload},
                indent=2, ensure_ascii=False))
            print("--- END PAYLOAD ---\n")

        attempts = 0
        last_text = ""
        while attempts < 4:
            attempts += 1
            try:
                r = requests.post(
                    OPENROUTER_API_URL,
                    headers=headers,
                    json=payload,
                    timeout=REQUEST_TIMEOUT,
                )
                status = r.status_code
                text   = r.text
                last_text = text
                if status in (429, 500, 502, 503, 504):
                    if PRINT_RESPONSE_SNIPPET:
                        print(f"[warn] HTTP {status} on attempt {attempts}; body snippet: {text[:400]}")
                    retry_after = r.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        time.sleep(float(retry_after))
                    else:
                        time.sleep((2 ** attempts) + random.uniform(0, 0.5))
                    continue
                r.raise_for_status()
                data = r.json()
                content = extract_content(data)
                if not content and PRINT_RESPONSE_SNIPPET:
                    print(f"[warn] Empty content on attempt {attempts}; raw body snippet: {text[:400]}")
                return data
            except requests.HTTPError as e:
                if PRINT_RESPONSE_SNIPPET:
                    print(f"[error] HTTPError attempt {attempts}: {e}; body: {getattr(e.response, 'text', '')[:400]}")
                time.sleep((2 ** attempts) + random.uniform(0, 0.5))
            except Exception as e:
                if PRINT_RESPONSE_SNIPPET:
                    print(f"[error] Exception attempt {attempts}: {e}")
                time.sleep((2 ** attempts) + random.uniform(0, 0.5))
        if PRINT_RESPONSE_SNIPPET and last_text:
            print(f"[error] All attempts failed; last body snippet: {last_text[:400]}")
        return {}

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "cache_control": "default",
    }
    if USE_REASONING_MEDIUM:
        payload["reasoning"] = {"effort": "medium"}

    data = do_call(payload)
    return extract_content(data)

# ----------------- Per-window worker -----------------

def process_window(start: int,
                   transcript: List[Dict[str, Any]],
                   agenda_items: List[str],
                   chunk_summaries: List[Tuple[int, str]],
                   required_fields: Set[str] | None = None) -> Dict[str, Dict[int, Any]]:
    if required_fields is None:
        required_fields = ALL_FIELDS
    else:
        required_fields = set(required_fields)
    w_idxs = [start + i for i in range(4)]
    window = [transcript[i] for i in w_idxs]
    win_min = [{"speaker": e.get("speaker", ""), "content": e.get("content", "")} for e in window]

    sys_prompt = system_context(agenda_items)
    win_txt = window_text(win_min)

    # Summary of surrounding passages from the 7-passage chunk model
    context_summary = get_context_summary(chunk_summaries, start)

    # Shared user context: optional summary, then the 4-entry window
    base_user_messages: List[Dict[str, str]] = []
    if context_summary:
        base_user_messages.append({
            "role": "user",
            "content": (
                "Summary of the window and surrounding passages for context:\n"
                f"{context_summary}\n"
            ),
        })
    base_user_messages.append({
        "role": "user",
        "content": "4-entry window (speaker + content only):\n" + win_txt,
    })

    first_snip  = first_n_words(win_min[0]["content"])
    second_snip = first_n_words(win_min[1]["content"])
    last_snip   = first_n_words(win_min[3]["content"])

    out: Dict[str, Dict[int, Any]] = {
        "topics_discussed": {},
        "agenda": {},
        "redundancy": {},
        "focus": {},
        "importance": {},
        "expertise": {},
        "response_valence_triggered": {},
    }

    # 1) Topics + Agenda for second
    if {"topics_discussed", "agenda"} & required_fields:
        messages = [
            {"role": "system", "content": sys_prompt},
            *base_user_messages,
            {"role": "user", "content": task_topics_agenda(second_snip)},
        ]
        resp1_text = call_openrouter(messages)
        topics, agenda = parse_topics_agenda(resp1_text, agenda_items)
        if "topics_discussed" in required_fields:
            out["topics_discussed"][w_idxs[1]] = topics
        if "agenda" in required_fields:
            out["agenda"][w_idxs[1]] = agenda

    # 2) Redundancy for last
    if "redundancy" in required_fields:
        messages = [
            {"role": "system", "content": sys_prompt},
            *base_user_messages,
            {
                "role": "user",
                "content": task_string_enum(
                    "redundancy", "last", last_snip, LABEL_SETS["redundancy"]
                ),
            },
        ]
        resp2_text = call_openrouter(messages)
        out["redundancy"][w_idxs[3]] = parse_enum_field(
            resp2_text, "redundancy", LABEL_SETS["redundancy"]
        )

    # 3) Focus for last
    if "focus" in required_fields:
        messages = [
            {"role": "system", "content": sys_prompt},
            *base_user_messages,
            {
                "role": "user",
                "content": task_string_enum(
                    "focus", "last", last_snip, LABEL_SETS["focus"]
                ),
            },
        ]
        resp3_text = call_openrouter(messages)
        out["focus"][w_idxs[3]] = parse_enum_field(
            resp3_text, "focus", LABEL_SETS["focus"]
        )

    # 4) Importance for first
    if "importance" in required_fields:
        messages = [
            {"role": "system", "content": sys_prompt},
            *base_user_messages,
            {
                "role": "user",
                "content": task_string_enum(
                    "importance", "first", first_snip, LABEL_SETS["importance"]
                ),
            },
        ]
        resp4_text = call_openrouter(messages)
        out["importance"][w_idxs[0]] = parse_enum_field(
            resp4_text, "importance", LABEL_SETS["importance"]
        )

    # 5) Expertise for first
    if "expertise" in required_fields:
        messages = [
            {"role": "system", "content": sys_prompt},
            *base_user_messages,
            {
                "role": "user",
                "content": task_string_enum(
                    "expertise", "first", first_snip, LABEL_SETS["expertise"]
                ),
            },
        ]
        resp5_text = call_openrouter(messages)
        out["expertise"][w_idxs[0]] = parse_enum_field(
            resp5_text, "expertise", LABEL_SETS["expertise"]
        )

    # 6) Triggered sentiment for first
    if "response_valence_triggered" in required_fields:
        messages = [
            {"role": "system", "content": sys_prompt},
            *base_user_messages,
            {
                "role": "user",
                "content": task_string_enum(
                    "response_valence_triggered",
                    "first",
                    first_snip,
                    LABEL_SETS["response_valence_triggered"],
                ),
            },
        ]
        resp6_text = call_openrouter(messages)
        out["response_valence_triggered"][w_idxs[0]] = parse_enum_field(
            resp6_text,
            "response_valence_triggered",
            LABEL_SETS["response_valence_triggered"],
        )

    return out

# ----------------- Main (parallel windows) -----------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run analysis predictions over transcript windows."
    )
    parser.add_argument(
        "--continue",
        dest="resume",
        action="store_true",
        help=(
            "Skip already populated predictions by only requesting values that are "
            "missing or null in the existing analysis_predictions.json file."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    # Load transcript
    src = latest_json_in_dir(TRANSCRIPT_FILE)
    print(f"[info] Using transcript: {src}")
    data = load_json_lenient(src)

    agenda_items: List[str] = data["agenda_items"]
    transcript: List[Dict[str, Any]] = data["transcript"]
    n = len(transcript)
    if n < 4:
        print("Transcript too short for 4-entry windows.")
        return

    # Load 7-passage chunk summaries for contextual prompts
    chunk_summaries = load_chunk_summaries(CHUNK_SUMMARY_FILE)
    if chunk_summaries:
        print(f"[info] Loaded {len(chunk_summaries)} chunk-level summaries from {CHUNK_SUMMARY_FILE}")
    else:
        print("[info] No chunk-level summaries loaded; running without additional context.")

    starts = list(range(0, n - 3))

    if args.resume:
        if OUTPUT_PRED_FILE.exists():
            try:
                existing = load_json_lenient(OUTPUT_PRED_FILE)
                preds = normalize_predictions(existing.get("predictions", {}))
                print(
                    f"[info] Resume mode: loaded existing predictions from {OUTPUT_PRED_FILE}"
                )
            except Exception as exc:
                print(
                    f"[warn] Failed to load existing predictions from {OUTPUT_PRED_FILE}: {exc}."
                )
                preds = empty_predictions()
        else:
            print(
                f"[warn] --continue specified but {OUTPUT_PRED_FILE} does not exist; starting fresh."
            )
            preds = empty_predictions()
    else:
        preds = empty_predictions()

    per_start_fields: Dict[int, Set[str]] = {}
    if args.resume:
        for s in starts:
            required: Set[str] = set()
            idx_first = s
            idx_second = s + 1
            idx_last = s + 3

            if any(
                preds[field].get(idx_second) is None
                for field in ("topics_discussed", "agenda")
            ):
                required.update({"topics_discussed", "agenda"})
            if preds["redundancy"].get(idx_last) is None:
                required.add("redundancy")
            if preds["focus"].get(idx_last) is None:
                required.add("focus")
            if preds["importance"].get(idx_first) is None:
                required.add("importance")
            if preds["expertise"].get(idx_first) is None:
                required.add("expertise")
            if preds["response_valence_triggered"].get(idx_first) is None:
                required.add("response_valence_triggered")

            if required:
                per_start_fields[s] = required

    if args.resume:
        starts_to_process = [s for s in starts if s in per_start_fields]
        if starts_to_process:
            print(
                f"[info] Resume mode: processing {len(starts_to_process)} of {len(starts)} windows."
            )
        else:
            print(
                f"[info] Resume mode: no windows require processing; using existing predictions."
            )
    else:
        starts_to_process = starts

    if starts_to_process:
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
            futures = {
                ex.submit(
                    process_window,
                    s,
                    transcript,
                    agenda_items,
                    chunk_summaries,
                    per_start_fields.get(s),
                ): s
                for s in starts_to_process
            }
            for fut in as_completed(futures):
                res = fut.result()
                for k in preds.keys():
                    preds[k].update(res[k])

    # Save predictions
    out = {"source_file": str(src), "agenda_items": agenda_items, "predictions": preds}
    with open(OUTPUT_PRED_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved predictions to {OUTPUT_PRED_FILE}")

    # ------------ Evaluation (string accuracies) ------------
    def collect_pairs_str(field: str) -> Tuple[List[str], List[str]]:
        y_true, y_pred = [], []
        for idx, pred_val in preds[field].items():
            gt = transcript[idx].get(field)
            if gt is None or pred_val is None:
                continue
            try:
                y_true.append(str(gt).strip())
                y_pred.append(str(pred_val).strip())
            except Exception:
                continue
        return y_true, y_pred

    def accuracy(y_true: List[str], y_pred: List[str]) -> float:
        if not y_true:
            return float("nan")
        correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
        return correct / len(y_true)

    acc_redundancy = accuracy(*collect_pairs_str("redundancy"))
    acc_focus      = accuracy(*collect_pairs_str("focus"))
    acc_importance = accuracy(*collect_pairs_str("importance"))
    acc_expertise  = accuracy(*collect_pairs_str("expertise"))
    acc_trigsent   = accuracy(*collect_pairs_str("response_valence_triggered"))

    # Agenda accuracy
    total_agenda = correct_agenda = 0
    for idx, pred_ag in preds["agenda"].items():
        gt_ag = transcript[idx].get("agenda")
        if gt_ag is None or pred_ag is None:
            continue
        total_agenda += 1
        if pred_ag == gt_ag:
            correct_agenda += 1
    agenda_acc = (correct_agenda / total_agenda) if total_agenda else float("nan")

    # Topics bitwise accuracy
    total_bits = correct_bits = 0
    for idx, pred_list in preds["topics_discussed"].items():
        gt_list = transcript[idx].get("topics_discussed")
        if gt_list is None:
            continue
        pred_set = set(pred_list or [])
        gt_set = set(gt_list or [])
        for topic in ALLOWED_TOPICS:
            total_bits += 1
            if (topic in pred_set) == (topic in gt_set):
                correct_bits += 1
    topics_bit_acc = (correct_bits / total_bits) if total_bits else float("nan")

    # Report
    print("\n=== Analysis Report (string labels, KV output) ===")
    print(f"Acc    redundancy              : {acc_redundancy:.3f}")
    print(f"Acc    focus                   : {acc_focus:.3f}")
    print(f"Acc    importance              : {acc_importance:.3f}")
    print(f"Acc    expertise               : {acc_expertise:.3f}")
    print(f"Acc    response_valence_trig.  : {acc_trigsent:.3f}")
    print(f"Agenda accuracy                : {agenda_acc:.3f}  (n={total_agenda})")
    print(f"Topics bitwise accuracy        : {topics_bit_acc:.3f}  (bits={total_bits})")
    print("Note: entries not covered by a 4-entry window are skipped.")
    print("===============================================\n")


if __name__ == "__main__":
    main()
