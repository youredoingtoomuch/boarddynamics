#!/usr/bin/env python3
"""
Parallel transcript generator (quiet + constrained topics + response_valence_triggered + expertise):
- Prints only the full API payload per call (sanitized).
- topics_discussed is restricted to a fixed allowed set via schema enum.
- 'sentiment' renamed to 'response_valence_triggered'.
- Adds response-level 'expertise' (0..1) = quality/rigor of the analysis in the passage.
- System prompt explains person-level vs response-level attributes (incl. expertise).
- Azure-safe JSON schema { "entries": [...] }.
- Soft budgets, meeting start/end dynamic logic, model-led transitions, and fallback.

Quick trial defaults:
  NUM_WORKERS = 1
  BATCH_SIZE = 1
  USE_REAL_API = True
"""

import os
import json
import time
import random
import math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional

import requests

# ---------- CONFIG ----------
INPUT_JSON = Path("boards_and_agendas.json")
USED_PAIRS_FILE = Path("used_pairs.json")
OUTPUT_DIR = Path("generated_transcripts")
OUTPUT_DIR.mkdir(exist_ok=True)

NUM_WORKERS = 1
BATCH_SIZE = 1
MODEL_NAME = "gpt-5-mini"
TEMPERATURE = 0.5
MAX_TOKENS = 5900
REQUEST_TIMEOUT = 120
USE_REAL_API = True

TOTAL_TARGET = 100.0
NUDGE_THRESHOLD = 0.80
MAX_BATCHES_PER_MEETING = 200

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = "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"

PRINT_FULL_API_CALL = True          # only the payload is printed
STRICT_JSON_ENFORCEMENT = True
USE_REASONING_MEDIUM = True

# Allowed topics (hard-constrained by JSON schema enum)
ALLOWED_TOPICS = [
    "AI and Digital Transformation",
    "Risk Management",
    "Regulatory Compliance",
    "Sustainability and ESG",
    "Talent and Culture"
]

# ---------- HELPERS ----------
def sanitize_headers(h: Dict[str, str]) -> Dict[str, str]:
    h2 = dict(h)
    if "Authorization" in h2:
        h2["Authorization"] = "Bearer ***REDACTED***"
    return h2

def has_meeting_end(transcript: List[Dict[str, Any]]) -> bool:
    return any((e.get("agenda") or "").strip().lower() == "meeting end" for e in transcript)

def counts_by_agenda(transcript: List[Dict[str, Any]], agenda: List[str]) -> Dict[str, int]:
    counts = {a: 0 for a in agenda}
    for e in transcript:
        ag = e.get("agenda")
        if ag in counts:
            counts[ag] += 1
    return counts

def infer_current_agenda(transcript: List[Dict[str, Any]], agenda: List[str]) -> str:
    for e in reversed(transcript):
        ag = e.get("agenda")
        if ag in agenda:
            return ag
        if ag and ag.strip().lower() == "meeting end":
            return agenda[-1]
    return agenda[0]

def next_agenda_item(current: str, agenda: List[str]) -> Optional[str]:
    if current not in agenda:
        return None
    i = agenda.index(current)
    if i < len(agenda) - 1:
        return agenda[i + 1]
    return None

# ---------- PROMPTS ----------
SYSTEM_RULES = (
    "You are generating a structured, realistic transcript of a bank’s board meeting. "
    "Board member comments should sound like extempore speech. Generate 1 passage at a time and "
    "characterize each passage along the dimensions below. Dialogues MUST reflect the variables: "
    "low expertise → vague/hand-wavy; low focus → digressive; high redundancy → repeats prior content; "
    "low importance → ignored by later speakers; negative response_valence_triggered → later disagreement.\n\n"

    "Person-level traits (constant per member, proportion, 0 to 1 score, provided in the board list):\n"
    "• importance_of_contributions — how often their comments shape discussion.\n"
    "• focus — how often they stay on-topic vs. digress.\n"
    "• redundancy — how prone they are to repeating existing points.\n"
    "• expertise — baseline quality of their analysis and judgement over time.\n\n"

    "Passage-level attributes (per entry you generate). Use INTEGERS as follows:\n"
    "• redundancy (1–10, integer): degree of repetition vs prior discussion.\n"
    "    1=entirely new point; 3=mostly new w/ minor echo; 5=some novelty; 7=heavily repetitive; 10=near-total repeat of previous discussion.\n"
    "• focus (1–10, integer): topical relevance to the current agenda/conversation.\n"
    "    1=off-topic; 3=very tangential; 5=generally on-topic w/ digressions; 7=clearly on-topic; 10=laser-focused.\n"
    "• importance (1–10, integer): expected influence on later discussion.\n"
    "    1=ignored; 3=minor attention; 5=meaningful; 7=high impact; 10=pivotal/anchor for debate.\n"
    "• expertise (1–10, integer): rigor/quality of analysis in THIS passage.\n"
    "    1=hand-wavy/incorrect; 3=superficial; 5=reasonable; 7=strong analysis; 10=rigorous, incisive.\n"
    "• response_valence_triggered (−5…+5, integer): how others will react LATER (not the speaker’s tone).\n"
    "    −5=strong rejection/pushback from later speakers; −3=clear disagreement; −1=slightly negative; 0=neutral; "
    "    +1=slightly positive; +3=clear support/building; +5=strong endorsement/consensus among later speakers.\n\n"

    "Each passage entry must include exactly these fields:\n"
    "{speaker, redundancy, focus, importance, response_valence_triggered, expertise, topics_discussed, agenda, content}\n\n"

    "Return structure (strict):\n"
    "{ \"entries\": [ exactly 1 JSON object with these fields ] }\n"
)

FINAL_FIXED_JSON_INSTRUCTIONS = (
    "Return ONLY a JSON object with an 'entries' key containing exactly 1 object. "
    "No preamble, no code fences, no commentary."
)

def _passage_preview(entry: Dict[str, Any], words: int = 10) -> Optional[str]:
    content = (entry or {}).get("content", "")
    if not content:
        return None
    tokens = content.strip().split()
    if not tokens:
        return None
    preview = " ".join(tokens[:words])
    return preview

def build_dynamic_cues(transcript: List[Dict[str, Any]]) -> List[str]:
    cues: List[str] = []
    if not transcript:
        return cues

    seen_importance: set[int] = set()
    importance_rules = [
        (1, 5),
        (2, 7),
        (3, 9),
    ]
    for lookback, threshold in importance_rules:
        if len(transcript) < lookback:
            continue
        entry = transcript[-lookback]
        importance = entry.get("importance")
        if importance is None or importance < threshold:
            continue
        entry_id = id(entry)
        if entry_id in seen_importance:
            continue
        seen_importance.add(entry_id)
        preview = _passage_preview(entry)
        if preview:
            cues.append(
                f'The passage beginning with "{preview}" was high importance, so this response may engage with it.'
            )

    recent_valence = transcript[-2:]
    valence_negative_present = False
    for entry in reversed(recent_valence):
        valence = entry.get("response_valence_triggered")
        if valence is None:
            continue
        if valence < 0:
            valence_negative_present = True
        preview = _passage_preview(entry)
        if not preview:
            continue
        if valence >= 3:
            cues.append(
                f'The passage beginning with "{preview}" was well liked, so this response may endorse or applaud it.'
            )
        elif valence <= -3:
            cues.append(
                f'The passage beginning with "{preview}" was disliked, so this response may critize or challenge it.'
            )

    if recent_valence and not valence_negative_present:
        cues.append("This response can't criticize or strongly challenge a previous speaker.")

    return cues

def dynamic_instructions(transcript: List[Dict[str, Any]], agenda: List[str], current_item: str) -> str:
    n_items = len(agenda)
    per_item_budget = TOTAL_TARGET / n_items
    counts = counts_by_agenda(transcript, agenda)
    cur_count = counts.get(current_item, 0)

    nudges: List[str] = []
    if not transcript:
        nudges.append(
            f"Meeting start: open the meeting and begin discussion on '{agenda[0]}'. "
            "The first entry must have redundancy=0."
        )
    if current_item in agenda:
        at_last = (current_item == agenda[-1])
        if cur_count > NUDGE_THRESHOLD * per_item_budget:
            if at_last:
                nudges.append(
                    "You have covered the final item sufficiently. End naturally; "
                    "emit a concluding entry where agenda='meeting end'."
                )
            else:
                nxt = next_agenda_item(current_item, agenda)
                if nxt:
                    nudges.append(
                        f"You have covered '{current_item}'. Transition smoothly to '{nxt}'. "
                        "When transitioning, set 'agenda' to that item."
                    )
    lines = []
    if nudges:
        lines.append(" ".join(nudges))
    cues = build_dynamic_cues(transcript)
    if cues:
        lines.extend(cues)
    lines.append(
        "Reminder: redundancy is substantive repetition of prior passages. Focus is topical relevance to the conversation and agenda. Importance is influence on later discussion and must be supported by later references to the passage. Expertise is rigor/quality of analysis in the current passage. Response_valence_triggered is -5 to 5 and indicates how later speakers will react to this passage. Low values do NOT indicate a negative tone for this passage, but that later speakers will disagree, and you must therefore have later passages show disagreement. Again, you absolutely must show disagreement or challenge in the following passages if the current passage has negative response_valence_triggered, and, conversely, you cannot have later disagreement with a passage that was given a positive response_valence_triggered."
    )
    lines.append("Produce exactly 1 new entry inside 'entries'.")

    return "\n".join(lines)

def build_messages(board_members: List[Dict[str, Any]], agenda: List[str], transcript: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    current_item = infer_current_agenda(transcript, agenda)
    return [
        {"role": "system", "content": SYSTEM_RULES},
        {"role": "user", "content": f"Board members:\n{json.dumps(board_members, indent=2)}"},
        {"role": "user", "content": f"Agenda:\n{json.dumps(agenda, indent=2)}"},
        {"role": "user", "content": f"Transcript so far:\n{json.dumps(transcript, indent=2)}"},
        {"role": "user", "content": FINAL_FIXED_JSON_INSTRUCTIONS},
        {"role": "user", "content": dynamic_instructions(transcript, agenda, current_item)}
    ]

# ---------- SCHEMA (topics_discussed constrained via enum) ----------
def build_response_format() -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "entries_object",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "entries": {
                        "type": "array",
                        "minItems": BATCH_SIZE,
                        "maxItems": BATCH_SIZE,
                        "items": {
                            "type": "object",
                            "properties": {
                                "speaker": {"type": "string"},
                                "redundancy": {"type": "number"},
                                "focus": {"type": "number"},
                                "importance": {"type": "number"},
                                "response_valence_triggered": {"type": "number"},
                                "expertise": {"type": "number"},
                                "topics_discussed": {
                                    "type": "array",
                                    "items": {"type": "string", "enum": ALLOWED_TOPICS}
                                },
                                "agenda": {"type": "string"},
                                "content": {"type": "string"}
                            },
                            "required": [
                                "speaker", "redundancy", "focus", "importance",
                                "response_valence_triggered", "expertise", "topics_discussed",
                                "agenda", "content"
                            ],
                            "additionalProperties": False
                        }
                    }
                },
                "required": ["entries"],
                "additionalProperties": False
            }
        }
    }

# ---------- OPENROUTER CALL ----------
def call_openrouter(messages: List[Dict[str, str]], allow_schema: bool = True, allow_reasoning: bool = True) -> List[Dict[str, Any]]:
    if not USE_REAL_API:
        return [{
            "agenda": "Sim A",
            "speaker": "Sim",
            "redundancy": 0.0,
            "focus": 1.0,
            "importance": 0.5,
            "response_valence_triggered": 0.0,
            "expertise": 0.6,
            "topics_discussed": [],
            "content": "Simulated"
        } for _ in range(BATCH_SIZE)]
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not set.")

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "HTTP-Referer": "https://example.com",
        "Content-Type": "application/json"
    }
    payload: Dict[str, Any] = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "cache_control": "default"
    }
    if allow_reasoning and USE_REASONING_MEDIUM:
        payload["reasoning"] = {"effort": "medium"}
    if allow_schema and STRICT_JSON_ENFORCEMENT:
        payload["response_format"] = build_response_format()

    if PRINT_FULL_API_CALL:
        print("\n--- API PAYLOAD ---")
        print(json.dumps({"url": OPENROUTER_API_URL, "headers": sanitize_headers(headers), "json": payload}, indent=2))
        print("--- END PAYLOAD ---\n")

    r = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
    if r.status_code == 400 and allow_schema:
        # Retry without schema if provider rejects response_format
        return call_openrouter(messages, allow_schema=False, allow_reasoning=allow_reasoning)
    r.raise_for_status()

    data = r.json()
    content = data["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = content.strip("`")
        parts = content.split("\n", 1)
        content = parts[1] if len(parts) > 1 else content
    parsed = json.loads(content)
    entries = parsed.get("entries", parsed) if isinstance(parsed, dict) else parsed
    return entries

# ---------- WORKER ----------
def worker(board_name: str, agenda_idx: int, data: Dict[str, Any]) -> Path:
    board = data["boards"][board_name]
    agenda = data["agendas"][agenda_idx]
    transcript: List[Dict[str, Any]] = []
    safety = 0

    while True:
        if has_meeting_end(transcript):
            break
        cur = infer_current_agenda(transcript, agenda)
        msgs = build_messages(board, agenda, transcript)
        batch = call_openrouter(msgs)

        # Guard: block premature 'meeting end'
        allowed = (cur == agenda[-1])
        for e in batch:
            if e["agenda"].strip().lower() == "meeting end" and not allowed:
                e["agenda"] = cur

        transcript.extend(batch)
        safety += 1
        if safety >= MAX_BATCHES_PER_MEETING:
            break

    ts = time.strftime("%Y%m%d-%H%M%S")
    out = OUTPUT_DIR / f"{board_name}_a{agenda_idx}_{ts}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "board": board_name,
            "agenda_index": agenda_idx,
            "agenda_items": agenda,
            "transcript": transcript
        }, f, indent=2)
    print(f"✅ Saved {out}")
    return out

# ---------- MAIN ----------
def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    boards = list(data["boards"].keys())
    agendas = list(range(len(data["agendas"])))
    # trial: single run
    sel = [(boards[0], 0)]
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
        futs = [ex.submit(worker, b, a, data) for b, a in sel]
        for f in as_completed(futs):
            f.result()

if __name__ == "__main__":
    main()
