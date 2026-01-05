#!/usr/bin/env python3
"""
Test script: single-entry revision with full prompt/response echo.

- Loads latest transcript from ./generated_transcripts (or pass a file path as argv[1]).
- Builds CONTEXT = entries 1..15 (1-indexed; i.e., indices [0..14]) or up to len(transcript) if shorter.
- TARGET = entry 10 (1-indexed; i.e., index 9). If transcript shorter than 10 entries, exits.
- Sends a single OpenRouter call (google/gemini-2.5-flash-lite-preview-09-2025) with:
    • system prompt (definitions + rules)
    • user prompt containing the context and target
  Response must be a single JSON object with:
    { "idx": 9, optional keys among: redundancy, focus, importance, expertise, response_valence_triggered, topics_discussed, agenda }
- Prints:
    • FULL SYSTEM PROMPT
    • FULL USER PROMPT
    • RAW PROVIDER CONTENT
    • PARSED JSON (if parseable)

Env:
    export OPENROUTER_API_KEY=sk-...

Tip:
    Run: python test_single_entry.py [optional_path_to_transcript.json]
"""

import os
import sys
import re
import json
import requests
from pathlib import Path
from typing import Any, Dict, List, Optional

# ----------------- Config -----------------
TRANSCRIPT_DEFAULT_DIR = Path("generated_transcripts")
MODEL_NAME = "google/gemini-2.5-flash-lite-preview-09-2025"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = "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"
TEMPERATURE = 0.1
MAX_TOKENS = 600
REQUEST_TIMEOUT = 90
USE_REASONING_MEDIUM = True

# Target/Context (1-indexed in spec)
TARGET_ONE_BASED = 10          # "entry 10"
CONTEXT_END_ONE_BASED = 15     # "1-15 as context" (inclusive)

ALLOWED_TOPICS = [
    "AI and Digital Transformation",
    "Risk Management",
    "Regulatory Compliance",
    "Sustainability and ESG",
    "Talent and Culture",
]

# ----------------- Helpers -----------------
def latest_json(path: Path) -> Path:
    """Return `path` if it's a file; otherwise the newest *.json in that directory."""
    if path.is_file():
        return path
    cands = sorted(path.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No JSON files found in {path}")
    return cands[0]

def extract_json_block(text: str) -> Optional[str]:
    """Try to extract a JSON object/array from free-form text (handles fenced code)."""
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        parts = t.split("\n", 1)
        t = parts[1] if len(parts) > 1 else t
    # direct parse
    try:
        json.loads(t); return t
    except Exception:
        pass
    # regex fallback
    obj = re.search(r"\{(?:[^{}]|(?R))*\}", t)
    arr = re.search(r"\[(?:[^\[\]]|(?R))*\]", t)
    cand = obj.group(0) if obj else (arr.group(0) if arr else None)
    if not cand:
        return None
    try:
        json.loads(cand); return cand
    except Exception:
        return None

def first_json_from_choices(data: Dict[str, Any]) -> str:
    """Get choices[0].message.content as text."""
    ch = (data.get("choices") or [{}])[0]
    msg = ch.get("message", {}) or {}
    content = msg.get("content", "")
    return content.strip() if isinstance(content, str) else ""

# ----------------- Prompts -----------------
def system_prompt(agenda_items: List[str]) -> str:
    return (
        "You are revising numeric/categorical labels for a bank board meeting transcript.\n"
        "You will receive a CONTEXT (list of passages with current labels) and a single TARGET passage to review.\n"
        "Do NOT generate any new passage text. Return only a JSON object with optional revised fields.\n\n"
        "Constructs (integers expected):\n"
        "• redundancy (1–10): 1=new; 3=mostly new; 5=some novelty; 7=heavy repeat; 10=near-total repeat.\n"
        "• focus (1–10): 1=off-topic; 3=tangential; 5=generally on-topic w/digressions; 7=clearly on-topic; 10=laser-focused.\n"
        "• importance (1–10): 1=ignored; 3=minor; 5=meaningful; 7=high impact; 10=pivotal.\n"
        "• expertise (1–10): 1=hand-wavy/incorrect; 3=superficial; 5=reasonable; 7=strong; 10=rigorous.\n"
        "• response_valence_triggered (−5…+5): later reception (not tone). −5=strong pushback; 0=neutral; +5=strong endorsement.\n\n"
        "Categoricals:\n"
        f"• topics_discussed ⊆ {ALLOWED_TOPICS} (or omit if unchanged)\n"
        f"• agenda ∈ {agenda_items} (or omit if unchanged)\n\n"
        "Output format (STRICT):\n"
        "• Return ONLY a JSON object with required key \"idx\" (absolute index of TARGET), and any subset of:\n"
        "  redundancy, focus, importance, expertise, response_valence_triggered, topics_discussed, agenda\n"
        "• Omit or set null to leave a field unchanged. No prose. No code fences."
    )

def build_user_prompt(context_rows: List[Dict[str, Any]], target_row: Dict[str, Any]) -> str:
    ctx_json = json.dumps(context_rows, ensure_ascii=False, indent=2)
    tgt_json = json.dumps(target_row, ensure_ascii=False, indent=2)
    return (
        "CONTEXT (passages with current labels):\n"
        f"{ctx_json}\n\n"
        "TARGET (passage to review):\n"
        f"{tgt_json}\n\n"
        "Task: Return ONLY a JSON object with key \"idx\" (same as TARGET.idx) and any subset of revised fields.\n"
        "Omitted or null fields mean NO CHANGE."
    )

def response_format(agenda_items: List[str]) -> Dict[str, Any]:
    """Single-object schema with optional keys."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "single_revision",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "idx": {"type": "integer"},
                    "redundancy": {"type": ["integer", "null"], "minimum": 1, "maximum": 10},
                    "focus": {"type": ["integer", "null"], "minimum": 1, "maximum": 10},
                    "importance": {"type": ["integer", "null"], "minimum": 1, "maximum": 10},
                    "expertise": {"type": ["integer", "null"], "minimum": 1, "maximum": 10},
                    "response_valence_triggered": {"type": ["integer", "null"], "minimum": -5, "maximum": 5},
                    "topics_discussed": {
                        "type": ["array", "null"],
                        "items": {"type": "string", "enum": ALLOWED_TOPICS}
                    },
                    "agenda": {"type": ["string", "null"], "enum": agenda_items}
                },
                "required": ["idx"],
                "additionalProperties": False
            }
        }
    }

# ----------------- OpenRouter call -----------------
def call_openrouter(messages: List[Dict[str, str]], resp_format: Dict[str, Any]) -> Dict[str, Any]:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not set. export OPENROUTER_API_KEY=...")

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "HTTP-Referer": "https://example.com",
        "Content-Type": "application/json",
    }

    def do_call(payload: Dict[str, Any]) -> Dict[str, Any]:
        print("\n================== FULL API PAYLOAD ==================")
        print(json.dumps({"url": OPENROUTER_API_URL,
                          "headers": {"Authorization": "Bearer ***REDACTED***",
                                      "HTTP-Referer": headers["HTTP-Referer"],
                                      "Content-Type": headers["Content-Type"]},
                          "json": payload}, indent=2, ensure_ascii=False))
        print("======================================================\n")
        r = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        return r.json()

    # attempt with strict schema
    base = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "cache_control": "default",
        "response_format": resp_format,
    }
    if USE_REASONING_MEDIUM:
        base["reasoning"] = {"effort": "medium"}

    # 1) strict schema
    try:
        data = do_call(base)
        content = first_json_from_choices(data)
        print("============== RAW PROVIDER CONTENT (strict) ==========")
        print(content)
        print("=======================================================\n")
        if content:
            try:
                return json.loads(content)
            except Exception:
                pass
        cand = extract_json_block(content)
        if cand:
            return json.loads(cand)
    except Exception as e:
        print(f"[strict schema] parse/call failed: {e}")

    # 2) json_object (looser)
    base2 = dict(base)
    base2.pop("response_format", None)
    base2["response_format"] = {"type": "json_object"}
    try:
        data = do_call(base2)
        content = first_json_from_choices(data)
        print("============= RAW PROVIDER CONTENT (json_object) ======")
        print(content)
        print("=======================================================\n")
        if content:
            try:
                return json.loads(content)
            except Exception:
                pass
        cand = extract_json_block(content)
        if cand:
            return json.loads(cand)
    except Exception as e:
        print(f"[json_object] parse/call failed: {e}")

    # 3) no response_format + format reminder
    base3 = dict(base)
    base3.pop("response_format", None)
    base3["messages"] = messages + [{
        "role": "user",
        "content": "IMPORTANT: Return ONLY a valid JSON object (no prose, no code fences)."
    }]
    try:
        data = do_call(base3)
        content = first_json_from_choices(data)
        print("=========== RAW PROVIDER CONTENT (no schema) ==========")
        print(content)
        print("=======================================================\n")
        if content:
            try:
                return json.loads(content)
            except Exception:
                pass
        cand = extract_json_block(content)
        if cand:
            return json.loads(cand)
    except Exception as e:
        print(f"[no schema] parse/call failed: {e}")

    print("!! Could not parse JSON from provider after 3 strategies; returning empty object.")
    return {}

# ----------------- Main -----------------
def main():
    # Load transcript
    transcript_path = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_json(TRANSCRIPT_DEFAULT_DIR)
    with open(transcript_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    agenda_items = data.get("agenda_items") or data.get("agendas", [[]])[0]
    if not isinstance(agenda_items, list):
        agenda_items = []

    transcript: List[Dict[str, Any]] = data["transcript"]
    n = len(transcript)
    if n < TARGET_ONE_BASED:
        print(f"Transcript has only {n} entries; target entry {TARGET_ONE_BASED} not available.")
        return

    # Build context 1..15 (1-indexed) -> indices [0..14], cap by n
    context_end_idx = min(CONTEXT_END_ONE_BASED, n)  # inclusive in 1-based terms
    context_rows = []
    for idx in range(0, context_end_idx):  # 0..context_end_idx-1
        row = transcript[idx]
        context_rows.append({
            "idx": idx,
            "speaker": row.get("speaker"),
            "content": row.get("content"),
            "redundancy": row.get("redundancy"),
            "focus": row.get("focus"),
            "importance": row.get("importance"),
            "expertise": row.get("expertise"),
            "response_valence_triggered": row.get("response_valence_triggered"),
            "topics_discussed": row.get("topics_discussed"),
            "agenda": row.get("agenda"),
        })

    target_idx = TARGET_ONE_BASED - 1
    target_row = transcript[target_idx]
    target_view = {
        "idx": target_idx,
        "speaker": target_row.get("speaker"),
        "content": target_row.get("content"),
        "redundancy": target_row.get("redundancy"),
        "focus": target_row.get("focus"),
        "importance": target_row.get("importance"),
        "expertise": target_row.get("expertise"),
        "response_valence_triggered": target_row.get("response_valence_triggered"),
        "topics_discussed": target_row.get("topics_discussed"),
        "agenda": target_row.get("agenda"),
    }

    # Build prompts
    sys_text  = system_prompt(agenda_items)
    user_text = build_user_prompt(context_rows, target_view)

    # Print FULL PROMPT (as requested)
    print("\n===================== FULL SYSTEM PROMPT =====================")
    print(sys_text)
    print("===================== FULL USER PROMPT =======================")
    print(user_text)
    print("==============================================================\n")

    # Build messages and response schema
    messages = [
        {"role": "system", "content": sys_text},
        {"role": "user",   "content": user_text},
    ]
    resp_fmt = response_format(agenda_items)

    # Call OpenRouter
    resp = call_openrouter(messages, resp_format=resp_fmt)

    # Print PARSED JSON
    print("\n===================== PARSED JSON OUTPUT =====================")
    try:
        print(json.dumps(resp, indent=2, ensure_ascii=False))
    except Exception:
        print(resp)
    print("==============================================================")

if __name__ == "__main__":
    main()
