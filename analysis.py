#!/usr/bin/env python3
"""
Analysis pipeline (multi-worker, cached definitions in system prompt) + EXPERTISE + robust JSON parsing:

- Slides a 4-entry window over a base transcript (latest file in generated_transcripts/ by default).
- NUM_WORKERS workers: each worker processes ONE window (does 6 API calls), then takes another.
- System prompt includes ALL construct definitions & constraints (cached on provider).
- Dynamic/user prompts include only the 4-entry window, a disambiguating 10-word snippet, and a minimal task instruction.
- Constrained outputs:
    * topics_discussed ⊆ ALLOWED_TOPICS (enum)
    * agenda ∈ agenda_items (enum)
    * redundancy / focus / importance / expertise ∈ [0..5]
    * triggered_sentiment ∈ [-5..5]
- Evaluation:
    * R² for numerical (predictions ÷5 to map to ground-truth units stored in transcript)
    * Agenda accuracy (proportion correct)
    * Topics bitwise accuracy across ALLOWED_TOPICS
- Robust OpenRouter parsing:
    * Fallback if response_format is rejected
    * Extract JSON from content even if wrapped in prose or code fences
"""

import os
import re
import json
import time
import requests
from pathlib import Path
from typing import List, Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

# ----------------- Config -----------------
TRANSCRIPT_FILE = Path("generated_transcripts")   # directory or file; picks most recent if dir
OUTPUT_PRED_FILE = Path("analysis_predictions.json")

MODEL_NAME = "gpt-5-mini"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = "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"

NUM_WORKERS = 10
TEMPERATURE = 0.1
MAX_TOKENS = 800
REQUEST_TIMEOUT = 120
USE_REASONING_MEDIUM = True
STRICT_JSON_ENFORCEMENT = True
PRINT_PAYLOAD = True  # print sanitized payload only
PRINT_RESPONSE_SNIPPET = True
RETRY_BACKOFF_SEC = 2.0

ALLOWED_TOPICS = [
    "AI and Digital Transformation",
    "Risk Management",
    "Regulatory Compliance",
    "Sustainability and ESG",
    "Talent and Culture",
]

JSON_SNIPPET_LEN = 1024

# ----------------- Utilities -----------------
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

def r2_score(y_true: List[float], y_pred: List[float]) -> float:
    if len(y_true) == 0:
        return float("nan")
    mean_y = sum(y_true) / len(y_true)
    ss_res = sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred))
    ss_tot = sum((yt - mean_y) ** 2 for yt in y_true)
    return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")

def first_n_words(text: str, n: int = 10) -> str:
    words = (text or "").strip().split()
    return " ".join(words[:n]) + ("..." if len(words) > n else "")

def extract_json_block(text: str) -> str | None:
    """
    Try to extract the first JSON object or array from arbitrary text.
    Returns a JSON substring or None.
    """
    if not text:
        return None
    t = text.strip()
    # Strip code fences if present
    if t.startswith("```"):
        t = t.strip("`")
        parts = t.split("\n", 1)
        t = parts[1] if len(parts) > 1 else t
    # Try full parse first
    try:
        json.loads(t)
        return t
    except Exception:
        pass
    # Regex attempt: first {...} or [...]
    obj_match = re.search(r"\{(?:[^{}]|(?R))*\}", t)
    arr_match = re.search(r"\[(?:[^\[\]]|(?R))*\]", t)
    cand = obj_match.group(0) if obj_match else (arr_match.group(0) if arr_match else None)
    if not cand:
        return None
    try:
        json.loads(cand)
        return cand
    except Exception:
        return None

def first_json_from_choices(data: Dict[str, Any]) -> str:
    """Best-effort to extract text from a Chat Completions response."""
    ch = (data.get("choices") or [{}])[0]
    msg = ch.get("message", {}) or {}
    content = msg.get("content", "")
    return content.strip() if isinstance(content, str) else ""

# ----------------- OpenRouter call (robust) -----------------
def call_openrouter(messages: List[Dict[str, str]], response_format: Dict[str, Any] = None) -> Dict[str, Any]:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not set. Set env var OPENROUTER_API_KEY to your key.")

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "HTTP-Referer": "https://example.com",
        "Content-Type": "application/json",
    }

    def do_call(payload: Dict[str, Any]) -> Dict[str, Any]:
        if PRINT_PAYLOAD:
            print("\n--- API PAYLOAD ---")
            print(json.dumps({"url": OPENROUTER_API_URL,
                              "headers": sanitize_headers(headers),
                              "json": payload}, indent=2, ensure_ascii=False))
            print("--- END PAYLOAD ---\n")
        r = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
        # simple backoff on transient errors
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(RETRY_BACKOFF_SEC)
            r = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        return r.json()

    # Attempt 1: strict json_schema (if provided)
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "cache_control": "default",
    }
    if USE_REASONING_MEDIUM:
        payload["reasoning"] = {"effort": "medium"}
    if STRICT_JSON_ENFORCEMENT and response_format is not None:
        payload["response_format"] = response_format

    try:
        data = do_call(payload)
        content = first_json_from_choices(data)
        if content:
            try:
                return json.loads(content)
            except Exception:
                pass
        cand = extract_json_block(content)
        if cand:
            return json.loads(cand)
    except requests.HTTPError as e:
        # If 400 and we used a schema, drop it and try again below
        pass
    except Exception:
        pass

    # Attempt 2: json_object (looser)
    payload.pop("response_format", None)
    payload["response_format"] = {"type": "json_object"}
    try:
        data = do_call(payload)
        content = first_json_from_choices(data)
        if content:
            try:
                return json.loads(content)
            except Exception:
                pass
        cand = extract_json_block(content)
        if cand:
            return json.loads(cand)
    except Exception:
        pass

    # Attempt 3: no response_format + format reminder
    payload.pop("response_format", None)
    format_reminder = {
        "role": "user",
        "content": (
            "IMPORTANT: Return ONLY a valid JSON object as the entire reply. "
            "No prose, no code fences, no extra keys."
        )
    }
    payload["messages"] = messages + [format_reminder]
    try:
        data = do_call(payload)
        content = first_json_from_choices(data)
        if content:
            try:
                return json.loads(content)
            except Exception:
                pass
        cand = extract_json_block(content)
        if cand:
            return json.loads(cand)
    except Exception:
        pass

    # Final fallback: log and return empty dict (downstream .get(...) tolerates missing keys)
    if PRINT_RESPONSE_SNIPPET:
        print("!! Could not parse model output as JSON after 3 attempts. Raw content snippet:")
        try:
            print(first_json_from_choices(data)[:JSON_SNIPPET_LEN])
        except Exception:
            print("<no content>")
    return {}

# ----------------- Response schemas -----------------
def schema_topics_agenda(agenda_items: List[str]) -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "topics_agenda",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "topics_discussed": {
                        "type": "array",
                        "items": {"type": "string", "enum": ALLOWED_TOPICS}
                    },
                    "agenda": {"type": "string", "enum": agenda_items}
                },
                "required": ["topics_discussed", "agenda"],
                "additionalProperties": False
            }
        }
    }

def schema_scalar_0_5(field: str) -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": f"{field}_value",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {field: {"type": "number", "minimum": 0, "maximum": 5}},
                "required": [field],
                "additionalProperties": False
            }
        }
    }

def schema_sentiment() -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "triggered_sentiment_value",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "triggered_sentiment": {"type": "number", "minimum": -5, "maximum": 5}
                },
                "required": ["triggered_sentiment"],
                "additionalProperties": False
            }
        }
    }

# ----------------- System prompt (cached) -----------------
def system_context(agenda_items: List[str]) -> str:
    return (
        "You are analyzing a transcript of a bank board meeting.\n"
        "You will receive a 4-entry window with only 'speaker' and 'content'. "
        "Use the overall agenda and definitions below to provide labels. Expect board members to differ in their traits and behaviors.\n\n"
        "Allowed topics_discussed values (subset or empty):\n"
        f"{ALLOWED_TOPICS}\n\n"
        "Agenda items (choose exactly one when asked):\n"
        f"{agenda_items}\n\n"
        "Construct definitions & scales:\n"
        "• REDUNDANCY (0..5): Degree to which the target entry repeats ideas in the prior window context without adding anything new.\n"
        "  0=new; 1=mostly new; 2=moderately repetitive; 3=mixed; 4=heavily repetitive; 5=no new ideas or analysis.\n"
        "• FOCUS (0..5): Adherence to the agenda and previous speakers.\n"
        "  0=off-topic; 1=mostly off-topic; 2=moderately digressive; 3=a bit digressive; 4=clearly on-topic; 5=laser-focused.\n"
        "• IMPORTANCE (0..5): Influence on subsequent discussion (do others reference/debate/build on it?).\n"
        "  0=totally ignored; 1=mostly ignored; 2=modest; 3=meaningful; 4=high impact; 5=pivotal.\n"
        "• EXPERTISE (0..5): Quality/rigor of analysis in the target passage (evidence-based, precise, decision-useful, recognizes trade-offs).\n"
        "  0=clearly wrong; 1=weak/hand-wavy; 2=superficial; 3=solid; 4=strong; 5=rigorous and incisive.\n"
        "• TRIGGERED_SENTIMENT (−5..5): Reception by other members in future turns (not the speaker's tone).\n"
        "  −5=strong disagreement; −3=disagreement; −1=slightly negative; 0=neutral; +1=slightly positive; +3=positive; +5=highly supportive.\n\n"
        "Output policy:\n"
        "• When asked for a number, return only an object with a single key and numeric value in the requested range.\n"
        "• When asked for topics/agenda, return only the requested JSON object—no extra keys, no prose.\n"
    )

# ----------------- Dynamic/user prompts (minimal) -----------------
def window_text(window_entries: List[Dict[str, Any]]) -> str:
    lines = []
    for idx, e in enumerate(window_entries):
        speaker = e.get("speaker", "Unknown")
        content = e.get("content", "")
        lines.append(f"[{idx}] {speaker}: {content}")
    return "\n".join(lines)

def task_topics_agenda(snippet_second: str) -> str:
    return (
        "Task: Label the SECOND entry (index 1).\n"
        f"Reference snippet: \"{snippet_second}\"\n"
        "Return JSON: {\"topics_discussed\": [subset of allowed topics], \"agenda\": \"one agenda item\"}"
    )

def task_scalar(field: str, which: str, snippet: str) -> str:
    return (
        f"Task: Return {{\"{field}\": number}} in the specified range for the {which} entry.\n"
        f"Reference snippet: \"{snippet}\""
    )

def task_trigsent(snippet_first: str) -> str:
    return (
        "Task: Return {\"triggered_sentiment\": number} in −5..5 for the FIRST entry.\n"
        f"Reference snippet: \"{snippet_first}\""
    )

# ----------------- Per-window worker -----------------
def process_window(start: int,
                   transcript: List[Dict[str, Any]],
                   agenda_items: List[str]) -> Dict[str, Dict[int, Any]]:
    w_idxs = [start + i for i in range(4)]
    window = [transcript[i] for i in w_idxs]
    win_min = [{"speaker": e.get("speaker", ""), "content": e.get("content", "")} for e in window]

    sys_prompt = system_context(agenda_items)
    win_txt = window_text(win_min)

    # Snippets for disambiguation
    first_snip  = first_n_words(win_min[0]["content"])
    second_snip = first_n_words(win_min[1]["content"])
    last_snip   = first_n_words(win_min[3]["content"])

    out = {
        "topics_discussed": {},
        "agenda": {},
        "redundancy": {},
        "focus": {},
        "importance": {},
        "expertise": {},
        "triggered_sentiment": {},
    }

    # 1) Topics + Agenda for second
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "4-entry window (speaker + content only):\n" + win_txt},
        {"role": "user", "content": task_topics_agenda(second_snip)},
    ]
    resp1 = call_openrouter(messages, response_format=schema_topics_agenda(agenda_items))
    out["topics_discussed"][w_idxs[1]] = resp1.get("topics_discussed", [])
    out["agenda"][w_idxs[1]] = resp1.get("agenda")

    # 2) Redundancy for last
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "4-entry window (speaker + content only):\n" + win_txt},
        {"role": "user", "content": task_scalar("redundancy", "last", last_snip)},
    ]
    resp2 = call_openrouter(messages, response_format=schema_scalar_0_5("redundancy"))
    out["redundancy"][w_idxs[3]] = resp2.get("redundancy")

    # 3) Focus for last
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "4-entry window (speaker + content only):\n" + win_txt},
        {"role": "user", "content": task_scalar("focus", "last", last_snip)},
    ]
    resp3 = call_openrouter(messages, response_format=schema_scalar_0_5("focus"))
    out["focus"][w_idxs[3]] = resp3.get("focus")

    # 4) Importance for first
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "4-entry window (speaker + content only):\n" + win_txt},
        {"role": "user", "content": task_scalar("importance", "first", first_snip)},
    ]
    resp4 = call_openrouter(messages, response_format=schema_scalar_0_5("importance"))
    out["importance"][w_idxs[0]] = resp4.get("importance")

    # 5) Expertise for first
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "4-entry window (speaker + content only):\n" + win_txt},
        {"role": "user", "content": task_scalar("expertise", "first", first_snip)},
    ]
    resp5 = call_openrouter(messages, response_format=schema_scalar_0_5("expertise"))
    out["expertise"][w_idxs[0]] = resp5.get("expertise")

    # 6) Triggered sentiment for first
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "4-entry window (speaker + content only):\n" + win_txt},
        {"role": "user", "content": task_trigsent(first_snip)},
    ]
    resp6 = call_openrouter(messages, response_format=schema_sentiment())
    out["triggered_sentiment"][w_idxs[0]] = resp6.get("triggered_sentiment")

    return out

# ----------------- Main (parallel windows) -----------------
def main():
    # Load transcript
    src = latest_json_in_dir(TRANSCRIPT_FILE)
    with open(src, "r", encoding="utf-8") as f:
        data = json.load(f)

    agenda_items: List[str] = data["agenda_items"]
    transcript: List[Dict[str, Any]] = data["transcript"]
    n = len(transcript)
    if n < 4:
        print("Transcript too short for 4-entry windows.")
        return

    starts = list(range(0, n - 3))

    # Collect predictions
    preds = {
        "topics_discussed": {},
        "agenda": {},
        "redundancy": {},
        "focus": {},
        "importance": {},
        "expertise": {},
        "triggered_sentiment": {},
    }

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
        futures = {ex.submit(process_window, s, transcript, agenda_items): s for s in starts}
        for fut in as_completed(futures):
            res = fut.result()
            for k in preds.keys():
                preds[k].update(res[k])

    # Save predictions
    out = {"source_file": str(src), "agenda_items": agenda_items, "predictions": preds}
    with open(OUTPUT_PRED_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved predictions to {OUTPUT_PRED_FILE}")

    # ------------- Evaluate -------------
    def collect_num(field: str, rescale: float) -> Tuple[List[float], List[float]]:
        y_true, y_pred = [], []
        for idx, pred_val in preds[field].items():
            gt = transcript[idx].get(field)
            if gt is None:
                continue
            y_true.append(float(gt))
            y_pred.append(float(pred_val) / rescale)
        return y_true, y_pred

    # Numerical in [0,1] → ÷5; triggered_sentiment in [-1,1] → ÷5
    ytr, ypr = collect_num("redundancy", 5.0);          r2_redundancy = r2_score(ytr, ypr)
    ytr, ypr = collect_num("focus", 5.0);               r2_focus      = r2_score(ytr, ypr)
    ytr, ypr = collect_num("importance", 5.0);          r2_importance = r2_score(ytr, ypr)
    ytr, ypr = collect_num("expertise", 5.0);           r2_expertise  = r2_score(ytr, ypr)
    ytr, ypr = collect_num("triggered_sentiment", 5.0); r2_trigsent   = r2_score(ytr, ypr)

    # Agenda accuracy
    total_agenda = correct_agenda = 0
    for idx, pred_ag in preds["agenda"].items():
        gt_ag = transcript[idx].get("agenda")
        if gt_ag is None:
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
        pred_set = set(pred_list); gt_set = set(gt_list)
        for topic in ALLOWED_TOPICS:
            total_bits += 1
            if (topic in pred_set) == (topic in gt_set):
                correct_bits += 1
    topics_bit_acc = (correct_bits / total_bits) if total_bits else float("nan")

    # Report
    print("\n=== Analysis Report ===")
    print(f"R^2  redundancy         : {r2_redundancy:.3f}")
    print(f"R^2  focus              : {r2_focus:.3f}")
    print(f"R^2  importance         : {r2_importance:.3f}")
    print(f"R^2  expertise          : {r2_expertise:.3f}")
    print(f"R^2  triggered_sentiment: {r2_trigsent:.3f}")
    print(f"Agenda accuracy         : {agenda_acc:.3f}  (n={total_agenda})")
    print(f"Topics bitwise accuracy : {topics_bit_acc:.3f}  (bits={total_bits})")
    print("Note: entries not covered by a 4-entry window are skipped.")
    print("=======================\n")

if __name__ == "__main__":
    main()
