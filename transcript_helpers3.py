#!/usr/bin/env python3
"""
transcript_helpers.py

Stable utilities for the transcript generator.

Responsibilities:
- Agenda/navigation helpers
- Dynamic cue construction
- JSON schema builder (for Structured Outputs)
- OpenAI Responses API wrapper (including 400 retry without schema)
- Structured error logging to JSONL with redacted secrets
- Message/item construction for the Responses API
"""

from __future__ import annotations

import json
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


# -------------------- Constants & paths --------------------

ERROR_LOG_PATH = Path("api_errors.log.jsonl")


# -------------------- Small utilities --------------------

def sanitize_headers(h: Dict[str, str]) -> Dict[str, str]:
    """Return a copy of headers with credential values redacted."""
    h2 = dict(h)
    if "Authorization" in h2:
        h2["Authorization"] = "Bearer ***REDACTED***"
    if "api-key" in h2:
        h2["api-key"] = "***REDACTED***"
    return h2


def _safe_excerpt(s: Optional[str], max_len: int = 1000) -> Optional[str]:
    if s is None:
        return None
    if len(s) <= max_len:
        return s
    return s[:max_len] + f"... [truncated {len(s) - max_len} chars]"


def log_api_error(info: Dict[str, Any]) -> None:
    """Append error details to api_errors.log.jsonl."""
    try:
        ERROR_LOG_PATH.parent.mkdir(exist_ok=True, parents=True)
        with ERROR_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(info, ensure_ascii=False) + "\n")
    except Exception:
        # Logging should never crash the run
        pass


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


def _passage_preview(entry: Dict[str, Any], words: int = 10) -> Optional[str]:
    content = (entry or {}).get("content", "")
    if not content:
        return None
    toks = content.strip().split()
    return " ".join(toks[:words]) if toks else None


def _last_k_all_nonneg_valence(transcript: List[Dict[str, Any]], k: int = 5) -> bool:
    """Return True iff the last k entries exist AND each has response_valence_triggered >= 0."""
    if len(transcript) < k:
        return False
    tail = transcript[-k:]
    for e in tail:
        v = e.get("response_valence_triggered")
        if v is None or v < 0:
            return False
    return True


def _last_k_all_negative_valence(transcript: List[Dict[str, Any]], k: int = 2) -> bool:
    """Return True iff the last k entries exist AND each has response_valence_triggered < 0."""
    if len(transcript) < k:
        return False
    tail = transcript[-k:]
    for e in tail:
        v = e.get("response_valence_triggered")
        if v is None or v >= 0:
            return False
    return True


# -------------------- Dynamic guidance --------------------

def build_dynamic_cues(transcript: List[Dict[str, Any]]) -> List[str]:
    """Light-weight, stable heuristics to nudge the next line of dialog."""
    cues: List[str] = []
    if not transcript:
        return cues

    # Nudge to engage with previously important passages
    seen_importance: set[int] = set()
    for lookback, threshold in [(1, 5), (2, 7), (3, 9)]:
        if len(transcript) < lookback:
            continue
        e = transcript[-lookback]
        imp = e.get("importance")
        if imp is None or imp < threshold:
            continue
        eid = id(e)
        if eid in seen_importance:
            continue
        seen_importance.add(eid)
        prev = _passage_preview(e)
        if prev:
            cues.append(
                f'The passage beginning with "{prev}" was high importance, so this response may engage with it.'
            )

    # Nudge based on prior predicted reactions (response_valence_triggered)
    recent = transcript[-2:]
    valence_negative_present = False
    for e in reversed(recent):
        val = e.get("response_valence_triggered")
        if val is None:
            continue
        if val < 0:
            valence_negative_present = True
        prev = _passage_preview(e)
        if not prev:
            continue
        if val >= 3:
            cues.append(
                f'The passage beginning with "{prev}" was well liked, so this response may endorse or applaud it.'
            )
        elif val <= -3:
            cues.append(
                f'The passage beginning with "{prev}" was disliked, so this response may criticize or challenge it.'
            )

    if recent and not valence_negative_present:
        cues.append("This response can't criticize or strongly challenge a previous speaker.")

    return cues


def dynamic_instructions(
    batch_entries: List[Dict[str, Any]],
    all_entries: List[Dict[str, Any]],
    agenda_items: List[str],
    batch_size: int,
) -> str:
    """
    Guidance for the semantic planning stage (Stage 1).

    We:
      - Remind the model that structural fields are fixed.
      - Highlight which indices are in the current batch.
      - Nudge toward coherent, realistic board-level comments.
    """
    lines: List[str] = []

    indices_in_batch = [e.get("index") for e in batch_entries if isinstance(e.get("index"), int)]
    indices_in_batch_str = ", ".join(str(i) for i in indices_in_batch)

    lines.append(
        f"You are now filling in semantic fields for {batch_size} template entries. "
        f"The indices in this batch are: [{indices_in_batch_str}]."
    )

    if agenda_items:
        lines.append(
            "Agenda items for this meeting (in order) are:\n"
            + "\n".join(f"- {a}" for a in agenda_items)
        )

    lines.append(
        "For each entry in this batch:\n"
        "- DO NOT change index, speaker, agenda_item, recycle_index, "
        "first_response_index, second_response_index, or importance.\n"
        "- Provide a summary that clearly describes the substance of the comment and how "
        "it fits into the ongoing discussion at board level (no full dialogue).\n"
        "- Choose topics_discussed as a subset of the allowed topics only when genuinely relevant.\n"
        "- Use redundancy to indicate whether the comment is introducing new content "
        "('topic_novel') or largely repeating / extending prior points ('incremental' or 'redundant'). "
        "If recycle_index is non-null, redundancy MUST be 'incremental' or 'redundant'.\n"
        "- Use expertise and focus to reflect how incisive and on-topic the comment is.\n"
        "- If first_response_index is null, first_response_valence MUST be null; otherwise it must be "
        "one of 'positive', 'neutral', or 'negative'. The same applies for second_response_index / "
        "second_response_valence.\n"
    )

    lines.append(
        "Maintain realism: mix fresh contributions, supportive comments, probing questions, "
        "and occasional pushback. Keep the board's mandate, risk appetite, and governance "
        "responsibilities in mind when deciding what is said"
    )

    return "\n".join(lines)


# -------------------- Items & schema builders --------------------

def to_item(role: str, text: str) -> Dict[str, Any]:
    # Responses API expects 'content' with 'input_text' for inputs, not 'text'
    return {"role": role, "content": [{"type": "input_text", "text": text}]}


def build_items(
    *,
    template_entries: List[Dict[str, Any]],
    all_entries: List[Dict[str, Any]],
    agenda_items: List[str],
    system_rules: str,
    final_fixed_json_instructions: str,
    batch_size: int,
) -> List[Dict[str, Any]]:
    """
    Construct the 'input' items for the Responses API for the SEMANTIC planning stage.

    We pass:
    - system_rules describing the semantic planning task and schema.
    - Agenda items as context.
    - The full template (all_entries) as context.
    - The specific batch of template entries to fill (template_entries).
    - A fixed JSON instruction, with N replaced by batch_size.
    - Dynamic instructions tailored to this batch.
    """
    fixed_instr = final_fixed_json_instructions.replace("N", str(batch_size))

    return [
        to_item("system", system_rules),
        to_item(
            "user",
            "Agenda items for this meeting (for context):\n"
            + json.dumps(agenda_items, indent=2),
        ),
        to_item(
            "user",
            "Full planning template so far (all entries; do NOT change these fixed fields):\n"
            + json.dumps(all_entries, indent=2),
        ),
        to_item(
            "user",
            "The following are the template entries you MUST fill in for this batch. "
            "For each of these entries, index, speaker, agenda_item, recycle_index, "
            "first_response_index, second_response_index, and importance are fixed and must not change:\n"
            + json.dumps(template_entries, indent=2),
        ),
        to_item("user", fixed_instr),
        to_item(
            "user",
            dynamic_instructions(
                batch_entries=template_entries,
                all_entries=all_entries,
                agenda_items=agenda_items,
                batch_size=batch_size,
            ),
        ),
    ]


def build_text_format(batch_size: int, allowed_topics: List[str]) -> Dict[str, Any]:
    """
    JSON schema for the semantic planning output.

    Each object in 'entries' must have:
      - index (int)
      - summary (str)
      - expertise (one of: 'mistake','vague','reasonable','incisive','domain_expert')
      - focus (one of: 'on_topic','sidetracked','tangent','callback')
      - topics_discussed (array of 0–3 allowed topic labels)
      - redundancy (one of: 'topic_novel','perspective_novel','incremental','redundant')
      - first_response_valence (str|null: 'positive','neutral','negative', or None)
      - second_response_valence (str|null: 'positive','neutral','negative', or None)
    """
    return {
        "type": "json_schema",
        "name": "planning_entries_object",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "entries": {
                    "type": "array",
                    "minItems": batch_size,
                    "maxItems": batch_size,
                    "items": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer"},
                            "summary": {"type": "string"},
                            "expertise": {
                                "type": "string",
                                "enum": [
                                    "mistake",
                                    "vague",
                                    "reasonable",
                                    "incisive",
                                    "domain_expert",
                                ],
                            },
                            "focus": {
                                "type": "string",
                                "enum": [
                                    "on_topic",
                                    "sidetracked",
                                    "tangent",
                                    "callback",
                                ],
                            },
                            "topics_discussed": {
                                "type": "array",
                                "minItems": 0,
                                "maxItems": 3,
                                "items": {
                                    "type": "string",
                                    "enum": allowed_topics,
                                },
                            },
                            "redundancy": {
                                "type": "string",
                                "enum": [
                                    "topic_novel",
                                    "perspective_novel",
                                    "incremental",
                                    "redundant",
                                ],
                            },
                            "first_response_valence": {
                                "type": ["string", "null"],
                                "enum": ["positive", "neutral", "negative", None],
                            },
                            "second_response_valence": {
                                "type": ["string", "null"],
                                "enum": ["positive", "neutral", "negative", None],
                            },
                        },
                        "required": [
                            "index",
                            "summary",
                            "expertise",
                            "focus",
                            "topics_discussed",
                            "redundancy",
                            "first_response_valence",
                            "second_response_valence",
                        ],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["entries"],
            "additionalProperties": False,
        },
    }



def _extract_parsed_or_text(resp_json: Dict[str, Any]) -> Dict[str, Any] | str:
    """
    For Responses API + Structured Outputs:
    - Prefer pre-parsed objects found under 'parsed' (either on the message or on a content item).
    - Else fall back to concatenated 'output_text'.
    Returns either a dict (parsed) or a string (text).
    """
    out_list = resp_json.get("output", [])
    for out in out_list:
        # Some variants attach a parsed object at the message level
        if isinstance(out, dict) and out.get("parsed") is not None:
            return out["parsed"]
        # Most commonly it's in content items
        for c in out.get("content", []):
            if isinstance(c, dict):
                if c.get("parsed") is not None:
                    return c["parsed"]
                if c.get("type") == "output_text" and "text" in c:
                    # keep as string, caller may json.loads()
                    return c["text"]
    # Nothing found
    return ""


# -------------------- Responses API helpers --------------------

def _extract_text_from_responses_api(resp_json: Dict[str, Any]) -> str:
    """
    Collate output_text chunks from the Responses API JSON.
    Expected shape:
      {
        "output": [
          {
            "type": "message",
            "content": [
              {"type": "output_text", "text": "..."}
            ]
          },
          ...
        ]
      }
    """
    chunks: List[str] = []
    for out in resp_json.get("output", []):
        if out.get("type") == "message":
            for c in out.get("content", []):
                if c.get("type") == "output_text":
                    chunks.append(c.get("text", ""))
    return "".join(chunks).strip()


def call_openai_responses(
    *,
    items: List[Dict[str, Any]],
    model: str,
    api_key: str,
    max_output_tokens: int,
    strict_json: bool,
    batch_size: int,
    allowed_topics: List[str],
    use_reasoning_medium: bool,
    request_timeout: int,
    print_full_payload: bool,
    api_url: str = "https://api.openai.com/v1/responses",
    context_id: Optional[str] = None,  # optional tag from outer loop (e.g., "boardA_agenda0")
) -> List[Dict[str, Any]]:
    """
    Robust OpenAI Responses API call with detailed error reporting and logging.
    - Prints the payload with redacted credentials if requested.
    - Retries once without response_format on HTTP 400 (schema rejection).
    - Logs all 4xx/5xx and parsing issues to api_errors.log.jsonl.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload: Dict[str, Any] = {
        "model": model,
        "input": items,
        "max_output_tokens": max_output_tokens,
    }
    if use_reasoning_medium:
        payload["reasoning"] = {"effort": "medium"}
    if strict_json:
        # 👇 This is the new place for Structured Outputs on Responses API
        payload["text"] = {"format": build_text_format(batch_size, allowed_topics)}

    if print_full_payload:
        print("\n--- API PAYLOAD ---")
        print(json.dumps({"url": api_url, "headers": sanitize_headers(headers), "json": payload}, indent=2))
        print("--- END PAYLOAD ---\n")

    # Keep an excerpt of the payload for error logs (without secrets)
    payload_excerpt = _safe_excerpt(json.dumps(payload, ensure_ascii=False), max_len=2000)

    try:
        r = requests.post(api_url, headers=headers, json=payload, timeout=request_timeout)

        # Retry without schema if provider rejects response_format (400)
        if r.status_code == 400 and strict_json:
            log_api_error({
                "time": datetime.utcnow().isoformat() + "Z",
                "context": context_id,
                "status": 400,
                "phase": "initial",
                "message": "400 with text.format — retrying without schema",
                "response_text": _safe_excerpt(r.text),
                "payload_excerpt": payload_excerpt,
                "model": model,
                "url": api_url,
            })
            # remove schema
            if "text" in payload and isinstance(payload["text"], dict):
                payload["text"].pop("format", None)
                if not payload["text"]:
                    payload.pop("text")
            if print_full_payload:
                print("\n--- RETRY WITHOUT SCHEMA ---")
                print(json.dumps({"url": api_url, "headers": sanitize_headers(headers), "json": payload}, indent=2))
                print("--- END RETRY ---\n")
            r = requests.post(api_url, headers=headers, json=payload, timeout=request_timeout)

        # Raise for non-2xx
        try:
            r.raise_for_status()
        except requests.exceptions.HTTPError as http_err:
            # Log full HTTP errors with body
            log_api_error({
                "time": datetime.utcnow().isoformat() + "Z",
                "context": context_id,
                "type": "HTTPError",
                "status": r.status_code,
                "error": str(http_err),
                "response_text": _safe_excerpt(getattr(r, "text", None)),
                "payload_excerpt": payload_excerpt,
                "model": model,
                "url": api_url,
                "traceback": traceback.format_exc(),
            })
            raise

        # Success path
        data = r.json()
        content = _extract_text_from_responses_api(data)

        # Handle markdown fences if any provider wraps JSON in ``` blocks
        if content.startswith("```"):
            content = content.strip("`")
            parts = content.split("\n", 1)
            content = parts[1] if len(parts) > 1 else content

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as e:
            # Bad JSON from model
            log_api_error({
                "time": datetime.utcnow().isoformat() + "Z",
                "context": context_id,
                "type": "JSONDecodeError",
                "error": str(e),
                "response_excerpt": _safe_excerpt(content, 800),
                "payload_excerpt": payload_excerpt,
                "model": model,
                "url": api_url,
                "traceback": traceback.format_exc(),
            })
            raise

        return parsed.get("entries", parsed) if isinstance(parsed, dict) else parsed

    except requests.exceptions.RequestException as e:
        # Network or HTTP layer (already logged HTTPError above, but keep a catch-all)
        info = {
            "time": datetime.utcnow().isoformat() + "Z",
            "context": context_id,
            "type": "RequestException",
            "status": getattr(getattr(e, "response", None), "status_code", None),
            "error": str(e),
            "response_text": _safe_excerpt(getattr(getattr(e, "response", None), "text", None)),
            "payload_excerpt": payload_excerpt,
            "model": model,
            "url": api_url,
            "traceback": traceback.format_exc(),
        }
        log_api_error(info)
        raise

    except Exception as e:
        # Catch-all fallback
        info = {
            "time": datetime.utcnow().isoformat() + "Z",
            "context": context_id,
            "type": type(e).__name__,
            "error": str(e),
            "payload_excerpt": payload_excerpt,
            "model": model,
            "url": api_url,
            "traceback": traceback.format_exc(),
        }
        log_api_error(info)
        raise
