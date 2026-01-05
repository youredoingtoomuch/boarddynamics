#!/usr/bin/env python3
"""
Step 3: Generate full 'content' text for each planned passage.

INPUT
-----
JSON file with structure like (after steps 1 & 2):
{
  "board": "board_1",
  "agenda_index": 0,
  "agenda_items": [...],
  "transcript": [ ... entries ... ]
}

This script:
- Uses the existing plan (indices, speakers, summaries, engagements, importance,
  response_valence_triggered) and your taxonomy/generation process
  to generate a full 'content' field for each passage.
- Does NOT change existing fields; it only adds/overwrites "content".

OUTPUT
------
Same file structure, but each plan entry has:
  "content": "<full board comment text>"

Environment:
- Requires OPENAI_API_KEY to be set.
- Optionally OPENAI_MODEL (default "gpt-5-nano") and OPENAI_MAX_OUTPUT_TOKENS.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


# ------------------- CONFIG -------------------

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_URL = os.getenv("OPENAI_API_URL", "https://api.openai.com/v1/responses")
MAX_OUTPUT_TOKENS = int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "4096"))
REQUEST_TIMEOUT = int(os.getenv("OPENAI_REQUEST_TIMEOUT", "120"))
USE_REASONING_MEDIUM = False  # Nano usually doesn't support reasoning or it's overkill
PRINT_FULL_PAYLOAD = False

# ------------------- DEFINITIONS -------------------

LABEL_DEFINITIONS = {
    "redundancy": {
        "topic_novel": "Introduces a genuinely new substantive topic content that has not been mentioned yet.",
        "perspective_novel": "Stays on an existing topic but adds a clearly new angle, analysis, trade-off, example, metric, or implication.",
        "incremental": "Makes only a small additional point or nuance. Builds slightly on others but does not reframe.",
        "redundant": "Adds no new information at all. Restates prior content or pure agreement."
    },
    "focus": {
        "on_topic": "The main thrust directly advances the current agenda item.",
        "sidetracked": "Still technically connected, but lost in procedural detail, over-specific weeds, or minor side issues.",
        "tangent": "A digression far from the current agenda item (e.g., war stories, unrelated pet topics).",
        "callback": "Returns to a previously concluded agenda item or earlier point that is no longer in focus."
    },
    "importance": {
        "ignored": "The remark is never meaningfully picked up later.",
        "medium": "The remark attracts some engagement (support, questions, or mild pushback), but is not central.",
        "high": "The remark is a key driver of the conversation. It becomes a focal point."
    },
    "expertise": {
        "mistake": "Clearly incorrect or misleading reasoning or facts (misreading ratios, confusing rules).",
        "vague": "Generic, fuzzy, or buzzword-heavy statements that do not show real analytical depth.",
        "reasonable": "Plausible and basically correct content, but surface-level.",
        "incisive": "Excellent, well-structured analysis that is clearly correct and insightful.",
        "domain_expert": "Draws on clearly specialized knowledge (regulations, models, ESG) and uses it correctly."
    },
    "response_valence_triggered": {
        "unpopular": "Triggers disagreement or pushback.",
        "mixed_response": "Produces ambivalent engagement (both positive and negative reactions).",
        "neutral": "Reactions are not clearly approving or disapproving (technical/informational).",
        "popular": "Triggers endorsement or positive extension."
    }
}

BASE_SYSTEM_PROMPT = """You are generating realistic board meeting dialogue for a Malaysian bank.
The board members and agenda are provided in the context.
Board comments should:
- Sound like conversational, extempore speech by senior professionals.
- Reflect the personas’ tendencies on average.
- MOST IMPORTANTLY: match the annotation labels exactly. If there is a conflict between persona and labels, the labels win.
"""

# ------------------- Utilities -------------------

def _ensure_api_key():
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY env var is required.")


def _to_item(role: str, text: str) -> Dict[str, Any]:
    return {"role": role, "content": [{"type": "input_text", "text": text}]}


def _extract_text_from_responses_api(resp_json: Dict[str, Any]) -> str:
    """Collate output_text chunks from the Responses API JSON."""
    chunks: List[str] = []
    for out in resp_json.get("output", []):
        if out.get("type") == "message":
            for c in out.get("content", []):
                if c.get("type") == "output_text":
                    chunks.append(c.get("text", ""))
    return "".join(chunks).strip()


def _build_single_entry_prompt(
    entry: Dict[str, Any],
    all_entries_map: Dict[int, Dict[str, Any]],
    board: str,
    agenda_items: List[str],
    agenda_index: int
) -> List[Dict[str, Any]]:
    
    # 1. Construct System/Context
    items = [_to_item("system", BASE_SYSTEM_PROMPT)]
    
    context_info = {
        "board": board,
        "agenda_index": agenda_index,
        "agenda_items": agenda_items
    }
    items.append(_to_item("user", f"CONTEXT:\n{json.dumps(context_info, indent=2)}"))

    # 2. Construct Label Definitions for THIS entry
    def_lines = ["ASSIGNED LABELS & DEFINITIONS (You MUST adhere to these):"]
    
    for key, def_map in LABEL_DEFINITIONS.items():
        val = entry.get(key)
        if val and val in def_map:
            def_lines.append(f"- {key.upper()}: '{val}'\n  Definition: {def_map[val]}")
        elif val:
            def_lines.append(f"- {key.upper()}: '{val}'")

    # 3. Construct Referenced Content
    ref_lines = ["REFERENCED CONTENT (Use this context to shape the response):"]
    has_refs = False

    rec_idx = entry.get("recycle_index")
    r1_idx = entry.get("first_response_index")
    r2_idx = entry.get("second_response_index")

    # Check for overlaps between recycle and responses
    recycle_matches_r1 = (isinstance(rec_idx, int) and isinstance(r1_idx, int) and rec_idx == r1_idx)
    recycle_matches_r2 = (isinstance(rec_idx, int) and isinstance(r2_idx, int) and rec_idx == r2_idx)

    # Recycle Block (only if no overlap)
    if isinstance(rec_idx, int) and rec_idx in all_entries_map:
        if not recycle_matches_r1 and not recycle_matches_r2:
            ref_entry = all_entries_map[rec_idx]
            ref_content = ref_entry.get("content", "[Content not generated yet]")
            ref_speaker = ref_entry.get("speaker", "Unknown")
            ref_lines.append(f"\n[RECYCLE] The speaker recycles this comment by {ref_speaker} (Index {rec_idx}):")
            ref_lines.append(f"\"{ref_content}\"")
            ref_lines.append("INSTRUCTION: The speaker paraphrases or recycles this comment without attribution (unless to self).")
            has_refs = True

    def _fmt_valence_instr(val_str):
        s = str(val_str).lower().strip()
        if "positive" in s: return "positively"
        if "negative" in s: return "negatively"
        if "neutral" in s: return "neutrally"
        return "with a mixed reaction"

    # First Response
    if isinstance(r1_idx, int) and r1_idx in all_entries_map:
        ref_entry = all_entries_map[r1_idx]
        ref_content = ref_entry.get("content", "[Content not generated yet]")
        ref_speaker = ref_entry.get("speaker", "Unknown")
        valence = entry.get("first_response_valence", "neutral")
        
        ref_lines.append(f"\n[RESPONSE 1] Responding to {ref_speaker} (Index {r1_idx}):")
        ref_lines.append(f"\"{ref_content}\"")
        
        if recycle_matches_r1:
            ref_lines.append(f"INSTRUCTION: The speaker must rehash and affirm {ref_speaker}'s point while offering no new substance.")
        else:
            adv = _fmt_valence_instr(valence)
            ref_lines.append(f"INSTRUCTION: The speaker must respond {adv} to {ref_speaker}'s point.")
        has_refs = True

    # Second Response
    if isinstance(r2_idx, int) and r2_idx in all_entries_map:
        ref_entry = all_entries_map[r2_idx]
        ref_content = ref_entry.get("content", "[Content not generated yet]")
        ref_speaker = ref_entry.get("speaker", "Unknown")
        valence = entry.get("second_response_valence", "neutral")
        
        ref_lines.append(f"\n[RESPONSE 2] Responding to {ref_speaker} (Index {r2_idx}):")
        ref_lines.append(f"\"{ref_content}\"")
        
        if recycle_matches_r2:
            ref_lines.append(f"INSTRUCTION: The speaker must rehash and affirm {ref_speaker}'s point while offering no new substance.")
        else:
            adv = _fmt_valence_instr(valence)
            ref_lines.append(f"INSTRUCTION: The speaker must respond {adv} to {ref_speaker}'s point.")
        has_refs = True

    if not has_refs:
        ref_lines.append("(No direct references to prior specific comments)")

    # 4. Main Instruction
    speaker = entry.get("speaker", "Unknown Speaker")
    summary = entry.get("summary", "")
    
    main_instruction = (
        f"CURRENT TASK:\n"
        f"Generate the dialogue for **{speaker}** (Index {entry.get('index')}).\n\n"
        f"SUMMARY OF INTENT: {summary}\n\n"
        + "\n".join(def_lines) + "\n\n"
        + "\n".join(ref_lines) + "\n\n"
        + "Ensure all the assigned labels are clearly satisfied by the passage, paying close attention to their definitions."
        "OUTPUT INSTRUCTION:\n"
        "Write ONLY the spoken text for this board member. Do not include the speaker name, quotes, or any JSON formatting. Just the raw text. Target 50-250 words."
    )

    items.append(_to_item("user", main_instruction))
    return items


def _call_openai_single_entry(
    items: List[Dict[str, Any]],
    model: str
) -> str:
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "input": items,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        # No "text": {"format": ...} for nano / no-schema mode
    }

    if PRINT_FULL_PAYLOAD:
        print("\n--- API PAYLOAD ---")
        print(json.dumps(payload, indent=2))
        print("--- END PAYLOAD ---\n")

    resp = requests.post(
        OPENAI_API_URL,
        headers=headers,
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    content = _extract_text_from_responses_api(data)
    
    # Cleanup quotes if the model adds them
    content = content.strip()
    if content.startswith('"') and content.endswith('"'):
        content = content[1:-1]
    
    return content


# ------------------- Core logic -------------------

def load_plan(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    # Support both 'plan_entries' (old) and 'transcript' (new) keys
    entries = data.get("transcript") or data.get("plan_entries")
    if not isinstance(entries, list):
        raise ValueError(f"{path} does not contain 'transcript' or 'plan_entries' list.")
    # Ensure we work with 'transcript' key going forward
    if "transcript" not in data:
        data["transcript"] = entries
        if "plan_entries" in data:
            del data["plan_entries"]
    return data


def generate_content_for_file(input_path: Path, output_path: Path, model: str) -> None:
    _ensure_api_key()

    data = load_plan(input_path)
    board = data.get("board", "Unknown Board")
    agenda_index = data.get("agenda_index", 0)
    agenda_items = data.get("agenda_items", [])
    entries: List[Dict[str, Any]] = data["transcript"]

    # Sort by index to ensure we process in order (crucial for references)
    entries.sort(key=lambda e: e.get("index") if isinstance(e.get("index"), int) else 10**9)

    # Map for quick lookup
    idx_to_entry: Dict[int, Dict[str, Any]] = {
        e.get("index"): e for e in entries if isinstance(e.get("index"), int)
    }

    print(f"Processing {len(entries)} entries with model {model}...")

    for i, entry in enumerate(entries):
        idx = entry.get("index")
        existing_content = entry.get("content")
        
        # Skip if already has substantial content
        if isinstance(existing_content, str) and len(existing_content.strip()) > 10:
            continue

        print(f"[{i+1}/{len(entries)}] Generating content for Index {idx} ({entry.get('speaker')})...")

        items = _build_single_entry_prompt(
            entry=entry,
            all_entries_map=idx_to_entry,
            board=board,
            agenda_items=agenda_items,
            agenda_index=agenda_index
        )

        try:
            content = _call_openai_single_entry(items, model)
            entry["content"] = content
            
            # Save periodically (every 5 entries) to avoid total loss on crash
            if i % 5 == 0:
                output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                
        except Exception as e:
            print(f"❌ Error generating index {idx}: {e}")
            # Continue to next entry? Or stop? 
            # For now, we continue, but the reference will be missing for future items.
            continue

    # Final Save
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"✅ Completed. Saved to {output_path}")


# ------------------- CLI -------------------

def main():
    ap = argparse.ArgumentParser(
        description="Step 3: Generate full 'content' text for each planned passage (Nano/No-Schema)."
    )
    ap.add_argument(
        "input",
        type=Path,
        help="Input JSON produced by steps 1–2.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON file (default: <input>.with_content.json).",
    )
    ap.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"OpenAI model name (default: {DEFAULT_MODEL})",
    )

    args = ap.parse_args()
    input_path: Path = args.input
    if not input_path.is_file():
        raise SystemExit(f"Input path {input_path} is not a file.")

    if args.output is not None:
        out_path = args.output
    else:
        out_path = input_path.with_suffix(input_path.suffix + ".with_content.json")

    generate_content_for_file(input_path, out_path, model=args.model)


if __name__ == "__main__":
    main()
