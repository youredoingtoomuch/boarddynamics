#!/usr/bin/env python3
"""
Stage 1 planner: refine a structural template into a semantic plan using the LLM.

INPUT
-----
A JSON file produced by the template generator, e.g.:

{
  "board": "...",
  "agenda_index": 0,
  "agenda_items": [...],
  "plan_entries": [
    {
      "index": 0,
      "speaker": "Farah Idris",
      "agenda_item": "Quarterly financial performance and efficiency ratio analysis",
      "recycle_index": null,
      "first_response_index": null,
      "second_response_index": null,
      "importance": "ignored"
    },
    ...
  ]
}

This script:
- Takes index, speaker, agenda_item, recycle_index, first_response_index,
  second_response_index, and importance as GIVEN (fixed).
- Asks the model to generate:
    • summary
    • expertise
    • focus
    • topics_discussed
    • redundancy
    • first_response_valence (only if first_response_index is non-null)
    • second_response_valence (only if second_response_index is non-null)

CONSTRAINTS
-----------
- The model MUST NOT change: index, speaker, agenda_item, recycle_index,
  first_response_index, second_response_index, importance.
- If recycle_index is not null, redundancy MUST be "redundant" or "incremental".
- If first_response_index is null, first_response_valence MUST be null.
- If second_response_index is null, second_response_valence MUST be null.

OUTPUT
------
Same top-level structure as the template, but each plan entry extended with
the generated fields. By default we write to <input>.planned.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from transcript_helpers3 import (
    build_items,
    call_openai_responses,
)

# ---------- CONFIG ----------

BATCH_SIZE = int(os.getenv("BATCH_SIZE", "4"))  # plan N comments at a time

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-5-mini")
MAX_OUTPUT_TOKENS = int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "5900"))
REQUEST_TIMEOUT = int(os.getenv("OPENAI_REQUEST_TIMEOUT", "120"))

USE_REAL_API = True
STRICT_JSON_ENFORCEMENT = True
USE_REASONING_MEDIUM = True
PRINT_FULL_API_CALL = True

OPENAI_API_URL = "https://api.openai.com/v1/responses"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Randomization controls
SEED_ENV = os.getenv("SEED")

ALLOWED_TOPICS = [
    "AI and Digital Transformation",
    "Risk Management",
    "Regulatory Compliance",
    "Sustainability and ESG",
    "Talent and Culture",
]

SYSTEM_RULES = (
    "You are planning a realistic transcript of a bank’s board meeting, but at this stage "
    "you are ONLY producing a high-level plan of the conversation – not full wording.\n\n"
    "You are given a fixed template of planned comments. For EACH entry in the batch, these fields "
    "are ALREADY DECIDED and MUST NOT change:\n"
    "- index (integer)\n"
    "- speaker (string)\n"
    "- agenda_item (string)\n"
    "- recycle_index (integer or null)\n"
    "- first_response_index (integer or null)\n"
    "- second_response_index (integer or null)\n"
    "- importance (\"ignored\", \"medium\", or \"high\")\n\n"
    "Your job is to fill in ONLY the semantic labels and description:\n"
    "- summary (string)\n"
    "- expertise (one of: 'mistake', 'vague', 'reasonable', 'incisive', 'domain_expert')\n"
    "- focus (one of: 'on_topic', 'sidetracked', 'tangent', 'callback')\n"
    "- topics_discussed (list of 0–3 allowed topics)\n"
    "- redundancy (one of: 'topic_novel', 'perspective_novel', 'incremental', 'redundant')\n"
    "- first_response_valence (null, or 'positive'/'neutral'/'negative')\n"
    "- second_response_valence (null, or 'positive'/'neutral'/'negative')\n\n"
    "Label frameworks:\n"
    "• REDUNDANCY:\n"
    "  - 'topic_novel': introduces a genuinely new substantive topic for this agenda item.\n"
    "  - 'perspective_novel': same topic, but clearly new angle/analysis/example/metric.\n"
    "  - 'incremental': small nuance or minor extension of what has been said.\n"
    "  - 'redundant': essentially no new information; pure agreement or restatement.\n"
    "  Dominance: topic_novel > perspective_novel > incremental > redundant.\n"
    "  If recycle_index is NOT null, redundancy MUST be 'incremental' or 'redundant'.\n\n"
    "• FOCUS:\n"
    "  - 'on_topic': directly advances the current agenda item.\n"
    "  - 'sidetracked': still connected, but lost in procedural detail or minor weeds.\n"
    "  - 'tangent': digression far from the current agenda item (war stories, pet topics).\n"
    "  - 'callback': returns to a previously concluded agenda item or earlier resolved point.\n\n"
    " - off topic labels are often ignored, so if a passage is ignored, an off topic label may be appropriate. "
    "• IMPORTANCE (given, not predicted here):\n"
    "  - 'ignored': never meaningfully picked up later.\n"
    "  - 'medium': some brief engagement, but not central.\n"
    "  - 'high': becomes a focal driver with multiple later references or debate.\n\n"
    "• EXPERTISE:\n"
    "  - 'mistake': clearly wrong or misleading facts/logic.\n"
    "  - 'vague': buzzwordy, generic, shallow but not obviously wrong.\n"
    "  - 'reasonable': basically correct but surface-level.\n"
    "  - 'incisive': clearly correct, well-structured, insightful analysis.\n"
    "  - 'domain_expert': incisive AND uses specialized technical/regulatory knowledge well.\n"
    "  Dominance: if both vague and wrong → 'mistake'; if both incisive and specialized → 'domain_expert'.\n\n"

    "topics_discussed:\n"
    "- Must be a list of 0–3 topics, each exactly one of:\n"
    "  'AI and Digital Transformation', 'Risk Management', 'Regulatory Compliance', "
    "'Sustainability and ESG', 'Talent and Culture'.\n"
    "- Use [] only if none of these genuinely apply.\n\n"
    "Response valence labels:\n"
    "- If first_response_index is null → first_response_valence MUST be null.\n"
    "- If first_response_index is not null → first_response_valence MUST be 'positive', 'neutral', or 'negative'.\n"
    "- If second_response_index is null → second_response_valence MUST be null.\n"
    "- If second_response_index is not null → second_response_valence MUST be 'positive', 'neutral', or 'negative'.\n\n"
    "- if the entry for a response_index is off topic (callback, sidetracked, or tangent) or highly redundant, a negative response valence may be appropriate."
    "- recycled content in the summary must have an effectively neutral valence--paraphrased or recycled without challenging or supporting the original speaker--unless the recycled index is also a response index, in which case the response valence determined the reaction. Carefully integrate each response/recycle and its valence into the summary, making sure the summary clearly illustrates the valence, if any."
    "Personas vs labels:\n"
    "- Personas guide style, but labels are ground truth. If a persona is usually insightful but the "
    "  combination here implies 'mistake' or 'tangent', the planned content must fit the labels.\n\n"
    "Return structure (strict for each batch):\n"
    "{ \"entries\": [ exactly N JSON objects with fields: "
    "index, summary, expertise, focus, topics_discussed, redundancy, "
    "first_response_valence, second_response_valence ] }\n"
)

FINAL_FIXED_JSON_INSTRUCTIONS = (
    "Return ONLY a JSON object with an 'entries' key containing exactly N objects, where N is the requested batch size. "
    "Each object must have the fields: "
    "index, summary, expertise, focus, topics_discussed, redundancy, "
    "first_response_valence, second_response_valence. Frequently include negative valence responses."
    "Do NOT modify index values. "
    "redundancy MUST be one of: 'topic_novel', 'perspective_novel', 'incremental', 'redundant'. "
    "If recycle_index for an entry is not null, its redundancy MUST be 'redundant' or 'incremental'. "
    "focus SHOULD be one of: 'on_topic', 'sidetracked', 'tangent', 'callback'. Add off topic labels when plausible. "
    "expertise SHOULD be one of: 'mistake', 'vague', 'reasonable', 'incisive', 'domain_expert'. "
    "If first_response_index for an entry is null, its first_response_valence MUST be null. "
    "If second_response_index for an entry is null, its second_response_valence MUST be null. "
    "No preamble, no code fences, no commentary."
)


def _ensure_api_key():
    if USE_REAL_API and not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY env var is required when USE_REAL_API=True.")


def _rng_from_env() -> random.Random:
    rng = random.Random()
    if SEED_ENV is not None:
        try:
            rng.seed(int(SEED_ENV))
        except ValueError:
            rng.seed(SEED_ENV)
    return rng


# ---------- core logic ----------

def _load_template(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "plan_entries" not in data or not isinstance(data["plan_entries"], list):
        raise ValueError(f"{path} does not contain 'plan_entries' as a list.")
    return data


def _merge_batch_output(
    entries: List[Dict[str, Any]],
    batch_output: List[Dict[str, Any]],
) -> None:
    """
    Merge the LLM batch output back into the master entries list.

    We locate entries by index and then assign the generated fields, enforcing
    post-hoc constraints (recycle_index -> redundancy, response valence consistency).
    """
    # Create index -> entry mapping
    by_index: Dict[int, Dict[str, Any]] = {}
    for e in entries:
        idx = e.get("index")
        if isinstance(idx, int):
            by_index[idx] = e

    for o in batch_output:
        idx = o.get("index")
        if not isinstance(idx, int):
            continue
        if idx not in by_index:
            continue

        target = by_index[idx]

        # Assign generated fields
        target["summary"] = o.get("summary")
        target["expertise"] = o.get("expertise")
        target["focus"] = o.get("focus")
        target["topics_discussed"] = o.get("topics_discussed", [])
        target["redundancy"] = o.get("redundancy")
        target["first_response_valence"] = o.get("first_response_valence")
        target["second_response_valence"] = o.get("second_response_valence")

    # Post-processing constraints
    for e in entries:
        # Ensure topics_discussed is a list
        if not isinstance(e.get("topics_discussed"), list):
            e["topics_discussed"] = []

        # If recycle_index is not null, enforce redundancy in {'redundant', 'incremental'}
        if e.get("recycle_index") is not None:
            red = str(e.get("redundancy") or "").strip().lower()
            if red not in {"redundant", "incremental"}:
                e["redundancy"] = "redundant"

        # If first_response_index is null, force first_response_valence = None
        if e.get("first_response_index") is None:
            e["first_response_valence"] = None
        else:
            v = e.get("first_response_valence")
            if v is not None:
                v_str = str(v).strip().lower()
                if v_str not in {"positive", "neutral", "negative"}:
                    e["first_response_valence"] = "neutral"

        # If second_response_index is null, force second_response_valence = None
        if e.get("second_response_index") is None:
            e["second_response_valence"] = None
        else:
            v = e.get("second_response_valence")
            if v is not None:
                v_str = str(v).strip().lower()
                if v_str not in {"positive", "neutral", "negative"}:
                    e["second_response_valence"] = "neutral"

        # Enforce focus="callback" if referencing something far back (> 8 steps)
        curr_idx = e.get("index")
        if isinstance(curr_idx, int):
            rec_idx = e.get("recycle_index")
            fst_idx = e.get("first_response_index")
            
            is_far_recycle = isinstance(rec_idx, int) and rec_idx < curr_idx - 8
            is_far_response = isinstance(fst_idx, int) and fst_idx < curr_idx - 8
            
            if is_far_recycle or is_far_response:
                e["focus"] = "callback"

        # If recycle_index matches a response index, force that response valence to positive
        rec_idx = e.get("recycle_index")
        if isinstance(rec_idx, int):
            if e.get("first_response_index") == rec_idx:
                e["first_response_valence"] = "positive"
            if e.get("second_response_index") == rec_idx:
                e["second_response_valence"] = "positive"


def run_planner_on_template(
    template_path: Path,
    output_path: Optional[Path] = None,
) -> Path:
    _ensure_api_key()

    print(f"📄 Loading template {template_path} ...")
    data = _load_template(template_path)

    plan_entries: List[Dict[str, Any]] = data["plan_entries"]
    board = data.get("board")
    agenda_index = data.get("agenda_index")
    agenda_items = data.get("agenda_items", [])

    print(
        f"✔ Loaded template for board={board}, agenda_index={agenda_index} with "
        f"{len(plan_entries)} entries."
    )

    # We will process in order of index
    plan_entries.sort(key=lambda e: e.get("index", 0))

    _rng_from_env()  # currently unused, but kept for future stochastic tweaks

    idx = 0
    total = len(plan_entries)

    while idx < total:
        batch_entries = plan_entries[idx : idx + BATCH_SIZE]
        effective_batch = len(batch_entries)
        print(
            f"▶ Requesting semantic plan for entries {idx}–{idx + effective_batch - 1} "
            f"({effective_batch} entries)..."
        )

        if USE_REAL_API:
            items = build_items(
                template_entries=batch_entries,
                all_entries=plan_entries,
                agenda_items=agenda_items,
                system_rules=SYSTEM_RULES,
                final_fixed_json_instructions=FINAL_FIXED_JSON_INSTRUCTIONS,
                batch_size=effective_batch,
            )

            batch_out = call_openai_responses(
                items=items,
                model=MODEL_NAME,
                api_key=OPENAI_API_KEY,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                strict_json=STRICT_JSON_ENFORCEMENT,
                batch_size=effective_batch,
                allowed_topics=ALLOWED_TOPICS,
                use_reasoning_medium=USE_REASONING_MEDIUM,
                request_timeout=REQUEST_TIMEOUT,
                print_full_payload=PRINT_FULL_API_CALL,
                api_url=OPENAI_API_URL,
            )
        else:
            # Offline stub for quick testing
            batch_out = []
            for e in batch_entries:
                idx_val = e.get("index")
                batch_out.append(
                    {
                        "index": idx_val,
                        "summary": f"Dummy summary for entry {idx_val}.",
                        "expertise": "reasonable",
                        "focus": "on_topic",
                        "topics_discussed": [],
                        "redundancy": "topic_novel",
                        "first_response_valence": None,
                        "second_response_valence": None,
                    }
                )

        # Merge back
        _merge_batch_output(plan_entries, batch_out)

        idx += effective_batch
        print(f"  · Planned semantic fields for {idx}/{total} entries.")

    # --- Write final output ---
    if output_path is None:
        output_path = template_path.with_suffix(template_path.suffix + ".planned.json")

    ts = time.strftime("%Y%m%d-%H%M%S")
    data["generated_at"] = ts
    data["plan_version"] = "stage1_semantic"

    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"✅ Saved stage-1 plan {output_path}")

    return output_path


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(
        description="Stage 1 planner: fill semantic plan fields from a structural template."
    )
    ap.add_argument(
        "input",
        type=Path,
        help="Template JSON file produced by the template generator (must contain 'plan_entries').",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON file. Defaults to <input>.planned.json",
    )

    args = ap.parse_args()
    template_path: Path = args.input

    if not template_path.is_file():
        raise SystemExit(f"Input path {template_path} is not a file.")

    run_planner_on_template(template_path, args.output)


if __name__ == "__main__":
    main()
