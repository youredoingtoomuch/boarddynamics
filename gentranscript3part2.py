#!/usr/bin/env python3
"""
Second pass: derive response_valence_triggered from a planned transcript.

INPUT
-----
A JSON file produced by the stage-1 planner, with structure like:

{
  "board": "...",
  "agenda_index": 0,
  "agenda_items": [...],
  "plan_entries": [
    {
      "index": 0,
      "speaker": "Farah Idris",
      "summary": "...",
      "agenda_item": "...",
      "recycle_index": null,
      "first_response_index": null,
      "first_response_valence": null,
      "second_response_index": null,
      "second_response_valence": null,
      "importance": "ignored",
      "expertise": "...",
      "focus": "...",
      "topics_discussed": [...],
      "redundancy": "..."
    },
    ...
  ]
}

This script:
- Reads plan_entries (with importance already set).
- Treats each reference via recycle_index / first_response_index / second_response_index
  as an "engagement" with the referenced passage.
- Uses the engagement valences to compute response_valence_triggered ONLY.

RULES
-----
VALENCE (response_valence_triggered):
- For each passage, look at all engagements targeting it.
- Recycle counts as NEUTRAL.
- For response engagements, use first_response_valence / second_response_valence.
- Interpret valence strings:
    • "positive" → positive
    • "negative" → negative
    • "neutral" or null/other → neutral

  Then:
    • If no engagements, or all engagements neutral → "neutral"
    • If all engagements are positive or neutral → "popular"
    • If all engagements are negative or neutral → "unpopular"
    • If at least one positive AND at least one negative → "mixed_response"

Constraints with importance:
- importance is taken as given and NEVER modified.
- If importance == "ignored", response_valence_triggered is forced to "neutral"
  even if engagements exist (by definition, ignored implies neutral net valence).
- Non-neutral valence ("popular", "unpopular", "mixed_response") must NOT be combined
  with importance="ignored" (we enforce this by overriding to "neutral").

OUTPUT
------
Writes a new JSON file with the same top-level keys, but each plan entry extended with:
  "response_valence_triggered": "neutral" | "popular" | "unpopular" | "mixed_response"

By default, output filename = input filename with suffix ".with_v.json" added
(e.g., "board_3_a0_20251118.planned.json" → "board_3_a0_20251118.planned.json.with_v.json").
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_plan(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "plan_entries" not in data or not isinstance(data["plan_entries"], list):
        raise ValueError(f"{path} does not contain 'plan_entries' as a list.")
    return data


def _norm_valence(v: Optional[str]) -> str:
    """
    Normalize a raw valence string from the plan into
    one of: 'positive', 'negative', 'neutral'.
    """
    if v is None:
        return "neutral"
    v_str = str(v).strip().lower()
    if v_str in {"positive", "pos", "plus"}:
        return "positive"
    if v_str in {"negative", "neg", "minus"}:
        return "negative"
    if v_str in {"neutral", "neu"}:
        return "neutral"
    # Unknown/unexpected → treat as neutral to be safe
    return "neutral"


def compute_engagements(plan_entries: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """
    Build engagement stats for each index.

    Returns a dict:
        index -> {
            "vals": List[str]  # each in {"positive","negative","neutral"}
        }
    """
    stats: Dict[int, Dict[str, Any]] = {}

    def _ensure(idx: int) -> Dict[str, Any]:
        if idx not in stats:
            stats[idx] = {"vals": []}
        return stats[idx]

    # Map of valid indices present in plan (in case of stray references)
    valid_indices = {e.get("index") for e in plan_entries if isinstance(e.get("index"), int)}

    for entry in plan_entries:
        # Engagement via recycle_index (always neutral)
        rec_idx = entry.get("recycle_index")
        if isinstance(rec_idx, int) and rec_idx in valid_indices:
            st = _ensure(rec_idx)
            st["vals"].append("neutral")

        # Engagement via first_response_index
        fst_idx = entry.get("first_response_index")
        if isinstance(fst_idx, int) and fst_idx in valid_indices:
            st = _ensure(fst_idx)
            st["vals"].append(_norm_valence(entry.get("first_response_valence")))

        # Engagement via second_response_index
        snd_idx = entry.get("second_response_index")
        if isinstance(snd_idx, int) and snd_idx in valid_indices:
            st = _ensure(snd_idx)
            st["vals"].append(_norm_valence(entry.get("second_response_valence")))

    return stats


def derive_valence_triggered(vals: List[str]) -> str:
    """
    vals: list of 'positive'/'negative'/'neutral' for all engagements.

    - neutral if no engagements OR all neutral
    - popular if all positive or neutral (and at least one positive or neutral)
    - unpopular if all negative or neutral (and at least one negative or neutral)
    - mixed_response if at least one positive and at least one negative
    """
    if not vals:
        return "neutral"

    positives = any(v == "positive" for v in vals)
    negatives = any(v == "negative" for v in vals)
    neutrals_only = all(v == "neutral" for v in vals)

    if neutrals_only:
        return "neutral"

    if positives and negatives:
        return "mixed_response"

    if positives and not negatives:
        return "popular"

    if negatives and not positives:
        return "unpopular"

    # Fallback; this should be unreachable
    return "neutral"


def annotate_file(input_path: Path, output_path: Path) -> None:
    data = load_plan(input_path)
    entries: List[Dict[str, Any]] = data["plan_entries"]

    engagements = compute_engagements(entries)

    for e in entries:
        idx = e.get("index")
        if not isinstance(idx, int):
            # If no valid index, default to neutral and DO NOT touch importance
            e["response_valence_triggered"] = "neutral"
            continue

        st = engagements.get(idx, {"vals": []})
        vals = st["vals"]

        valence = derive_valence_triggered(vals)

        # Enforce consistency with given importance:
        # importance="ignored" must have neutral valence.
        importance = str(e.get("importance") or "").strip().lower()
        if importance == "ignored":
            valence = "neutral"

        e["response_valence_triggered"] = valence

    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"✅ Annotated {input_path} → {output_path}")


def main():
    ap = argparse.ArgumentParser(
        description="Second pass: derive response_valence_triggered from a planned transcript."
    )
    ap.add_argument(
        "input",
        type=Path,
        help="Input JSON file produced by the planner (must contain 'plan_entries').",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON file. Defaults to <input>.with_v.json",
    )

    args = ap.parse_args()
    input_path: Path = args.input

    if not input_path.is_file():
        raise SystemExit(f"Input path {input_path} is not a file.")

    if args.output is not None:
        out_path = args.output
    else:
        out_path = input_path.with_suffix(input_path.suffix + ".with_v.json")

    annotate_file(input_path, out_path)


if __name__ == "__main__":
    main()
