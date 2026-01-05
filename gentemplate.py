#!/usr/bin/env python3
"""
Stage 0 template generator: create a structural template for passages before any LLM.

For each planned passage, the script outputs:
- index (int): global running index for the meeting, starting at 0
- speaker (str): board member name
- agenda_item (str): which agenda item this passage belongs to
- recycle_index (int or None): earlier passage this one "recycles", or None
- first_response_index (int or None): earlier passage this one responds to, or None
- second_response_index (int or None): optional second earlier passage it responds to, or None
- importance (str): "ignored" | "medium" | "high"
    • 0 engagements → "ignored"
    • 1 engagement  → "medium"
    • 2+ engagements → "high"

Engagements are defined as:
- Any recycle_index pointing to a passage.
- Any first_response_index pointing to a passage.
- Any second_response_index pointing to a passage.

Rules for structure:
- First 20 entries → agenda_items[0], next 20 → agenda_items[1], etc.
- Speakers are randomized, but the same speaker cannot speak twice in a row.
- For recycle_index:
    • Use the speaker's "redundancy" score r in [0,1].
    • With probability (1 - r/2): recycle_index = None.
    • With probability (r/2): choose a recycle_index from previous passages,
      where P(i) ∝ (i+1)^2 over i in [0, current_index-1].
- For first_response_index:
    • For 60% of passages (except index 0): pick an earlier passage.
    • If there are at least 5 earlier passages, bias to the last 5; else all previous.
      Again P(i) ∝ (i+1)^2 over the chosen range.
- For second_response_index:
    • Only for passages with recycle_index is None AND first_response_index is not None.
    • 30% chance to have a second_response_index.
    • It cannot equal first_response_index.
    • It is chosen uniformly from the previous up to 4 passages (indices in [max(0, i-4), i-1]),
      excluding first_response_index.
    • Special case: index 1 cannot have a second_response_index.
- Special cases:
    • index 0: recycle_index = None, first_response_index = None, second_response_index = None
    • index 1: second_response_index = None
"""

from __future__ import annotations

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

# ---------- CONFIG ----------

INPUT_JSON = Path("boards_and_agendas.json")
OUTPUT_DIR = Path("generated_transcripts")
OUTPUT_DIR.mkdir(exist_ok=True)

NUM_WORKERS = 1
MEETING_COUNT = int(os.getenv("MEETING_COUNT", "1"))

# 20 planned entries per agenda item
ENTRIES_PER_AGENDA_ITEM = 20

# Randomization controls
SEED_ENV = os.getenv("SEED")


def _rng_from_env() -> random.Random:
    rng = random.Random()
    if SEED_ENV is not None:
        try:
            rng.seed(int(SEED_ENV))
        except ValueError:
            rng.seed(SEED_ENV)
    return rng


def _choose_meetings(
    rng: random.Random, boards: List[str], num_agenda_sets: int, k: int
) -> List[Tuple[str, int]]:
    """
    Choose k (board, agenda_idx) pairs.
    """
    all_pairs = [(b, a) for b in boards for a in range(num_agenda_sets)]
    if not all_pairs:
        raise RuntimeError("No (board, agenda) pairs available from INPUT_JSON.")
    if k <= 0:
        return []
    if k <= len(all_pairs):
        return rng.sample(all_pairs, k)
    extra = [rng.choice(all_pairs) for _ in range(k - len(all_pairs))]
    return all_pairs + extra


def _checkpoint_path(board_name: str, agenda_idx: int) -> Path:
    """Path for planning checkpoint for a given (board, agenda_idx) pair."""
    return OUTPUT_DIR / f"{board_name}_a{agenda_idx}_checkpoint.json"


# ---------- utility for weighted choices ----------

def _weighted_choice(rng: random.Random, indices: List[int]) -> int:
    """
    Choose one index from `indices` with probability proportional to (i+1)^2.
    Assumes indices are non-negative ints.
    """
    if not indices:
        raise ValueError("Cannot choose from empty indices list.")

    n = len(indices)
    weights = [(2**(i + 1) ) / (2 ** (n-1))+0.01 for i in range(n)]
    total = sum(weights)
    r = rng.random() * total

    for idx, w in zip(indices, weights):
        if r < w:
            return idx
        r -= w

    return indices[-1]


def _extract_board_members_and_redundancy(board_def: Any) -> Tuple[List[str], Dict[str, float]]:
    """
    From data["boards"][board_name], extract:
    - list of member names
    - mapping name -> redundancy score in [0,1] (default 0.2 if not provided)

    Supports:
      - dict: {name: { ... "redundancy": float ... }, ...}
      - list: [ { "name": ..., "redundancy": ... }, "BareName", ... ]
    """
    redundancy_map: Dict[str, float] = {}

    if isinstance(board_def, dict):
        for name, meta in board_def.items():
            if isinstance(meta, dict) and "redundancy" in meta:
                try:
                    redundancy_map[name] = float(meta["redundancy"])
                except (TypeError, ValueError):
                    redundancy_map[name] = 0.2
            else:
                redundancy_map[name] = 0.2
    elif isinstance(board_def, list):
        for item in board_def:
            if isinstance(item, dict) and "name" in item:
                name = str(item["name"])
                val = item.get("redundancy", 0.2)
                try:
                    redundancy_map[name] = float(val)
                except (TypeError, ValueError):
                    redundancy_map[name] = 0.2
            else:
                name = str(item)
                redundancy_map[name] = 0.2
    else:
        raise TypeError(f"Unsupported board definition type: {type(board_def)}")

    names = list(redundancy_map.keys())
    if not names:
        raise RuntimeError("Board has no members defined.")

    return names, redundancy_map


def _normalize_agenda_items(agenda: Any) -> List[str]:
    """
    Make sure we always have a list of agenda item strings.
    Common patterns:
      - agenda is already a list of strings
      - agenda is a dict with "agenda_items" key
    """
    if isinstance(agenda, list):
        return [str(x) for x in agenda]

    if isinstance(agenda, dict):
        if "agenda_items" in agenda:
            return [str(x) for x in agenda["agenda_items"]]
        if "items" in agenda:
            return [str(x) for x in agenda["items"]]

    if isinstance(agenda, str):
        return [agenda]

    raise TypeError(f"Unsupported agenda structure: {type(agenda)}")


# ---------- importance helpers (adapted from reference script) ----------

def _compute_engagement_counts(plan_entries: List[Dict[str, Any]]) -> Dict[int, int]:
    """
    Build engagement counts for each index, based on:
    - recycle_index
    - first_response_index
    - second_response_index

    Returns:
        index -> engagement_count (int)
    """
    stats: Dict[int, int] = {}

    def _bump(idx: int) -> None:
        stats[idx] = stats.get(idx, 0) + 1

    # valid indices in the plan
    valid_indices = {e.get("index") for e in plan_entries if isinstance(e.get("index"), int)}

    for entry in plan_entries:
        rec_idx = entry.get("recycle_index")
        if isinstance(rec_idx, int) and rec_idx in valid_indices:
            _bump(rec_idx)

        fst_idx = entry.get("first_response_index")
        if isinstance(fst_idx, int) and fst_idx in valid_indices:
            _bump(fst_idx)

        snd_idx = entry.get("second_response_index")
        if isinstance(snd_idx, int) and snd_idx in valid_indices:
            _bump(snd_idx)

    return stats


def _derive_importance(count: int) -> str:
    """
    0 engagements -> ignored
    1 engagement  -> medium
    2+ engagements -> high
    """
    if count <= 0:
        return "ignored"
    if count == 1:
        return "medium"
    return "high"


# ---------- worker ----------

def worker(board_name: str, agenda_idx: int, data: Dict[str, Any], seed: int | None) -> Path:
    rng = random.Random(seed) if seed is not None else random.Random()

    # Board members + redundancy map
    raw_board_def = data["boards"][board_name]
    board_members, redundancy_map = _extract_board_members_and_redundancy(raw_board_def)
    rng.shuffle(board_members)

    # Agenda items for this meeting
    agenda_structure = data["agendas"][agenda_idx]
    agenda_items = _normalize_agenda_items(agenda_structure)

    num_items = len(agenda_items)
    if num_items == 0:
        raise RuntimeError(f"No agenda items for board={board_name}, agenda_idx={agenda_idx}")

    total_entries = ENTRIES_PER_AGENDA_ITEM * num_items

    checkpoint_path = _checkpoint_path(board_name, agenda_idx)

    # --- Load checkpoint if present ---
    transcript: List[Dict[str, Any]] = []
    if checkpoint_path.exists():
        try:
            ck = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            transcript = ck.get("plan_entries", [])
            print(
                f"🔁 Resuming from checkpoint for board={board_name}, agenda_idx={agenda_idx} "
                f"with {len(transcript)} existing entries."
            )
        except Exception as e:
            print(
                f"⚠ Failed to load checkpoint {checkpoint_path} for {board_name} a{agenda_idx}: {e}. "
                "Starting from scratch."
            )
            transcript = []

    if len(transcript) >= total_entries:
        print(
            f"✅ Existing template already has {len(transcript)} entries "
            f"(>= target {total_entries}). Will recompute importance."
        )
    else:
        print(
            f"▶ Generating template for board={board_name}, agenda_idx={agenda_idx} "
            f"({total_entries} total entries, {num_items} agenda items, "
            f"{ENTRIES_PER_AGENDA_ITEM} per item, currently have {len(transcript)})."
        )

        for idx in range(len(transcript), total_entries):
            # Determine agenda item for this index
            agenda_item_idx = idx // ENTRIES_PER_AGENDA_ITEM
            if agenda_item_idx >= num_items:
                agenda_item_idx = num_items - 1  # safety
            agenda_item = agenda_items[agenda_item_idx]

            # Choose speaker, precluding same speaker twice in a row
            if idx == 0 or len(board_members) == 1:
                speaker = rng.choice(board_members)
            else:
                prev_speaker = transcript[-1]["speaker"]
                allowed = [m for m in board_members if m != prev_speaker]
                if not allowed:
                    allowed = board_members
                speaker = rng.choice(allowed)

            redundancy = redundancy_map.get(speaker, 0.2)
            redundancy = max(0.0, min(1.0, redundancy))  # clamp

            recycle_index = None
            first_response_index = None
            second_response_index = None

            # --- recycle_index ---
            if idx > 0:
                p_recycle = redundancy / 2.0
                if rng.random() < p_recycle:
                    candidates = list(range(0, idx))
                    recycle_index = _weighted_choice(rng, candidates)

            # --- first_response_index ---
            if idx > 0:
                if rng.random() < 0.6:  # 60%
                    if idx >= 8:
                        start = idx - 11
                    else:
                        start = 0
                    # Candidates must not be the same speaker
                    candidates = [
                        c for c in range(start, idx)
                        if transcript[c]["speaker"] != speaker
                    ]
                    if candidates:
                        first_response_index = _weighted_choice(rng, candidates)

            # --- second_response_index ---
            if (
                recycle_index is None
                and first_response_index is not None
                and idx > 1
            ):
                if rng.random() < 0.3:  # 30%
                    start = max(0, idx - 4)
                    
                    # Identify the recycle_index of the first_response entry (if any)
                    # We need to look up transcript[first_response_index]
                    banned_indices = {first_response_index}
                    if first_response_index is not None:
                        fr_entry = transcript[first_response_index]
                        fr_recycle = fr_entry.get("recycle_index")
                        if isinstance(fr_recycle, int):
                            banned_indices.add(fr_recycle)

                    # Candidates must not be the same speaker AND not in banned_indices
                    candidates = [
                        j for j in range(start, idx)
                        if j not in banned_indices
                        and transcript[j]["speaker"] != speaker
                    ]
                    if candidates:
                        second_response_index = rng.choice(candidates)

            entry = {
                "index": idx,
                "speaker": speaker,
                "agenda_item": agenda_item,
                "recycle_index": recycle_index,
                "first_response_index": first_response_index,
                "second_response_index": second_response_index,
            }

            transcript.append(entry)

            # Save checkpoint after each entry
            try:
                ck_payload = {
                    "board": board_name,
                    "agenda_index": agenda_idx,
                    "agenda_items": agenda_items,
                    "plan_entries": transcript,
                }
                checkpoint_path.write_text(json.dumps(ck_payload, indent=2), encoding="utf-8")
                if (idx + 1) % 20 == 0 or idx == total_entries - 1:
                    print(
                        f"  💾 Checkpoint saved with {len(transcript)}/{total_entries} "
                        f"entries for {board_name} a{agenda_idx}"
                    )
            except Exception as e:
                print(f"⚠ Failed to write checkpoint {checkpoint_path}: {e}")

    # --- Now compute importance based on all engagements ---
    engagement_counts = _compute_engagement_counts(transcript)

    for e in transcript:
        idx = e.get("index")
        if not isinstance(idx, int):
            e["importance"] = "ignored"
        else:
            count = engagement_counts.get(idx, 0)
            e["importance"] = _derive_importance(count)

    # --- Write final output ---
    ts = time.strftime("%Y%m%d-%H%M%S")
    out = OUTPUT_DIR / f"{board_name}_a{agenda_idx}_{ts}.json"
    payload = {
        "board": board_name,
        "agenda_index": agenda_idx,
        "agenda_items": agenda_items,
        "plan_entries": transcript,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"✅ Saved final template {out}")

    # --- Delete checkpoint on success ---
    try:
        if checkpoint_path.exists():
            checkpoint_path.unlink()
            print(f"🧹 Deleted checkpoint {checkpoint_path}")
    except Exception as e:
        print(f"⚠ Could not delete checkpoint {checkpoint_path}: {e}")

    return out


# ---------- main ----------

def main():
    print(f"📄 Loading {INPUT_JSON} ...")
    data = json.loads(INPUT_JSON.read_text(encoding="utf-8"))

    boards = list(data["boards"].keys())
    num_agenda_sets = len(data["agendas"])
    print(f"✔ Loaded {len(boards)} boards and {num_agenda_sets} agenda sets.")

    rng = _rng_from_env()

    if MEETING_COUNT <= 0:
        print(f"⚠ MEETING_COUNT={MEETING_COUNT} → no meetings scheduled. Nothing to do.")
        return

    selection = _choose_meetings(rng, boards, num_agenda_sets, MEETING_COUNT)
    if not selection:
        print("⚠ No (board, agenda) pairs selected. Exiting.")
        return

    print(f"🗂 Generating templates for {len(selection)} meeting(s): {selection}")

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
        futs = []
        for (b, a) in selection:
            per_meeting_seed = rng.randrange(1 << 30)
            futs.append(ex.submit(worker, b, a, data, per_meeting_seed))

        for f in as_completed(futs):
            f.result()  # propagate exceptions

    print("🎉 All template generation runs complete.")


if __name__ == "__main__":
    main()
