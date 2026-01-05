#!/usr/bin/env python3
"""
Evaluate board-merged-IQ4_XS via llama-server on first N entries,
in parallel with workers, and save detailed predictions including:

{
  "seq_index": 0,                  # sequential ID inside eval script
  "construct": "importance",
  "instruction": "...",
  "gold_label": "ignored",
  "pred_label": "medium",
  "raw_output": "model response text",

  # NEW FIELDS ADDED FROM TRAINING_DATA:
  "file": "board_1_a2_20251120-124933.planned.with_v.final.json",
  "entry_index": 3,
  "speaker": "Pat Lee"
}

Also writes a separate JSONL file containing the full model outputs:
board_eval_raw_outputs.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

import requests

# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------
SERVER_URL = "http://localhost:8080/v1/chat/completions"
MODEL_NAME = "board-merged-IQ4_NL"
TRAINING_DATA_PATH = Path(
    os.getenv("TRAINING_DATA_PATH", r"C:\\Users\\pc\\llama.cpp\\training_data.jsonl")
)

OUTPUT_FILE = Path("board_eval_predictions.jsonl")
RAW_OUTPUT_FILE = Path("board_eval_raw_outputs.jsonl")

MAX_LINES = 6000           # default upper bound, can be overridden via --limit
RANDOM_SEED = 1729
MAX_NEW_TOKENS = 22
TEMP = 0.0
NUM_WORKERS = 8

LABEL_SETS: Dict[str, List[str]] = {
    "redundancy": ["topic_novel", "perspective_novel", "incremental", "redundant"],
    "focus": ["on_topic", "sidetracked", "tangent", "callback"],
    "importance": ["ignored", "medium", "high"],
    "response_valence_triggered": ["unpopular", "mixed_response", "neutral", "popular"],
    "expertise": ["mistake", "vague", "reasonable", "incisive", "domain_expert"],
}

# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def infer_construct(instruction: str) -> str | None:
    inst_lower = instruction.lower()
    for construct in LABEL_SETS:
        if f"classify '{construct}'" in inst_lower:
            return construct
    return None


def extract_label(construct: str, model_output: str) -> str:
    allowed = LABEL_SETS[construct]
    out_lower = model_output.lower()
    for label in allowed:
        if label.lower() in out_lower:
            return label
    return "UNKNOWN"


def parse_dual_labels(instruction: str, combined_output: str) -> dict[str, str]:
    """Extract construct → label mappings from dual-label prompts/output.

    ``generate_training_data.py`` emits paired constructs (e.g., redundancy/focus)
    with an "OUTPUT FORMAT" hint such as "redundancy: <label>, focus: <label>".
    We scan both the instruction and gold output to recover per-construct labels
    so we can evaluate each construct independently.
    """

    text = f"{instruction}\n{combined_output}"
    matches = re.findall(
        r"(redundancy|focus|importance|response_valence_triggered|expertise|topics_discussed)\s*:\s*([^,\n]+)",
        text,
        flags=re.IGNORECASE,
    )

    labels: dict[str, str] = {}
    for construct, label in matches:
        construct_key = construct.lower()
        label_clean = label.strip().rstrip(".")
        if construct_key in LABEL_SETS:
            labels[construct_key] = label_clean

    return labels


def call_llama_server(prompt: str) -> str:
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_NEW_TOKENS,
        "temperature": TEMP,
    }
    try:
        resp = requests.post(SERVER_URL, json=payload, timeout=120)
    except Exception as e:
        print("  [ERROR] Cannot reach llama-server:", e)
        return ""

    if resp.status_code != 200:
        print(f"  [ERROR] Server returned {resp.status_code}: {resp.text[:200]}")
        return ""

    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except Exception:
        print("  [ERROR] Unexpected response structure:", data)
        return ""


def build_prompt(instruction: str, construct: str) -> str:
    """
    Append a canonical prefix so the model continues from e.g. 'importance: '.

    For example, if the instruction already ends with:
        ... OUTPUT FORMAT: importance: <label>, response_valence_triggered: <label>

    this function will produce:
        ... OUTPUT FORMAT: importance: <label>, response_valence_triggered: <label> importance:

    when construct == "importance".

    For other constructs, it appends ' <construct>: '.
    """
    instr = instruction.rstrip()

    if construct:
        instr = f"{instr} {construct}: "

    return instr

# -------------------------------------------------------------------
# Parallel worker
# -------------------------------------------------------------------

def eval_single_example(example: dict) -> dict:
    """
    Input example has:
        seq_index
        construct
        instruction
        gold_label
        file
        entry_index
        speaker
    """

    seq_index = example["seq_index"]
    construct = example["construct"]

    print(
        f"\n=== [Worker] Example {seq_index} | construct={construct} | "
        f"gold={example['gold_label']} ==="
    )
    print("Prompt preview:", example["instruction"][:160], "...")

    # Build prompt with canonical prefix (e.g. 'importance: ')
    prompt = build_prompt(example["instruction"], construct)

    raw_output = call_llama_server(prompt)

    if raw_output:
        pred_label = extract_label(construct, raw_output)
    else:
        pred_label = "UNKNOWN"

    print(f"[Worker] seq={seq_index} predicted={pred_label}")

    result = dict(example)
    result["pred_label"] = pred_label
    result["raw_output"] = raw_output

    return result

# -------------------------------------------------------------------
# Main evaluation
# -------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate board-merged-IQ4_XS via llama-server on training_data.jsonl"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=MAX_LINES,
        help=f"Only evaluate N random JSONL lines (default={MAX_LINES}).",
    )
    args = parser.parse_args()
    line_limit = args.limit

    print("=== GGUF Eval via llama-server (parallel) ===")
    print("TRAINING_DATA:", TRAINING_DATA_PATH)
    print("OUTPUT_FILE:", OUTPUT_FILE)
    print("RAW_OUTPUT_FILE:", RAW_OUTPUT_FILE)
    print("Line limit (--limit):", line_limit)

    # 1) Load training data
    examples: List[dict] = []
    candidate_entries: List[dict] = []
    lines_seen = 0

    with TRAINING_DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            lines_seen += 1

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            instruction = obj.get("instruction", "")
            gold_label = obj.get("output", "").strip()
            if not instruction or not gold_label:
                continue

            construct = infer_construct(instruction)
            if not construct:
                dual_labels = parse_dual_labels(instruction, gold_label)
                if not dual_labels:
                    continue
                constructs_to_use = list(dual_labels.items())
            else:
                constructs_to_use = [(construct, gold_label)]

            candidate_entries.append(
                {
                    "instruction": instruction,
                    "constructs": constructs_to_use,
                    "file": obj.get("file"),
                    "entry_index": obj.get("index"),
                    "speaker": obj.get("speaker"),
                }
            )

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(candidate_entries)
    selected_entries = candidate_entries[:line_limit]

    for entry in selected_entries:
        for construct_name, construct_label in entry["constructs"]:
            examples.append(
                {
                    "seq_index": len(examples),  # sequential ID in this script
                    "construct": construct_name,
                    "instruction": entry["instruction"],
                    "gold_label": construct_label,
                    "file": entry["file"],
                    "entry_index": entry["entry_index"],
                    "speaker": entry["speaker"],
                }
            )

    print(f"Loaded {len(examples)} enum-construct examples from {lines_seen} lines.")

    # stats containers
    conf = {c: defaultdict(lambda: defaultdict(int)) for c in LABEL_SETS}
    totals = {c: 0 for c in LABEL_SETS}
    correct = {c: 0 for c in LABEL_SETS}

    with OUTPUT_FILE.open("w", encoding="utf-8") as out_f, \
         RAW_OUTPUT_FILE.open("w", encoding="utf-8") as raw_f, \
         ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:

        future_to_seq = {
            executor.submit(eval_single_example, ex): ex["seq_index"]
            for ex in examples
        }

        for future in as_completed(future_to_seq):
            seq_index = future_to_seq[future]
            try:
                result = future.result()
            except Exception as e:
                print(f"[ERROR] Worker failed on seq_index {seq_index}: {e}")
                continue

            construct = result["construct"]
            gold_label = result["gold_label"]
            pred_label = result["pred_label"]

            # stats
            conf[construct][gold_label][pred_label] += 1
            totals[construct] += 1
            if pred_label == gold_label:
                correct[construct] += 1

            # save detailed record (full result dict)
            out_f.write(json.dumps(result, ensure_ascii=False) + "\n")

            # Flush progress so the UI can count completed calls in real time
            out_f.flush()

            # save "full output" to separate file, with minimal context
            raw_record = {
                "seq_index": result["seq_index"],
                "construct": construct,
                "gold_label": gold_label,
                "pred_label": pred_label,
                "instruction": result["instruction"],
                "raw_output": result.get("raw_output", ""),
                "file": result.get("file"),
                "entry_index": result.get("entry_index"),
                "speaker": result.get("speaker"),
            }
            raw_f.write(json.dumps(raw_record, ensure_ascii=False) + "\n")

            # Mirror the prediction file flushing so progress updates stay in sync
            raw_f.flush()

    # summary
    print("\n=== SUMMARY ===")
    print(f"Lines scanned: {lines_seen} (limit={line_limit})")
    print(f"Construct examples evaluated: {len(examples)}\n")

    for construct in LABEL_SETS:
        if totals[construct] == 0:
            print(f"Construct {construct}: no examples.")
            continue

        accuracy = correct[construct] / totals[construct]
        print(f"Construct: {construct}")
        print(f"  Accuracy: {accuracy:.3f} ({correct[construct]}/{totals[construct]})")

        labels = LABEL_SETS[construct] + ["UNKNOWN"]
        print("  Confusion matrix (gold → predicted):")
        header = "        " + " ".join(f"{lbl:>15}" for lbl in labels)
        print(header)

        for gold in labels:
            row = [conf[construct][gold][pred] for pred in labels]
            print(f"{gold:>8} " + " ".join(f"{v:>15}" for v in row))

        print()

    print("=== Saved detailed predictions to:", OUTPUT_FILE, "===")
    print("=== Saved raw model outputs to:", RAW_OUTPUT_FILE, "===")


if __name__ == "__main__":
    main()
