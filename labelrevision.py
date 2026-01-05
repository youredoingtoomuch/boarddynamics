#!/usr/bin/env python3
"""
Audit labels surfaced by ``score_redundancy_candidates.py`` using OpenRouter + Gemini 3
Flash Preview, processing entries in construct-specific blocks of 3 with STRICT JSON
Schema output.

Input file:
- ``redundancy_score_extremes.json`` (dictionary produced by ``score_redundancy_candidates.py``)
  containing construct-specific candidate lists/dicts such as ``redundancy_candidates``,
  ``focus_candidates``, ``expertise_extremes``, ``importance_extremes``, and
  ``response_valence_extremes``.
- Alternatively, a JSONL file with one entry per line containing ``construct``,
  ``gold_label``, ``file``, and ``entry_index`` (e.g., ``board_eval_predictions.jsonl``).

Output:
- A JSON array where each element contains ``file``, ``entry_index``, the passage ``text``,
  the updated label keyed by the construct name (e.g., ``"redundancy": "incremental"``),
  and a ``change_recommended`` boolean.

Flags:
- ``--check`` executes the first five assembled API calls (messages + schema) and prints the
  full API response payloads without writing output, useful for prompt review.
- ``--llm`` uses ``board_eval_predictions.jsonl`` (and optional
  ``board_eval_predictions.json``) to supply predictions rather than the embedded
  ``pred_*`` fields in ``generated_transcripts_with_predictions``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import requests

from analysis3 import CONTRIBUTION_DEFINITIONS, LABEL_SETS

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "google/gemini-3-flash-preview"

# Optional but recommended by OpenRouter (leaderboards / attribution)
DEFAULT_HTTP_REFERER = "https://localhost"
DEFAULT_X_TITLE = "redundancy-audit-script"

PREDICTED_KEY_OVERRIDES = {"response_valence_triggered": "pred_response_valence_triggered"}

DEFAULT_LLM_PRED_PATH = Path("board_eval_predictions.jsonl")
DEFAULT_LLM_FILE_INDEX_PATH = Path("board_eval_predictions.json")
DEFAULT_PRED_TRANSCRIPTS_DIR = Path("generated_transcripts_with_predictions")

CONSTRUCT_SOURCES = {
    "redundancy_candidates": {"construct": "redundancy", "label_field": "redundancy", "examples_key": "redundancy"},
    "candidates": {"construct": "redundancy", "label_field": "redundancy", "examples_key": "redundancy"},
    "focus_candidates": {"construct": "focus", "label_field": "focus", "examples_key": "focus"},
    "expertise_extremes": {"construct": "expertise", "label_field": "expertise", "examples_key": "expertise"},
    "importance_extremes": {"construct": "importance", "label_field": "importance", "examples_key": "importance"},
    "response_valence_extremes": {
        "construct": "response_valence_triggered",
        "label_field": "response_valence",
        "examples_key": "response_valence",
    },
}

DEFAULT_EXAMPLES_PATH = Path("label_score_examples.json")

# ---- Prompting ----

SYSTEM_PROMPT = (
    "You are auditing dataset labels surfaced because their predicted scores for the construct disagree with"
    " the stored label for that construct.\n"
    "Task: For each passage, assess whether the label should change based on the passage, its"
    " JSON context, and the discrepant score.\n"
    "If a change is warranted, pick the best alternative from the allowed label set.\n"
    "Be conservative: only recommend changes when clearly justified by the passage + provided context.\n"
    "Use ONLY the allowed labels.\n"
)

def detect_score_key(entry: Dict[str, Any]) -> Optional[str]:
    for key in entry:
        if key.endswith("_score_percentile"):
            return key
    if "score_percentile" in entry:
        return "score_percentile"
    return None


def detect_predicted_label(entry: Dict[str, Any], construct: str, label_field: str) -> Tuple[Optional[Any], Optional[str]]:
    pred_key = PREDICTED_KEY_OVERRIDES.get(construct, f"pred_{construct}")
    predicted = entry.get(pred_key)

    if predicted is None and label_field != construct:
        alt_key = f"pred_{label_field}"
        predicted = entry.get(alt_key)
        if predicted is not None:
            pred_key = alt_key

    if predicted is None:
        return None, None
    return predicted, pred_key


def normalize_file_base(filename: Optional[str]) -> str:
    if not filename:
        return ""
    name = Path(filename).name
    return name.split(".", 1)[0]


def load_llm_file_index(path: Path) -> Tuple[List[str], Dict[str, str]]:
    if not path.exists():
        return [], {}

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return [], {}

    file_list: List[str] = []
    file_map: Dict[str, str] = {}

    def register_file(value: Optional[str]) -> None:
        if not value or not isinstance(value, str):
            return
        file_list.append(value)
        base = normalize_file_base(value)
        if base:
            file_map[base] = Path(value).name

    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, str):
                register_file(item)
            elif isinstance(item, dict):
                for key in ("file", "file_name", "path", "source_file"):
                    if key in item:
                        register_file(item.get(key))
                        break
    elif isinstance(payload, dict):
        files = payload.get("files") or payload.get("file_list")
        if isinstance(files, list):
            for item in files:
                if isinstance(item, str):
                    register_file(item)
                elif isinstance(item, dict):
                    for key in ("file", "file_name", "path", "source_file"):
                        if key in item:
                            register_file(item.get(key))
                            break
        else:
            for key, value in payload.items():
                if isinstance(value, str):
                    register_file(value)
                elif isinstance(key, str):
                    register_file(key)

    return file_list, file_map


def load_llm_predictions(
    pred_path: Path,
    file_list: List[str],
    file_map: Dict[str, str],
) -> Dict[Tuple[str, int, str], Any]:
    if not pred_path.exists():
        return {}

    lookup: Dict[Tuple[str, int, str], Any] = {}
    with pred_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            construct = obj.get("construct")
            pred_label = obj.get("pred_label") or obj.get("raw_output")
            if not isinstance(construct, str):
                continue

            file_value = obj.get("file") or obj.get("file_base") or obj.get("source_file")
            if file_value is None:
                file_index = obj.get("file_index") or obj.get("file_idx") or obj.get("file_id")
                if file_index is not None and file_list:
                    try:
                        file_value = file_list[int(file_index)]
                    except Exception:
                        file_value = None

            if not file_value:
                continue

            file_name = Path(str(file_value)).name
            base = normalize_file_base(file_name)
            if base in file_map:
                file_name = Path(file_map[base]).name

            entry_index = obj.get("entry_index")
            if entry_index is None:
                continue
            try:
                entry_idx = int(entry_index)
            except Exception:
                continue

            lookup[(file_name, entry_idx, construct)] = pred_label

    return lookup


def clean_context(entry: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in entry.items() if k not in {"file", "entry_index"}}


def extract_target_text(entry: Dict[str, Any]) -> Optional[str]:
    context = entry.get("context")
    if not isinstance(context, dict):
        return None

    for field in ("target_passage", "target_sentence", "minute", "content", "passage"):
        value = context.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return None


def load_examples(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def extract_examples_for_construct(
    examples_payload: Dict[str, Any], construct_key: str, allowed_labels: Sequence[str]
) -> Dict[str, List[Dict[str, Any]]]:
    construct_examples = examples_payload.get(construct_key)
    if not isinstance(construct_examples, dict):
        return {}

    result: Dict[str, List[Dict[str, Any]]] = {}
    for label, items in construct_examples.items():
        if label not in allowed_labels or not isinstance(items, list):
            continue
        result[label] = items
    return result


def summarize_examples(examples: Dict[str, List[Dict[str, Any]]], max_per_label: int = 2) -> str:
    if not examples:
        return "(no label-score examples available for this construct)"

    lines: List[str] = ["Label-score agreement examples (for calibration only):"]
    for label, items in examples.items():
        lines.append(f"- {label}:")
        for ex in items[:max_per_label]:
            speaker = ex.get("target_speaker") or ex.get("speaker") or "(unknown speaker)"
            passage = ex.get("target_passage") or ex.get("content") or ex.get("minute") or "(no passage text)"
            lines.append(f"    • {speaker}: {passage}")
    return "\n".join(lines)


def build_user_prompt(
    batch: List[Dict[str, Any]],
    construct: str,
    allowed_labels: List[str],
    construct_definition: Optional[str],
    examples_text: str,
    predicted_mode: bool,
) -> str:
    lines: List[str] = []
    lines.append("Evaluate each passage independently, using its provided JSON context.")
    if predicted_mode:
        lines.append(
            "These passages were flagged because a model prediction disagreed with the stored"
            " label; reassess whether the stored label should change."
        )
    else:
        lines.append(
            "These passages were flagged because the computed score percentile disagrees with the"
            " stored label; reassess whether the label should change."
        )
    lines.append("Choose a final label from the allowed set and explain briefly.")
    lines.append("")
    lines.append(f"Construct: {construct}")
    lines.append(f"Allowed labels: {', '.join(allowed_labels)}")
    if construct_definition:
        lines.append("Definitions:")
        lines.append(construct_definition.strip())
    lines.append("")
    lines.append(examples_text)
    lines.append("")

    for idx, entry in enumerate(batch, start=1):
        lines.append(f"--- ENTRY {idx} ---")

        lines.append(f"category: {entry.get('category')}")
        lines.append(f"ground_truth_{construct}: {entry.get('label')}")

        if predicted_mode and entry.get("predicted_label") is not None:
            predicted_key = entry.get("predicted_label_key") or f"pred_{construct}"
            lines.append(f"{predicted_key}: {entry.get('predicted_label')}")

        lines.append("Context (JSON without file/entry_index):")
        lines.append(json.dumps(entry.get("context", {}), ensure_ascii=False, indent=2))
        lines.append("")

    return "\n".join(lines).strip()

# ---- JSON Schema building ----

def build_schema_for_batch(batch_size: int, construct: str, allowed_labels: List[str]) -> Dict[str, Any]:
    properties: Dict[str, Any] = {}
    required: List[str] = []

    for i in range(1, batch_size + 1):
        k_label = f"entry_{i}_{construct}"
        k_change = f"entry_{i}_change_recommended"
        k_rat = f"entry_{i}_rationale"

        properties[k_label] = {
            "type": "string",
            "enum": allowed_labels,
            "description": "Final label for this passage."
        }
        properties[k_change] = {
            "type": "boolean",
            "description": "True if the label should change from the provided ground truth."
        }
        properties[k_rat] = {
            "type": "string",
            "description": "Brief rationale referencing the passage + context."
        }

        required.extend([k_label, k_change, k_rat])

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False
    }

# ---- OpenRouter call ----

def call_openrouter(
    messages: List[Dict[str, Any]],
    schema: Dict[str, Any],
    api_key: str,
    schema_name: str,
    timeout_s: int = 120,
    max_retries: int = 5,
    *,
    return_full_response: bool = False,
) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": os.environ.get("OPENROUTER_HTTP_REFERER", DEFAULT_HTTP_REFERER),
        "X-Title": os.environ.get("OPENROUTER_X_TITLE", DEFAULT_X_TITLE),
        "Content-Type": "application/json",
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        # OpenRouter structured outputs via JSON Schema:
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": schema,
            },
        },
        "temperature": 0.2,
        "stream": False,
    }

    last_err: Optional[str] = None
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=timeout_s)
            if r.status_code >= 400:
                last_err = f"HTTP {r.status_code}: {r.text}"
                print(
                    f"OpenRouter call failed (attempt {attempt}/{max_retries}): {last_err}",
                    file=sys.stderr,
                )
                # Backoff on transient errors
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(2 ** attempt, 20))
                    continue
                raise RuntimeError(last_err)

            data = r.json()
            if return_full_response:
                return data

            # OpenRouter normalizes to OpenAI-like responses
            content = data["choices"][0]["message"]["content"]
            # With json_schema strict, content should already be valid JSON object (string or dict)
            if isinstance(content, str):
                return json.loads(content)
            if isinstance(content, dict):
                return content
            err_msg = f"Unexpected content type: {type(content)}"
            print(
                f"OpenRouter returned unexpected content for schema {schema_name}: {err_msg}",
                file=sys.stderr,
            )
            raise ValueError(err_msg)

        except Exception as e:
            last_err = str(e)
            print(
                f"OpenRouter call error (attempt {attempt}/{max_retries}): {last_err}",
                file=sys.stderr,
            )
            time.sleep(min(2 ** attempt, 20))

    raise RuntimeError(f"OpenRouter call failed after retries. Last error: {last_err}")

# ---- Main ----

def chunked(lst: List[Any], n: int) -> List[List[Any]]:
    return [lst[i:i+n] for i in range(0, len(lst), n)]


def flatten_candidates(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    flattened: List[Dict[str, Any]] = []
    skip_candidates = "redundancy_candidates" in payload

    for source_key, meta in CONSTRUCT_SOURCES.items():
        if source_key not in payload:
            continue
        if source_key == "candidates" and skip_candidates:
            continue

        raw = payload[source_key]
        sequences: Iterable[Any]
        if isinstance(raw, dict):
            sequences = raw.values()
        elif isinstance(raw, list):
            sequences = [raw]
        else:
            continue

        for seq in sequences:
            if not isinstance(seq, list):
                continue
            for entry in seq:
                if not isinstance(entry, dict):
                    continue
                label = entry.get(meta["label_field"]) or entry.get(meta["construct"])
                if label is None:
                    continue

                predicted_label, predicted_key = detect_predicted_label(entry, meta["construct"], meta["label_field"])

                score_key = detect_score_key(entry)
                flattened.append(
                    {
                        "construct": meta["construct"],
                        "examples_key": meta["examples_key"],
                        "label_field": meta["label_field"],
                        "label": label,
                        "score_key": score_key,
                        "score": entry.get(score_key) if score_key else entry.get("score"),
                        "category": entry.get("category"),
                        "file": entry.get("file"),
                        "entry_index": entry.get("entry_index"),
                        "context": clean_context(entry),
                        "predicted_label": predicted_label,
                        "predicted_label_key": predicted_key,
                    }
                )

    return flattened


def flatten_llm_entries(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    construct_meta = {meta["construct"]: meta for meta in CONSTRUCT_SOURCES.values()}
    flattened: List[Dict[str, Any]] = []

    for row in rows:
        if not isinstance(row, dict):
            continue
        construct = row.get("construct")
        if not isinstance(construct, str):
            continue

        meta = construct_meta.get(construct, {"label_field": construct, "examples_key": construct})
        label_field = meta["label_field"]
        examples_key = meta["examples_key"]

        label = row.get("gold_label") or row.get("label") or row.get("ground_truth")
        if label is None:
            continue

        predicted_label = None
        predicted_key = None
        for key in ("pred_label", "raw_output", f"pred_{construct}"):
            if row.get(key) is not None:
                predicted_label = row.get(key)
                predicted_key = key
                break

        flattened.append(
            {
                "construct": construct,
                "examples_key": examples_key,
                "label_field": label_field,
                "label": label,
                "score_key": None,
                "score": None,
                "category": row.get("category"),
                "file": row.get("file"),
                "entry_index": row.get("entry_index"),
                "context": clean_context(row),
                "predicted_label": predicted_label,
                "predicted_label_key": predicted_key,
            }
        )

    return flattened


def load_input_payload(path: Path) -> Any:
    if path.suffix.lower() == ".jsonl":
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows


def load_transcript_entries(path: Path) -> List[Dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(payload, dict):
        if isinstance(payload.get("transcript"), list):
            return payload["transcript"]
        if isinstance(payload.get("minutes"), list):
            return payload["minutes"]
    return []


def find_entry_by_index(entries: List[Dict[str, Any]], entry_index: Any) -> Optional[Dict[str, Any]]:
    if entry_index is None:
        return None
    try:
        target = int(entry_index)
    except Exception:
        return None

    for entry in entries:
        for key in ("entry_idx", "index", "entry_index"):
            if key in entry:
                try:
                    if int(entry.get(key)) == target:
                        return entry
                except Exception:
                    continue

    if 0 <= target < len(entries):
        return entries[target]
    return None


def resolve_entry_match_index(entry: Dict[str, Any], transcript_entry: Optional[Dict[str, Any]]) -> Optional[int]:
    if transcript_entry:
        segment_idx = transcript_entry.get("segment_idx")
        if segment_idx is not None:
            try:
                return int(segment_idx)
            except Exception:
                return None
        for key in ("entry_idx", "index", "entry_index"):
            if key in transcript_entry:
                try:
                    return int(transcript_entry.get(key))
                except Exception:
                    return None
    entry_index = entry.get("entry_index")
    if entry_index is None:
        return None
    try:
        return int(entry_index)
    except Exception:
        return None


def apply_llm_predictions(
    entries: List[Dict[str, Any]],
    lookup: Dict[Tuple[str, int, str], Any],
    transcripts_dir: Path,
) -> None:
    if not lookup:
        return

    transcript_cache: Dict[str, List[Dict[str, Any]]] = {}

    for entry in entries:
        file_value = entry.get("file")
        if not file_value:
            continue
        file_name = Path(str(file_value)).name
        if file_name not in transcript_cache:
            path = transcripts_dir / file_name
            transcript_cache[file_name] = load_transcript_entries(path) if path.exists() else []
        transcript_entries = transcript_cache[file_name]

        match_entry = find_entry_by_index(transcript_entries, entry.get("entry_index"))
        match_index = resolve_entry_match_index(entry, match_entry)
        if match_index is None:
            continue

        construct = entry.get("construct")
        if not construct:
            continue

        key = (file_name, match_index, construct)
        if key in lookup:
            entry["predicted_label"] = lookup[key]
            entry["predicted_label_key"] = "pred_label"


def group_by_construct(entries: List[Dict[str, Any]]) -> List[Tuple[str, List[Dict[str, Any]]]]:
    if not entries:
        return []

    groups: List[Tuple[str, List[Dict[str, Any]]]] = []
    current_construct = entries[0]["construct"]
    current_group: List[Dict[str, Any]] = []

    for entry in entries:
        if entry["construct"] != current_construct:
            groups.append((current_construct, current_group))
            current_construct = entry["construct"]
            current_group = []
        current_group.append(entry)

    if current_group:
        groups.append((current_construct, current_group))
    return groups


def build_output_rows(
    batch: List[Dict[str, Any]], construct: str, llm_result: Dict[str, Any]
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for idx, entry in enumerate(batch, start=1):
        label_key = f"entry_{idx}_{construct}"
        change_key = f"entry_{idx}_change_recommended"
        new_label = llm_result.get(label_key, entry.get("label"))
        change_recommended = llm_result.get(change_key)
        if change_recommended is None:
            change_recommended = new_label != entry.get("label")
        rows.append(
            {
                "file": entry.get("file"),
                "entry_index": entry.get("entry_index"),
                "text": extract_target_text(entry),
                construct: new_label,
                "change_recommended": bool(change_recommended),
            }
        )
    return rows


def load_existing_revisions(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []

    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        entries = payload.get("entries")
        if isinstance(entries, list):
            return entries
    return []


def merge_revisions(existing: List[Dict[str, Any]], new_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    construct_keys = {meta["construct"] for meta in CONSTRUCT_SOURCES.values()}

    def make_key(row: Dict[str, Any]) -> Tuple[Any, Any, Optional[str]]:
        construct = None
        for key in construct_keys:
            if key in row:
                construct = key
                break
        return row.get("file"), row.get("entry_index"), construct

    merged: Dict[Tuple[Any, Any, Optional[str]], Dict[str, Any]] = {}
    order: List[Tuple[Any, Any, Optional[str]]] = []

    for rows in (existing, new_rows):
        for row in rows:
            key = make_key(row)
            if key not in merged:
                order.append(key)
            merged[key] = row

    return [merged[key] for key in order]

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to redundancy_score_extremes.json")
    ap.add_argument("--output", required=True, help="Path to write JSON array audit results")
    ap.add_argument("--examples", type=Path, default=DEFAULT_EXAMPLES_PATH, help="Path to label_score_examples.json")
    ap.add_argument("--batch-size", type=int, default=3, help="Entries per LLM call (default: 3)")
    ap.add_argument("--workers", type=int, default=20, help="Parallel workers for API calls (default: 20)")
    ap.add_argument("--start", type=int, default=0, help="Start index in the entries list")
    ap.add_argument("--limit", type=int, default=0, help="Max entries to process (0 = all)")
    ap.add_argument("--check", action="store_true", help="Print the first five API calls without sending requests")
    ap.add_argument(
        "--llm",
        action="store_true",
        help="Use board_eval_predictions.jsonl predictions instead of pred_* fields.",
    )
    args = ap.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY env var is required (including --check mode).", file=sys.stderr)
        return 2

    payload = load_input_payload(Path(args.input))
    if isinstance(payload, dict):
        entries = flatten_candidates(payload)
    elif isinstance(payload, list):
        entries = flatten_llm_entries([row for row in payload if isinstance(row, dict)])
    else:
        entries = []

    if not entries:
        print(
            "ERROR: Input must be a construct-keyed JSON object or JSONL list with construct entries.",
            file=sys.stderr,
        )
        return 2
    if not entries:
        print("ERROR: No candidate entries found in input payload.", file=sys.stderr)
        return 2

    if args.llm:
        file_list, file_map = load_llm_file_index(DEFAULT_LLM_FILE_INDEX_PATH)
        llm_lookup = load_llm_predictions(DEFAULT_LLM_PRED_PATH, file_list, file_map)
        apply_llm_predictions(entries, llm_lookup, DEFAULT_PRED_TRANSCRIPTS_DIR)

    entries = [
        entry
        for entry in entries
        if entry.get("predicted_label") is not None and entry.get("predicted_label") != entry.get("label")
    ]

    # Slice
    entries = entries[args.start:]
    if args.limit and args.limit > 0:
        entries = entries[:args.limit]

    example_payload = load_examples(args.examples)
    construct_example_keys = {meta["construct"]: meta["examples_key"] for meta in CONSTRUCT_SOURCES.values()}

    jobs: List[Tuple[int, str, List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]] = []
    check_counter = 0
    job_counter = 0

    for construct, construct_entries in group_by_construct(entries):
        allowed_labels = LABEL_SETS.get(construct)
        if not allowed_labels:
            print(f"WARNING: No allowed labels found for construct {construct}; skipping.", file=sys.stderr)
            continue

        examples_key = construct_example_keys.get(construct, construct)
        examples = extract_examples_for_construct(example_payload, examples_key, allowed_labels)
        examples_text = summarize_examples(examples)
        definition_text = CONTRIBUTION_DEFINITIONS.get(construct)

        batches = chunked(construct_entries, args.batch_size)
        for batch_idx, batch in enumerate(batches, start=1):
            schema = build_schema_for_batch(len(batch), construct, allowed_labels)
            predicted_mode = any(entry.get("predicted_label") is not None for entry in batch)
            prompt = build_user_prompt(
                batch, construct, allowed_labels, definition_text, examples_text, predicted_mode
            )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]

            if args.check and check_counter < 5:
                check_counter += 1
                print(f"--- CHECK CALL {check_counter} (construct={construct}, batch={batch_idx}) ---")
                print(json.dumps({"messages": messages, "schema": schema}, indent=2, ensure_ascii=False))

                try:
                    response_payload = call_openrouter(
                        messages,
                        schema,
                        api_key,
                        schema_name=f"{construct}_revision",
                        return_full_response=True,
                    )
                    print("Full API response:")
                    print(json.dumps(response_payload, indent=2, ensure_ascii=False))
                except Exception as exc:
                    print(
                        "ERROR: Check call failed; skipping to next batch.",
                        f"construct={construct} batch={batch_idx} error={exc}",
                        file=sys.stderr,
                    )
                continue
            if args.check:
                continue

            jobs.append((job_counter, construct, batch, schema, messages))
            job_counter += 1

    if args.check:
        print("Check mode enabled; executed up to 5 API calls and no output file was written.")
        return 0

    results_by_job: Dict[int, List[Dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_job = {
            executor.submit(
                call_openrouter,
                messages,
                schema,
                api_key,
                schema_name=f"{construct}_revision",
            ): (job_idx, construct, batch)
            for job_idx, construct, batch, schema, messages in jobs
        }

        for future in as_completed(future_to_job):
            job_idx, construct, batch = future_to_job[future]
            try:
                llm_obj = future.result()
            except Exception as exc:
                print(
                    "ERROR: Skipping API result due to failure.",
                    f"job={job_idx} construct={construct} batch_size={len(batch)}",
                    f"error={exc}",
                    file=sys.stderr,
                )
                continue

            if not isinstance(llm_obj, dict):
                print(
                    "ERROR: Received malformed response; skipping job.",
                    f"job={job_idx} construct={construct} batch_size={len(batch)}",
                    f"type={type(llm_obj)}",
                    file=sys.stderr,
                )
                continue

            results_by_job[job_idx] = build_output_rows(batch, construct, llm_obj)

    results: List[Dict[str, Any]] = []
    for _, rows in sorted(results_by_job.items()):
        results.extend(rows)

    output_path = Path(args.output)
    existing_rows = load_existing_revisions(output_path)
    merged_rows = merge_revisions(existing_rows, results)

    output_path.write_text(json.dumps(merged_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Done. Merged {len(results)} revised labels (total {len(merged_rows)}) to: {args.output}"
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
