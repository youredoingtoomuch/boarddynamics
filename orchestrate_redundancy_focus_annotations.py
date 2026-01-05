#!/usr/bin/env python3
"""
Generate annotated transcript additions for redundancy and focus.

This script samples an existing simple transcript, selects an insertion
index (after the first five entries), and prompts a model to generate
new annotated remarks that match a chosen redundancy/focus combination.
All generated entries are collected into a single JSON file where each
entry records its insertion index and related metadata.
"""
from __future__ import annotations

import argparse
import json
from json import JSONDecodeError
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

# ------------------- Paths & Defaults -------------------

DEFAULT_TRANSCRIPTS_DIR = Path("generated_transcripts") / "simple_runs"
DEFAULT_OUTPUT_DIR = Path("generated_transcripts") / "redundancy_focus_annotations"
DEFAULT_MODEL = "gpt-5-mini"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_TEMPERATURE = 0.6
DEFAULT_MAX_TOKENS = 2048
REQUEST_TIMEOUT = 120
CONTEXT_WINDOW = 10  # number of passages in the sliding window
MIN_LEADING_ENTRIES = 5

# ------------------- Definitions -------------------

REDUNDANCY_DEFINITIONS = {
    "topic_novel": "Introduces a genuinely new substantive topic that has not appeared before.",
    "perspective_novel": "Stays on the same topic but adds a clearly new angle, analysis, metric, or implication.",
    "incremental": "Adds a minor nuance or small build on what has been said.",
    "redundant": "Adds no new information; it restates a prior point, recycles a previous comment, or pure agreement. The comment must add no new analysis.",
}

FOCUS_DEFINITIONS = {
    "on_topic": "Directly advances the current agenda item.",
    "sidetracked": "Still related but bogged down in procedural detail or minor side issues.",
    "tangent": "A digression away from the current agenda item (e.g., unrelated anecdote).",
    "callback": "Returns to a previously concluded agenda item or earlier remark.",
}

REDUNDANCY_VALUES = list(REDUNDANCY_DEFINITIONS.keys())
FOCUS_VALUES = list(FOCUS_DEFINITIONS.keys())

# ------------------- Data Structures -------------------


@dataclass
class TranscriptSelection:
    path: Path
    entries: List[Dict[str, Any]]
    target_index: int
    window_start: int
    window_end: int
    redundancy: str
    focus: str
    recycle_index: Optional[int]


# ------------------- Helpers -------------------


def _load_entries(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "entries" in data and isinstance(data["entries"], list):
        return data["entries"]
    transcript = data.get("transcript")
    if isinstance(transcript, list):
        return transcript
    raise ValueError(f"Unsupported transcript schema in {path}")


def _eligible_transcripts(directory: Path) -> List[Path]:
    if not directory.exists():
        return []
    return [p for p in directory.glob("*.json") if p.is_file()]


def _pick_target_index(total_entries: int, rng: random.Random) -> int:
    if total_entries <= MIN_LEADING_ENTRIES + CONTEXT_WINDOW:
        raise ValueError(
            f"Transcript too short: need more than {MIN_LEADING_ENTRIES + CONTEXT_WINDOW} entries, got {total_entries}."
        )
    return rng.randrange(MIN_LEADING_ENTRIES, total_entries)


def _window_bounds(target_index: int) -> Tuple[int, int]:
    # Find the lowest multiple of 5 such that target_index <= a + 10
    start = ((target_index - CONTEXT_WINDOW + 4) // 5) * 5
    if start < 0:
        start = 0
    end = start + CONTEXT_WINDOW
    return start, end


def _choose_redundancy(rng: random.Random) -> str:
    return rng.choice(REDUNDANCY_VALUES)


def _choose_focus(
    rng: random.Random,
    *,
    redundancy: str,
    target_index: int,
    recycle_index: Optional[int],
) -> str:
    if redundancy == "redundant":
        if recycle_index is None:
            return "callback"

        distance = max(0, target_index - recycle_index)
        if distance > 6:
            return "callback"
        if distance < 3:
            return "on_topic"
        return rng.choice(["callback", "on_topic"])

    if redundancy == "topic_novel":
        return rng.choice(["on_topic", "tangent"])

    # perspective_novel / incremental
    return rng.choice(FOCUS_VALUES)


def _pick_recycle_index(rng: random.Random, start: int, end: int, target_index: int) -> Optional[int]:
    if start >= end:
        return None
    pool = [i for i in range(start, end + 1) if i != target_index and i < target_index]
    if not pool:
        pool = [i for i in range(start, end + 1) if i != target_index]
    return rng.choice(pool) if pool else None


def _format_context(entries: Sequence[Dict[str, Any]], start: int, end: int) -> str:
    lines = []
    for idx in range(start, min(end + 1, len(entries))):
        item = entries[idx]
        speaker = item.get("speaker", "?")
        content = str(item.get("content", "")).strip()
        lines.append(f"{idx}: {speaker}: {content}")
    return "\n".join(lines)


SYSTEM_PROMPT = (
    "You are generating a realistic transcript for a bank board meeting. The text should be natural, conversational, extempore, and realistic. Do NOT explicitly mention the labels in the text: you are to illustrate the dynamics they imply, not announce them."
    "All outputs must be JSON only.\n\n"
    "Do not include redundancy or focus labels in the output; the requested labels will be applied automatically."
)


def _build_system_prompt() -> str:
    return SYSTEM_PROMPT


def _build_user_prompt(selection: TranscriptSelection, additional_entries: int) -> str:
    context_end = min(selection.window_end, selection.target_index - 1)
    context_text = _format_context(selection.entries, selection.window_start, context_end)
    persona_pool = sorted({e.get("speaker", "?") for e in selection.entries})
    persona_text = ", ".join(persona_pool)
    redundancy_definition = REDUNDANCY_DEFINITIONS.get(selection.redundancy, "")
    focus_definition = FOCUS_DEFINITIONS.get(selection.focus, "")
    recycle_line = ""
    if selection.recycle_index is not None:
        recycled = selection.entries[selection.recycle_index]
        recycled_content = str(recycled.get("content", "")).strip()
        snippet = recycled_content if len(recycled_content) <= 300 else recycled_content[:300] + "..."
        recycle_line = (
            f"Recycled snippet (index {selection.recycle_index}) for reference: "
            f"{recycled.get('speaker', '?')}: {snippet}\n"
        )

    static_instructions = (
        "Insert the next annotated comment into the transcript while maintaining continuity, tone, and personas.\n"
        "Return JSON only with keys 'start_index' (int) and 'entries' (list). Each entry needs 'speaker' and 'content'.\n"
        "Do not include 'redundancy' or 'focus' fields; they will be applied automatically to the generated entries.\n"
        "Do not include any prose or commentary outside the JSON object.\n\n"
        "Review the context window first, then apply the dynamic directives at the end."
    )

    context_section = (
        f"Context window prior to insertion (indices {selection.window_start}-{context_end}):\n"
        f"{context_text or '(no context available before insertion)'}"
    )

    total_entries = 1 + additional_entries
    dynamic_lines = [
        "Dynamic directives (to apply after the context):",
        f"- Target insertion index: {selection.target_index}. This falls within window {selection.window_start}-{selection.window_end}.",
        f"- Requested labels (will be applied automatically): redundancy='{selection.redundancy}', focus='{selection.focus}'.",
        f"- Generate {total_entries} entries; do not include redundancy or focus labels yourself.",
        f"- Personas seen so far: {persona_text or '(none)'}.",
    ]

    if redundancy_definition:
        dynamic_lines.append(
            f"- Redundancy definition for '{selection.redundancy}': {redundancy_definition}"
        )
    if focus_definition:
        dynamic_lines.append(
            f"- Focus definition for '{selection.focus}': {focus_definition}"
        )

    if recycle_line:
        dynamic_lines.append(f"- {recycle_line.strip()}")

    dynamic_inputs = "\n".join(dynamic_lines)

    return static_instructions + "\n\n" + context_section + "\n\n" + dynamic_inputs + "\n"


def _call_model(
    messages: List[Dict[str, str]],
    *,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    start_index: int,
    dry_run: bool = False,
    debug: bool = False,
) -> Dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": messages,
        "response_format": {"type": "json_object"},
    }

    if debug:
        printable_payload = {**payload}
        printable_payload["messages"] = messages
        print("\n🚧 API request payload:")
        print(json.dumps(printable_payload, ensure_ascii=False, indent=2))

    if dry_run:
        return {
            "start_index": start_index,
            "entries": [
                {
                    "speaker": "Synthetic Speaker",
                    "content": "Placeholder generated content.",
                }
            ],
        }
    resp = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    response_json = resp.json()
    request_summary = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "start_index": start_index,
        "message_count": len(messages),
    }

    choices = response_json.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(
            "Model response is missing a non-empty 'choices' list. "
            f"Request params: {request_summary}"
        )

    first_choice = choices[0]
    message = first_choice.get("message") if isinstance(first_choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None

    if not content or not isinstance(content, str):
        raise ValueError(
            "Model response is missing message content in the first choice. "
            f"Request params: {request_summary}"
        )

    if not content.strip():
        raise ValueError(
            "Model response returned empty content; cannot decode JSON. "
            f"Request params: {request_summary}"
        )

    try:
        return json.loads(content)
    except JSONDecodeError as exc:
        preview = content[:300]
        raise ValueError(
            "Failed to decode model response content as JSON. "
            f"Preview: {preview!r}. Request params: {request_summary}"
        ) from exc


# ------------------- Main flow -------------------


def _prepare_selection(transcript_path: Path, rng: random.Random) -> TranscriptSelection:
    entries = _load_entries(transcript_path)
    target_index = _pick_target_index(len(entries), rng)
    window_start, window_end = _window_bounds(target_index)
    redundancy = _choose_redundancy(rng)
    recycle_index = None
    if redundancy == "redundant":
        recycle_index = _pick_recycle_index(rng, window_start, window_end, target_index)
    focus = _choose_focus(
        rng, redundancy=redundancy, target_index=target_index, recycle_index=recycle_index
    )
    return TranscriptSelection(
        path=transcript_path,
        entries=entries,
        target_index=target_index,
        window_start=window_start,
        window_end=min(window_end, len(entries) - 1),
        redundancy=redundancy,
        focus=focus,
        recycle_index=recycle_index,
    )


def _prepare_annotation_entries(
    selection: TranscriptSelection, model_result: Dict[str, Any], additional_entries: int
) -> List[Dict[str, Any]]:
    start_index = int(model_result.get("start_index", selection.target_index))
    entries = model_result.get("entries", [])
    prepared: List[Dict[str, Any]] = []

    for offset, entry in enumerate(entries):
        sanitized_entry = dict(entry)
        sanitized_entry.pop("redundancy", None)
        sanitized_entry.pop("focus", None)
        sanitized_entry["redundancy"] = selection.redundancy
        sanitized_entry["focus"] = selection.focus
        prepared.append(
            {
                "base_file": selection.path.name,
                "insert_index": start_index + offset,
                "window_start": selection.window_start,
                "window_end": selection.window_end,
                "requested_redundancy": selection.redundancy,
                "requested_focus": selection.focus,
                "recycle_index": selection.recycle_index,
                "requested_entries": 1 + additional_entries,
                "entry": sanitized_entry,
            }
        )

    return prepared


def _generate_annotation(
    transcript_options: Sequence[Path],
    args: argparse.Namespace,
    seed: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    transcript_path = rng.choice(transcript_options)
    selection = _prepare_selection(transcript_path, rng)

    messages = [
        {"role": "system", "content": _build_system_prompt()},
        {"role": "user", "content": _build_user_prompt(selection, args.additional_entries)},
    ]

    result = _call_model(
        messages,
        api_key=args.api_key,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        start_index=selection.target_index,
        dry_run=args.dry_run,
        debug=args.debug,
    )

    return _prepare_annotation_entries(selection, result, args.additional_entries)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate redundancy/focus annotated transcript additions.")
    parser.add_argument("--transcripts-dir", type=Path, default=DEFAULT_TRANSCRIPTS_DIR,
                        help="Directory containing base transcripts (default: generated_transcripts/simple_runs)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Where to write annotation JSON files.")
    parser.add_argument("--api-key", dest="api_key", default=os.getenv("OPENROUTER_API_KEY", ""),
                        help="OpenRouter API key (defaults to OPENROUTER_API_KEY env var)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name for OpenRouter chat completions.")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Max tokens for generation.")
    parser.add_argument("--additional-entries", type=int, default=0,
                        help="Number of follow-up entries to request after the first annotated one.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    parser.add_argument("--dry-run", action="store_true", help="Skip API calls and emit synthetic output.")
    parser.add_argument("--count", type=int, default=1, help="Number of annotations to generate.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker count for generation.")
    parser.add_argument("--debug", action="store_true", help="Print the API request payload before calling the model.")
    args = parser.parse_args()

    candidate_dirs = []
    for p in [args.transcripts_dir, DEFAULT_TRANSCRIPTS_DIR, Path("generated_transcripts")]:
        if p not in candidate_dirs:
            candidate_dirs.append(p)

    transcripts_dir: Optional[Path] = None
    options: List[Path] = []
    for directory in candidate_dirs:
        if directory.exists():
            options = _eligible_transcripts(directory)
            if options:
                transcripts_dir = directory
                break

    if transcripts_dir is None or not options:
        tried = ", ".join(str(p) for p in candidate_dirs)
        raise SystemExit(f"No transcript JSON files found in any of: {tried}.")

    if args.count < 1:
        raise SystemExit("--count must be at least 1.")
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1.")

    if not args.dry_run and not args.api_key:
        raise SystemExit("OpenRouter API key is required unless --dry-run is set.")

    rng = random.Random(args.seed)
    seeds = [rng.randrange(1_000_000_000) for _ in range(args.count)]

    print(f"🚀 Generating {args.count} annotation(s) with {args.workers} worker(s).")

    all_entries: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_generate_annotation, options, args, seeds[idx]): idx
            for idx in range(args.count)
        }

        for future in as_completed(futures):
            idx = futures[future]
            try:
                generated_entries = future.result()
                all_entries.extend(generated_entries)
                print(f"✅ [{idx + 1}/{args.count}] Generated {len(generated_entries)} entry(ies)")
            except Exception as exc:
                print(f"❌ [{idx + 1}/{args.count}] Task failed: {exc}")

    if not all_entries:
        raise SystemExit("No annotations were generated.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    output_path = args.output_dir / f"annotations_{timestamp}.json"
    payload = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "annotation_count": len(all_entries),
        "annotations": all_entries,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"📄 Saved combined annotations to {output_path}")


if __name__ == "__main__":
    main()
