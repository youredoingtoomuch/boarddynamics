#!/usr/bin/env python3
"""
Generate transcript additions annotated with importance and response valence.

This script mirrors the orchestration style used for expertise and
redundancy/focus annotations, but it enforces the bespoke context window
and response dynamics defined for importance and response_valence_triggered.

Key behaviors:
- Context window anchors to the last multiple of five strictly below the
  target index (e.g., t=37 → window 35-44, trimmed to entries before t).
- Generation now runs in two steps: first generate the annotated target
  passage alone, then generate four follow-ups that respond to it while
  illustrating the requested importance and valence.
- Label constraints: importance ∈ {ignored, medium, high};
  response_valence_triggered ∈ {unpopular, mixed_response, neutral,
  popular}. neutral is only allowed when importance=ignored, and
  unpopular always uses importance=medium.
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
DEFAULT_OUTPUT_DIR = Path("generated_transcripts") / "importance_valence_annotations"
DEFAULT_MODEL = "gpt-5-mini"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_TEMPERATURE = 0.6
DEFAULT_MAX_TOKENS = 2048
REQUEST_TIMEOUT = 120
WINDOW_SIZE = 10  # window spans a..a+9 once anchored to a prior multiple of five
MIN_LEADING_ENTRIES = 5

# ------------------- Definitions -------------------

IMPORTANCE_VALUES = ["ignored", "medium", "high"]
RESPONSE_VALENCE_VALUES = ["unpopular", "mixed_response", "neutral", "popular"]

IMPORTANCE_DEFINITIONS = {
    "ignored": "ignored = largely ignored. No direct reaction to this comment.",
    "medium": "medium = gets some follow-up (support, questions, or mild pushback) but not pivotal.",
    "high": "high = becomes a focal point that shapes later discussion. Very few comments should be 'high'.",
}

RESPONSE_VALENCE_DEFINITIONS = {
    "popular": "popular = clearly endorsed or built on positively later. No pushback or qualifications.",
    "unpopular": "unpopular = clearly challenged later.",
    "mixed_response": "mixed_response = later engagement is ambivalent (a single response mixing positives and negatives, or a clear mixture of supportive and critical reactions overall).",
    "neutral": "neutral = little or no evaluative reaction, or engagement that is informational rather than approving/disapproving. This covers no engagement as well as engagement that does not explicitly endorse or challenge.",
}

FIRST_PASSAGE_VALENCE_DEFINITIONS = {
    "positive": "positive valence = tone is encouraging or optimistic.",
    "neutral": "neutral valence = tone is even-handed and observational.",
    "negative": "negative valence = tone is concerned, critical, or skeptical.",
}

TARGET_SYSTEM_PROMPT = (
    "You are generating a realistic transcript for a bank board meeting. The text should be natural, conversational, extempore, "
    "and realistic. Do NOT explicitly mention the labels in the text: you are to illustrate the dynamics they imply, not announce them."
    "All outputs must be JSON only.\n\n"
    "Generate exactly ONE passage continuing the conversation."
)

FOLLOWUP_SYSTEM_PROMPT = (
    "You are generating realistic board-meeting dialogue. The text should be natural, conversational, and extempore."
    "All outputs must be JSON only.\n\n"
    "Generate exactly FOUR sequential passages that immediately follow the provided target."
)

# ------------------- Data Structures -------------------


FIRST_PASSAGE_VALENCE_OPTIONS = ["negative", "neutral", "positive"]


@dataclass
class TranscriptSelection:
    path: Path
    entries: List[Dict[str, Any]]
    target_index: int
    window_start: int
    window_end: int
    importance: str
    response_valence: str
    first_passage_valence: str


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
    if total_entries <= MIN_LEADING_ENTRIES + WINDOW_SIZE:
        raise ValueError(
            f"Transcript too short: need more than {MIN_LEADING_ENTRIES + WINDOW_SIZE} entries, got {total_entries}."
        )
    return rng.randrange(MIN_LEADING_ENTRIES, total_entries)


def _window_bounds(target_index: int) -> Tuple[int, int]:
    # Anchor to the last multiple of five strictly below the target index.
    start = (target_index // 5) * 5
    if start >= target_index:
        start -= 5
    if start < 0:
        start = 0
    end = start + WINDOW_SIZE - 1
    return start, end


def _choose_labels(rng: random.Random) -> Tuple[str, str]:
    response_valence = rng.choice(RESPONSE_VALENCE_VALUES)
    if response_valence == "neutral":
        importance = "ignored"
    elif response_valence == "unpopular":
        importance = "medium"
    else:
        importance = rng.choice([v for v in IMPORTANCE_VALUES if v != "ignored"])
    return importance, response_valence


def _choose_first_passage_valence(rng: random.Random) -> str:
    return rng.choice(FIRST_PASSAGE_VALENCE_OPTIONS)


def _format_context(entries: Sequence[Dict[str, Any]], start: int, end: int) -> str:
    lines = []
    for idx in range(start, min(end + 1, len(entries))):
        item = entries[idx]
        speaker = item.get("speaker", "?")
        content = str(item.get("content", "")).strip()
        lines.append(f"{idx}: {speaker}: {content}")
    return "\n".join(lines)


def _build_target_system_prompt() -> str:
    return TARGET_SYSTEM_PROMPT


def _build_followup_system_prompt() -> str:
    return FOLLOWUP_SYSTEM_PROMPT


def _build_valence_directive(
    first_passage_valence: str, response_valence: str, importance: str
) -> str:
    tone_clause = {
        "negative": "The first passage must carry a negative tone (concern, criticism, or skepticism).",
        "neutral": "The first passage should stay neutral and even-handed in tone.",
        "positive": "The first passage must carry a positive or encouraging tone.",
    }[first_passage_valence]

    response_clause = {
        "popular": "Responses to that passage must be positive or supportive, building on the idea without pushback.",
        "unpopular": "Responses to that passage must challenge or critique it directly, making the reception negative.",
        "mixed_response": "Responses must mix support and criticism (either within a single reply or across the set of replies).",
        "neutral": "Responses must be minimal or informational rather than evaluative; little or no explicit support or pushback is expected.",
    }[response_valence]

    if importance == "ignored" and response_valence == "neutral":
        response_clause += " Responses must ignore the passage."

    return f"- Tone/response pairing: {tone_clause} {response_clause}"


def _build_user_prompt_target(selection: TranscriptSelection) -> str:
    context_end = min(selection.target_index - 1, selection.window_end)
    context_text = _format_context(selection.entries, selection.window_start, context_end)
    persona_pool = sorted({e.get("speaker", "?") for e in selection.entries})
    persona_text = ", ".join(persona_pool)

    static_instructions = (
        "Continue the conversation from the context window with a single natural board-meeting remark.\n"
        "Return JSON only with keys 'start_index' (int) and 'entries' (list). Each entry needs 'speaker' and 'content'.\n"
        "Generate exactly ONE entry. Do not include any prose or commentary outside the JSON object.\n\n"
        "Review the context window first, then apply the dynamic directives at the end."
    )

    context_section = (
        f"Context window prior to insertion (aligned interval {selection.window_start}-{selection.window_start + WINDOW_SIZE - 1}, "
        f"trimmed to pre-target entries):\n{context_text or '(no context available before insertion)'}"
    )

    dynamic_lines = [
        "Dynamic directives (to apply after the context):",
        f"- Start index for the JSON output: {selection.target_index}.",
        f"- Personas seen so far: {persona_text or '(none)' }.",
        "- Use natural, extempore board dialogue rather than bullet points.",
        "- Craft the target so that later reactions could satisfy the requested importance.",
        f"- Requested label for the target (applied automatically after generation): importance='{selection.importance}'.",
        "- Keep this entry aligned with the following definitions:",
        f"- Target valence: {FIRST_PASSAGE_VALENCE_DEFINITIONS[selection.first_passage_valence]}",
        IMPORTANCE_DEFINITIONS[selection.importance],
    ]

    return static_instructions + "\n\n" + context_section + "\n\n" + "\n".join(dynamic_lines) + "\n"


def _format_followup_context(
    selection: TranscriptSelection, target_entry: Dict[str, Any]
) -> str:
    context_end = min(selection.target_index - 1, selection.window_end)
    leading_lines = _format_context(selection.entries, selection.window_start, context_end)
    target_speaker = target_entry.get("speaker", "?")
    target_content = str(target_entry.get("content", "")).strip()
    target_meta = (
        f" [importance={selection.importance}; response_valence_triggered={selection.response_valence}]"
    )
    target_line = f"{selection.target_index}: {target_speaker}: {target_content}{target_meta}"
    return "\n".join([line for line in [leading_lines, target_line] if line])


def _build_user_prompt_followups(
    selection: TranscriptSelection, target_entry: Dict[str, Any]
) -> str:
    persona_pool = sorted({e.get("speaker", "?") for e in selection.entries} | {target_entry.get("speaker", "?")})
    persona_text = ", ".join(persona_pool)
    target_content = str(target_entry.get("content", "")).strip()
    target_excerpt = target_content if len(target_content) <= 240 else target_content[:240] + "…"

    static_instructions = (
        "Generate the four passages immediately after the provided target, continuing the conversation naturally.\n"
        "Return JSON only with keys 'start_index' (int) and 'entries' (list). Each entry needs 'speaker' and 'content'.\n"
        "Generate exactly FOUR entries starting at the next index.\n"
        "Do not include any prose or commentary outside the JSON object.\n\n"
        "Review the context window first, then apply the dynamic directives at the end."
    )

    context_section = (
        f"Context window with target inserted (aligned interval {selection.window_start}-{selection.window_start + WINDOW_SIZE - 1}, "
        f"trimmed to pre-target entries plus the target):\n{_format_followup_context(selection, target_entry) or '(no context available before insertion)'}"
    )

    dynamic_lines = [
        "Dynamic directives (to apply after the context):",
        f"- Follow-up start index: {selection.target_index + 1}. Window anchors at {selection.window_start}.",
        "- Ensure these four responses reflect and illustrate the requested importance and response valence of the target.",
        f"- Personas seen so far: {persona_text or '(none)' }.",
        "- Use natural, extempore board dialogue rather than bullet points.",
        f"- Requested labels for the target: importance='{selection.importance}', response_valence_triggered='{selection.response_valence}'.",
        "- Apply only these label definitions while writing the follow-ups:",
        IMPORTANCE_DEFINITIONS[selection.importance],
        RESPONSE_VALENCE_DEFINITIONS[selection.response_valence],
        _build_valence_directive(
            selection.first_passage_valence, selection.response_valence, selection.importance
        ),
        f"- React directly to this target passage: \"{target_excerpt}\".",
    ]

    return static_instructions + "\n\n" + context_section + "\n\n" + "\n".join(dynamic_lines) + "\n"


def _call_model(
    messages: List[Dict[str, str]],
    *,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    start_index: int,
    expected_entries: int,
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
        base_entry = {
            "speaker": "Synthetic Speaker",
            "content": "Placeholder generated content.",
        }
        return {
            "start_index": start_index,
            "entries": [base_entry.copy() for _ in range(expected_entries)],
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
    importance, response_valence = _choose_labels(rng)
    first_passage_valence = _choose_first_passage_valence(rng)
    return TranscriptSelection(
        path=transcript_path,
        entries=entries,
        target_index=target_index,
        window_start=window_start,
        window_end=min(window_end, len(entries) - 1),
        importance=importance,
        response_valence=response_valence,
        first_passage_valence=first_passage_valence,
    )


def _strip_annotations(entry: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = dict(entry)
    cleaned.pop("importance", None)
    cleaned.pop("response_valence_triggered", None)
    return cleaned


def _prepare_annotation_entries(
    selection: TranscriptSelection,
    target_result: Dict[str, Any],
    followup_result: Dict[str, Any],
) -> Dict[str, Any]:
    start_index = int(target_result.get("start_index", selection.target_index))
    target_entries = target_result.get("entries", [])
    followup_entries = followup_result.get("entries", [])

    if not isinstance(target_entries, list) or not target_entries:
        raise ValueError("Target generation returned no entries.")

    prepared_entries: List[Dict[str, Any]] = []
    all_entries = list(target_entries) + list(followup_entries)

    for offset, entry in enumerate(all_entries):
        sanitized_entry = _strip_annotations(entry)
        if offset == 0:
            sanitized_entry["importance"] = selection.importance
            sanitized_entry["response_valence_triggered"] = selection.response_valence
        prepared_entries.append(
            {
                "insert_index": start_index + offset,
                "is_annotated": offset == 0,
                "entry": sanitized_entry,
            }
        )

    return {
        "base_file": selection.path.name,
        "window_start": selection.window_start,
        "window_end": selection.window_end,
        "requested_importance": selection.importance,
        "requested_response_valence": selection.response_valence,
        "requested_first_passage_valence": selection.first_passage_valence,
        "requested_entries": len(prepared_entries),
        "entries": prepared_entries,
    }


def _generate_annotation(
    transcript_options: Sequence[Path],
    args: argparse.Namespace,
    seed: int,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    transcript_path = rng.choice(transcript_options)
    selection = _prepare_selection(transcript_path, rng)

    target_messages = [
        {"role": "system", "content": _build_target_system_prompt()},
        {"role": "user", "content": _build_user_prompt_target(selection)},
    ]

    target_result = _call_model(
        target_messages,
        api_key=args.api_key,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        start_index=selection.target_index,
        expected_entries=1,
        dry_run=args.dry_run,
        debug=args.debug,
    )

    target_entries = target_result.get("entries", [])
    if not isinstance(target_entries, list) or not target_entries:
        raise ValueError("Target generation returned no entries.")
    target_entry = target_entries[0]

    followup_messages = [
        {"role": "system", "content": _build_followup_system_prompt()},
        {"role": "user", "content": _build_user_prompt_followups(selection, target_entry)},
    ]

    followup_result = _call_model(
        followup_messages,
        api_key=args.api_key,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        start_index=selection.target_index + 1,
        expected_entries=4,
        dry_run=args.dry_run,
        debug=args.debug,
    )

    return _prepare_annotation_entries(selection, target_result, followup_result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate importance/valence annotated transcript additions.")
    parser.add_argument(
        "--transcripts-dir",
        type=Path,
        default=DEFAULT_TRANSCRIPTS_DIR,
        help="Directory containing base transcripts (default: generated_transcripts/simple_runs)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Where to write annotation JSON files.",
    )
    parser.add_argument(
        "--api-key",
        dest="api_key",
        default=os.getenv("OPENROUTER_API_KEY", ""),
        help="OpenRouter API key (defaults to OPENROUTER_API_KEY env var)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name for OpenRouter chat completions.")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Max tokens for generation.")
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

    annotation_groups: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_generate_annotation, options, args, seeds[idx]): idx
            for idx in range(args.count)
        }

        for future in as_completed(futures):
            idx = futures[future]
            try:
                generated_entries = future.result()
                annotation_groups.append(generated_entries)
                print(
                    f"✅ [{idx + 1}/{args.count}] Generated {len(generated_entries.get('entries', []))} entry(ies)"
                )
            except Exception as exc:
                print(f"❌ [{idx + 1}/{args.count}] Task failed: {exc}")

    if not annotation_groups:
        raise SystemExit("No annotations were generated.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    output_path = args.output_dir / f"annotations_{timestamp}.json"
    payload = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "annotation_count": len(annotation_groups),
        "annotations": annotation_groups,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"📄 Saved combined annotations to {output_path}")


if __name__ == "__main__":
    main()
