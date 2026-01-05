#!/usr/bin/env python3
"""
Lightweight transcript generation pipeline.

This pipeline skips template generation and annotations, producing raw dialog only.
It relies on the model to select speakers and implicitly advance through agenda items
once 15 utterances have been completed for a given agenda topic. Generation occurs
in batches of five entries with only ``speaker`` and ``content`` fields.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import requests

DATA_PATH = Path("boards_and_agendas.json")
OUTPUT_DIR = Path("generated_transcripts") / "simple_runs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "gpt-5-mini"
TEMPERATURE = 0.6
MAX_TOKENS = 4096
REQUEST_TIMEOUT = 120

BATCH_SIZE = 5
ENTRIES_PER_AGENDA = 15


@dataclass
class BoardContext:
    board_id: str
    personas: List[Dict[str, Any]]
    agenda: List[str]


# ------------------ Data loading helpers ------------------


def load_boards_and_agendas(path: Path = DATA_PATH) -> Tuple[Dict[str, List[Dict[str, Any]]], List[List[str]]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    boards = data.get("boards") or {}
    agendas = data.get("agendas") or []
    if not boards or not agendas:
        raise ValueError("boards_and_agendas.json is missing boards or agendas data")
    return boards, agendas


def select_board_and_agenda(index: int, boards: Dict[str, List[Dict[str, Any]]], agendas: List[List[str]]) -> BoardContext:
    board_ids = sorted(boards.keys())
    board_id = board_ids[index % len(board_ids)]
    agenda = agendas[index % len(agendas)]
    return BoardContext(board_id=board_id, personas=boards[board_id], agenda=agenda)


# ------------------ Prompt construction ------------------


def build_system_prompt(ctx: BoardContext) -> str:
    persona_lines = []
    for p in ctx.personas:
        persona_lines.append(
            f"- {p.get('name')}: {p.get('description')}"
        )

    agenda_lines = [f"{i+1}. {item}" for i, item in enumerate(ctx.agenda)]

    return (
        "You are writing a realistic transcript of a bank board meeting. "
        "Use only the provided personas to choose speakers. Keep comments natural, extempore, and conversational. Target 40-250 words per response. Dialogue should be mostly high level and non-technical."
        "Advance through the agenda items in order. After 15 total remarks on a given agenda item, shift to the next item. "
        "Generate responses in batches of five entries. Return ONLY JSON with an 'entries' array of exactly 5 objects, each with keys 'speaker' and 'content'.\n\n"
        "Personas:\n"
        + "\n".join(persona_lines)
        + "\n\nAgenda:\n"
        + "\n".join(agenda_lines)
    )


def format_context_snippet(entries: Iterable[Dict[str, str]], limit: int = 8) -> str:
    snippet_lines = []
    for e in list(entries)[-limit:]:
        speaker = e.get("speaker", "?")
        content = e.get("content", "").strip()
        snippet_lines.append(f"{speaker}: {content}")
    return "\n".join(snippet_lines) if snippet_lines else "(no prior dialog)"


def build_user_prompt(ctx: BoardContext, transcript: List[Dict[str, str]], agenda_index: int, agenda_progress: int) -> str:
    agenda_item = ctx.agenda[agenda_index]
    completed = agenda_progress
    context_snippet = format_context_snippet(transcript, limit=8)

    return (
        f"Continue the transcript for the board meeting. Current agenda item: '{agenda_item}'. "
        f"{completed} of {ENTRIES_PER_AGENDA} remarks have been made for this topic; automatically move to the next agenda item once you reach {ENTRIES_PER_AGENDA}. "
        f"Generate the next {BATCH_SIZE} entries, only 'speaker' and 'content'. "
        "Keep the flow coherent without repeating the exact same point.\n\n"
        f"Recent context:\n{context_snippet}\n\n"
        "Return only valid JSON with an 'entries' list of exactly five objects."
    )


# ------------------ API call ------------------


def call_model(messages: List[Dict[str, str]], api_key: str, dry_run: bool = False) -> List[Dict[str, str]]:
    if dry_run:
        # Produce synthetic entries for testing without network calls
        return [
            {
                "speaker": f"Synthetic Speaker {i+1}",
                "content": f"Placeholder content for entry {i+1}."
            }
            for i in range(BATCH_SIZE)
        ]

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": MODEL,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "messages": messages,
        "response_format": {"type": "json_object"},
    }

    resp = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    entries = parsed.get("entries")
    if not isinstance(entries, list) or len(entries) != BATCH_SIZE:
        raise ValueError("Model response missing expected five entries")
    return entries


# ------------------ Generation loop ------------------


def generate_transcript(ctx: BoardContext, api_key: str, dry_run: bool = False) -> Dict[str, Any]:
    transcript: List[Dict[str, str]] = []
    agenda_index = 0
    agenda_progress = 0

    system_prompt = build_system_prompt(ctx)

    while agenda_index < len(ctx.agenda):
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": build_user_prompt(
                    ctx=ctx,
                    transcript=transcript,
                    agenda_index=agenda_index,
                    agenda_progress=agenda_progress,
                ),
            },
        ]

        batch_entries = call_model(messages, api_key=api_key, dry_run=dry_run)
        transcript.extend(batch_entries)
        agenda_progress += len(batch_entries)

        if agenda_progress >= ENTRIES_PER_AGENDA:
            agenda_index += 1
            agenda_progress = 0

    return {
        "board": ctx.board_id,
        "agenda": ctx.agenda,
        "entries": transcript,
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "batch_size": BATCH_SIZE,
        "entries_per_agenda": ENTRIES_PER_AGENDA,
    }


# ------------------ Orchestration ------------------


def process_single_meeting(index: int, api_key: str, boards: Dict[str, List[Dict[str, Any]]], agendas: List[List[str]], dry_run: bool = False) -> Path:
    ctx = select_board_and_agenda(index, boards, agendas)
    print(f"▶ Generating meeting {index+1}: board={ctx.board_id}, agenda_len={len(ctx.agenda)}")
    meeting_data = generate_transcript(ctx, api_key=api_key, dry_run=dry_run)

    ts = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    out_path = OUTPUT_DIR / f"{ctx.board_id}_simple_{ts}_{index:03d}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(meeting_data, f, ensure_ascii=False, indent=2)
    print(f"✅ Saved: {out_path.name}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate lightweight transcripts without annotations.")
    parser.add_argument("--count", type=int, default=5, help="Number of meetings to generate")
    parser.add_argument("--workers", type=int, default=2, help="Parallel workers")
    parser.add_argument(
        "--api-key",
        dest="api_key",
        default=os.getenv("OPENROUTER_API_KEY", ""),
        help="OpenRouter API key (defaults to OPENROUTER_API_KEY env var)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Skip API calls and emit synthetic entries")
    args = parser.parse_args()

    if not args.dry_run and not args.api_key:
        raise SystemExit("OpenRouter API key is required. Set --api-key or OPENROUTER_API_KEY env var.")

    boards, agendas = load_boards_and_agendas()

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                process_single_meeting,
                idx,
                args.api_key,
                boards,
                agendas,
                args.dry_run,
            )
            for idx in range(args.count)
        ]

        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as exc:
                print(f"❌ generation failed: {exc}")


if __name__ == "__main__":
    main()
