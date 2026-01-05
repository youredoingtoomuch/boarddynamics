#!/usr/bin/env python3
"""
Convert raw transcripts into structured meeting minutes via OpenRouter API calls.

Processes JSONs in generated_transcripts/raw_transcripts with schema like:
{
  "board": "board_4",
  "agenda_index": 0,
  "agenda_items": [...],
  "board_members": [...],
  "transcript": [
    {"index": 0, "speaker": "...", "agenda": "...", "content": "...", ...},
    ...
  ]
}

Requested changes:
1) Read from generated_transcripts/raw_transcripts
2) Use model google/gemini-3-flash-preview with 20 parallel workers
3) Write to generated_transcripts/minutes_transcripts
4) Automate retry for failed generations (HTTP + invalid JSON/wrong shape)

Output format per file:
{
  "source_file": "...",
  "board": "...",
  "agenda_index": 0,
  "agenda_item": "...",
  "minutes": [
    {"index": 0, "speaker": "...", "agenda": "...", "minute": "..."},
    ...
  ],
  "generated_at": "...Z",
  "model": "google/gemini-3-flash-preview",
  "batch_size": 5
}
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime
from json import JSONDecodeError
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

# -------------------------
# Config
# -------------------------
BATCH_SIZE = 5
MODEL = "google/gemini-3-flash-preview"
TEMPERATURE = 0.1
MAX_TOKENS = 2000
REQUEST_TIMEOUT = 120

DEFAULT_WORKERS = 20

SOURCE_DIR = Path("generated_transcripts") / "raw_transcripts"
OUTPUT_DIR = Path("generated_transcripts") / "minutes_transcripts"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# OpenRouter structured output guard (some models may ignore; we still validate)
USE_STRUCTURED_OUTPUTS = False

# Retries (two layers: HTTP + generation/shape)
HTTP_MAX_RETRIES = 6
GEN_MAX_RETRIES = 6

RETRY_BASE_DELAY = 1.0   # seconds
RETRY_MAX_DELAY = 30.0   # cap backoff
RETRY_JITTER = 0.25      # +/- 25% jitter

RETRY_ON_STATUS: Set[int] = {408, 409, 425, 429, 500, 502, 503, 504}

SYSTEM_PROMPT = (
    "You are an expert corporate secretary turning raw board-meeting dialogue into concise "
    "meeting minutes. Maintain chronological order; capture decisions, actions, follow-ups, "
    "owners, timelines, thresholds, and risks when present. Paraphrase—do not copy verbatim. "
    "Write in clear, compact minute style. "
    "You must respond with a single valid JSON object of the form "
    "{\"minutes\": [\"...\"]} and nothing else."
)

# -------------------------
# Helpers
# -------------------------
def sleep_backoff(attempt: int) -> None:
    """
    Exponential backoff with jitter.
    attempt: 1-based attempt number
    """
    delay = min(RETRY_MAX_DELAY, RETRY_BASE_DELAY * (2 ** (attempt - 1)))
    jitter_factor = 1.0 + random.uniform(-RETRY_JITTER, RETRY_JITTER)
    time.sleep(max(0.0, delay * jitter_factor))


def load_json(path: Path, retries: int = 2, retry_delay: float = 1.0) -> Dict[str, Any]:
    """Load JSON with retries (useful for transient flush/write issues)."""
    for attempt in range(retries + 1):
        try:
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError as exc:
            if attempt < retries:
                print(
                    f"⚠️ Could not parse {path.name} ({exc}); "
                    f"retrying {attempt + 1}/{retries} after {retry_delay}s..."
                )
                time.sleep(retry_delay)
                continue
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc


def chunk_list(items: List[Dict[str, Any]], size: int = BATCH_SIZE) -> Iterable[List[Dict[str, Any]]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def format_transcript_entries(entries: Iterable[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for e in entries:
        idx = e.get("index", "?")
        speaker = e.get("speaker", "?")
        agenda = e.get("agenda", "")
        content = (e.get("content") or "").strip()
        if agenda:
            lines.append(f"- [{idx}] {speaker} ({agenda}): {content}")
        else:
            lines.append(f"- [{idx}] {speaker}: {content}")
    return "\n".join(lines)


def format_previous_minutes(minutes: List[Dict[str, Any]], limit: int = 10) -> str:
    if not minutes:
        return "(no prior minutes)"
    tail = minutes[-limit:]
    out: List[str] = []
    for m in tail:
        idx = m.get("index", "?")
        spk = m.get("speaker", "?")
        minute = (m.get("minute") or "").strip()
        out.append(f"- [{idx}] {spk}: {minute}")
    return "\n".join(out)


def response_format_payload() -> Dict[str, Any]:
    if USE_STRUCTURED_OUTPUTS:
        return {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "minutes_response",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "minutes": {"type": "array", "items": {"type": "string"}}
                        },
                        "required": ["minutes"],
                        "additionalProperties": False,
                    },
                },
            }
        }
    return {"response_format": {"type": "json_object"}}


def post_with_retries(
    *,
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout: int,
    max_retries: int = HTTP_MAX_RETRIES,
) -> Dict[str, Any]:
    """
    POST with retries on transient failures:
    - timeouts / connection errors
    - HTTP in RETRY_ON_STATUS (429, 5xx, etc)
    Respects Retry-After when present.
    """
    last_err: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)

            if resp.status_code in RETRY_ON_STATUS:
                ra = resp.headers.get("Retry-After")
                if ra:
                    try:
                        ra_s = float(ra)
                        time.sleep(min(RETRY_MAX_DELAY, max(0.0, ra_s)))
                    except Exception:
                        sleep_backoff(attempt)
                else:
                    sleep_backoff(attempt)
                continue

            resp.raise_for_status()
            return resp.json()

        except (requests.Timeout, requests.ConnectionError) as exc:
            last_err = exc
            if attempt >= max_retries:
                break
            sleep_backoff(attempt)
            continue
        except requests.HTTPError as exc:
            # Non-retryable HTTP status
            last_err = exc
            break
        except Exception as exc:
            last_err = exc
            if attempt >= max_retries:
                break
            sleep_backoff(attempt)
            continue

    raise RuntimeError(f"OpenRouter request failed after {max_retries} attempts: {last_err}") from last_err


def extract_header_fields(data: Dict[str, Any]) -> Dict[str, Any]:
    board = data.get("board")
    agenda_index = data.get("agenda_index")
    agenda_items = data.get("agenda_items") or []
    agenda_item = None
    if isinstance(agenda_index, int) and isinstance(agenda_items, list):
        if 0 <= agenda_index < len(agenda_items):
            agenda_item = agenda_items[agenda_index]
    return {"board": board, "agenda_index": agenda_index, "agenda_item": agenda_item}


def validate_and_get_transcript(data: Dict[str, Any], path: Path) -> List[Dict[str, Any]]:
    transcript = data.get("transcript")
    if not isinstance(transcript, list):
        raise ValueError(f"{path.name}: missing/invalid 'transcript' list")

    cleaned: List[Dict[str, Any]] = []
    for e in transcript:
        if not isinstance(e, dict):
            continue
        speaker = e.get("speaker")
        content = e.get("content")
        if speaker is None or content is None:
            continue
        cleaned.append(e)

    if not cleaned:
        raise ValueError(f"{path.name}: transcript list has no valid entries with speaker+content")

    return cleaned


def call_minutes_api_once(
    transcript_chunk: List[Dict[str, Any]],
    previous_minutes: List[Dict[str, Any]],
    api_key: str,
    dry_run: bool = False,
) -> List[str]:
    """
    Single attempt to generate minutes for a chunk (no retries here).
    Raises RuntimeError on invalid JSON/wrong shape to allow upper layer retries.
    """
    if dry_run:
        return [
            f"[DRY RUN] Minute for [{e.get('index', '?')}] {e.get('speaker', '?')}"
            for e in transcript_chunk
        ]

    if not api_key:
        raise SystemExit("OpenRouter API key required unless --dry-run is set (OPENROUTER_API_KEY).")

    user_prompt = (
        "Task: Convert each passage into a concise meeting-minutes bullet.\n"
        "Rules:\n"
        f"- Return EXACTLY {len(transcript_chunk)} bullets (one per passage), in the SAME order.\n"
        "- paraphrase the important facets of the comment with a special focus on key point, decision, follow-up, and agreement/challenge. Incorporate names when important.\n"
        "- target 30-50 words for each bullet. \n\n"
        f"Previous minutes (context):\n{format_previous_minutes(previous_minutes)}\n\n"
        f"New passages ({len(transcript_chunk)}):\n{format_transcript_entries(transcript_chunk)}\n\n"
        "Respond ONLY with JSON in this exact shape:\n"
        "{\n"
        "  \"minutes\": [\n"
        "    \"...\",\n"
        "    \"...\"\n"
        "  ]\n"
        "}\n"
        "No markdown. No extra keys. No extra text."
    )

    payload: Dict[str, Any] = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        **response_format_payload(),
    }

    data = post_with_retries(
        url=OPENROUTER_URL,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        payload=payload,
        timeout=REQUEST_TIMEOUT,
        max_retries=HTTP_MAX_RETRIES,
    )

    choice = data["choices"][0]
    finish_reason = choice.get("finish_reason")
    content = choice["message"]["content"]

    if finish_reason == "length":
        raise RuntimeError(
            "Model output truncated (finish_reason=length). "
            "Increase MAX_TOKENS or reduce batch size."
        )

    try:
        parsed = json.loads(content)
    except JSONDecodeError as exc:
        print("\n=== RAW MODEL OUTPUT (invalid JSON) ===")
        print(content)
        print("=== END RAW OUTPUT ===\n")
        raise RuntimeError(f"Model did not return valid JSON: {exc}") from exc

    minutes = parsed.get("minutes")
    if not isinstance(minutes, list):
        raise RuntimeError("Model response missing 'minutes' list.")
    if len(minutes) != len(transcript_chunk):
        raise RuntimeError(f"Model returned {len(minutes)} minutes but expected {len(transcript_chunk)}.")

    return [str(m).strip() for m in minutes]


def call_minutes_api_with_retries(
    transcript_chunk: List[Dict[str, Any]],
    previous_minutes: List[Dict[str, Any]],
    api_key: str,
    dry_run: bool = False,
) -> List[str]:
    """
    Retries generation failures (invalid JSON / wrong count / truncation, etc).
    """
    last_exc: Optional[Exception] = None
    for attempt in range(1, GEN_MAX_RETRIES + 1):
        try:
            return call_minutes_api_once(transcript_chunk, previous_minutes, api_key, dry_run=dry_run)
        except Exception as exc:
            last_exc = exc
            if attempt >= GEN_MAX_RETRIES:
                break
            sleep_backoff(attempt)
    raise RuntimeError(f"Chunk generation failed after {GEN_MAX_RETRIES} attempts: {last_exc}") from last_exc


def process_one_file(
    path: Path,
    output_dir: Path,
    api_key: str,
    dry_run: bool = False,
    overwrite: bool = False,
    read_retries: int = 2,
    read_retry_delay: float = 1.0,
) -> Optional[Path]:
    """
    Process a single raw transcript file -> minutes JSON file.
    Returns output path if written, else None if skipped.
    """
    out_path = output_dir / f"{path.stem}_minutes.json"
    if out_path.exists() and not overwrite:
        return None

    data = load_json(path, retries=read_retries, retry_delay=read_retry_delay)
    header = extract_header_fields(data)
    transcript = validate_and_get_transcript(data, path)

    minutes_rows: List[Dict[str, Any]] = []

    for chunk in chunk_list(transcript, size=BATCH_SIZE):
        chunk_minutes = call_minutes_api_with_retries(chunk, minutes_rows, api_key=api_key, dry_run=dry_run)
        for entry, minute_text in zip(chunk, chunk_minutes):
            minutes_rows.append(
                {
                    "index": entry.get("index"),
                    "speaker": entry.get("speaker", "?"),
                    "agenda": entry.get("agenda"),
                    "minute": minute_text,
                }
            )

    output = {
        "source_file": path.name,
        "board": header["board"],
        "agenda_index": header["agenda_index"],
        "agenda_item": header["agenda_item"],
        "minutes": minutes_rows,
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "model": MODEL,
        "batch_size": BATCH_SIZE,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    return out_path


# -------------------------
# Main
# -------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert raw_transcripts JSON files into minutes via OpenRouter."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=SOURCE_DIR,
        help="Directory containing raw transcripts (default: generated_transcripts/raw_transcripts)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory to write minutes files (default: generated_transcripts/minutes_transcripts)",
    )
    parser.add_argument(
        "--api-key",
        dest="api_key",
        default=os.getenv("OPENROUTER_API_KEY", ""),
        help="OpenRouter API key (falls back to OPENROUTER_API_KEY env var)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Skip API calls and emit placeholder minutes.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate even if output exists.")
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Parallel workers (default: {DEFAULT_WORKERS})",
    )
    parser.add_argument(
        "--read-retries",
        type=int,
        default=2,
        help="Retry count for transient JSON parse errors when reading files (default: 2)",
    )
    parser.add_argument(
        "--read-retry-delay",
        type=float,
        default=1.0,
        help="Delay in seconds between JSON parse retries when reading files (default: 1.0)",
    )

    args = parser.parse_args()

    if not args.source_dir.exists():
        raise SystemExit(f"Source directory not found: {args.source_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(args.source_dir.glob("*.json"))
    if not paths:
        raise SystemExit(f"No .json files found in: {args.source_dir}")

    # Filter to process
    to_process: List[Path] = []
    for p in paths:
        out_p = args.output_dir / f"{p.stem}_minutes.json"
        if out_p.exists() and not args.overwrite:
            print(f"⏩ Skipping {p.name} (minutes already exist)")
            continue
        to_process.append(p)

    if not to_process:
        print("No transcripts to process (all outputs exist and --overwrite not set).")
        return

    print(f"Processing {len(to_process)} file(s) with {args.workers} workers using {MODEL}...")
    failures = 0

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        future_to_path = {
            ex.submit(
                process_one_file,
                p,
                args.output_dir,
                api_key=args.api_key,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
                read_retries=args.read_retries,
                read_retry_delay=args.read_retry_delay,
            ): p
            for p in to_process
        }

        for fut in as_completed(future_to_path):
            p = future_to_path[fut]
            try:
                saved = fut.result()
                if saved is None:
                    print(f"⏩ Skipped {p.name}")
                else:
                    print(f"✅ Saved minutes to {saved}")
            except Exception as exc:
                failures += 1
                print(f"❌ Failed {p.name}: {exc}")

    if failures:
        raise SystemExit(f"Done with {failures} failure(s).")
    print("Done.")


if __name__ == "__main__":
    main()
