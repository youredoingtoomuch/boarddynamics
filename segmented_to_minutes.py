#!/usr/bin/env python3
"""
Convert segmented transcript annotations into minute-style entries via API calls.

This script mirrors the minute generation flow from ``to_minutes.py`` while
respecting the segmented annotation metadata produced by:
- ``orchestrate_importance_valence_annotations.py``
- ``orchestrate_expertise_topic_annotations.py``
- ``orchestrate_redundancy_focus_annotations.py``

For each annotated insertion, it:
- Loads the base transcript's minutes file.
- Provides up to six prior minute entries (from ``window_start`` through the
  position immediately before ``insert_index``) as contextual grounding.
- Calls the model to generate minute text for the new transcript passages.
- For importance/valence annotations, it generates minutes for both the target
  passage and its four follow-up comments.

Outputs are saved alongside the source annotation files with a ``_minutes``
suffix, preserving the original metadata and adding generated minute entries
and the context minutes used.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple
from json import JSONDecodeError

import requests
from requests.exceptions import ChunkedEncodingError, ConnectionError, ReadTimeout

MODEL = "google/gemini-3-flash-preview"
TEMPERATURE = 0.1
MAX_TOKENS = 2000
REQUEST_TIMEOUT = 120
CONTEXT_LIMIT = 6
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

USE_STRUCTURED_OUTPUTS = False
HTTP_MAX_RETRIES = 6
GEN_MAX_RETRIES = 6
RETRY_BASE_DELAY = 1.0
RETRY_MAX_DELAY = 30.0
RETRY_JITTER = 0.25

ANNOTATION_DIRS = [
    Path("generated_transcripts") / "importance_valence_annotations",
    Path("generated_transcripts") / "expertise_topic_annotations",
    Path("generated_transcripts") / "redundancy_focus_annotations",
]
MINUTES_DIR = Path("generated_transcripts") / "simple_runs_minutes"
OUTPUT_ROOT = Path("generated_transcripts") / "segmented_minutes"

SYSTEM_PROMPT = (
    "You are an expert corporate secretary turning raw board-meeting dialogue into concise "
    "meeting minutes. Maintain chronological order; capture decisions, actions, follow-ups, "
    "owners, timelines, thresholds, and risks when present. Paraphrase—do not copy verbatim. "
    "Write in clear, compact minute style. "
    "You must respond with a single valid JSON object of the form "
    "{\"minutes\": [\"...\"]} and nothing else."
)


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _sleep_backoff(attempt: int) -> None:
    delay = min(RETRY_MAX_DELAY, RETRY_BASE_DELAY * (2 ** (attempt - 1)))
    jitter_factor = 1.0 + random.uniform(-RETRY_JITTER, RETRY_JITTER)
    time.sleep(max(0.0, delay * jitter_factor))


def _load_minutes(base_file: str, minutes_dir: Path) -> List[Dict[str, Any]]:
    minutes_path = minutes_dir / f"{Path(base_file).stem}_minutes.json"
    if not minutes_path.exists():
        raise FileNotFoundError(f"Minutes file not found for {base_file}: {minutes_path}")
    data = _load_json(minutes_path)
    minutes = data.get("minutes")
    if not isinstance(minutes, list):
        raise ValueError(f"Minutes file {minutes_path} missing 'minutes' list")
    return minutes


def _response_format_payload() -> Dict[str, Any]:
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


def _format_previous_minutes(minutes: Sequence[Dict[str, Any]]) -> str:
    if not minutes:
        return "(no prior minutes)"
    return "\n".join(
        f"- {m.get('speaker', '?')}: {m.get('minute', '')}" for m in minutes
    )


def _format_entries(entries: Iterable[Dict[str, Any]]) -> str:
    lines = []
    for entry in entries:
        speaker = entry.get("speaker", "?")
        content = str(entry.get("content", "")).strip()
        segment_idx = entry.get("segment_idx")
        prefix = f"[{segment_idx}] " if segment_idx is not None else ""
        lines.append(f"- {prefix}{speaker}: {content}")
    return "\n".join(lines)


def _select_context_minutes(
    minutes: Sequence[Dict[str, Any]], window_start: int, insert_index: int, limit: int
) -> List[Dict[str, Any]]:
    context: List[Dict[str, Any]] = []
    start = max(window_start, 0)
    end = max(min(insert_index, len(minutes)), 0)
    for idx in range(start, end):
        m = minutes[idx]
        context.append({"index": idx, **m})
    return context[-limit:]


def _call_minutes_api(
    transcript_chunk: List[Dict[str, Any]],
    previous_minutes: List[Dict[str, Any]],
    api_key: str,
    *,
    base_file: str = "",
    annotation_label: str = "",
    dry_run: bool = False,
) -> Tuple[List[str], List[str]]:
    warnings: List[str] = []

    if dry_run:
        return (
            [
                f"[DRY RUN] {entry.get('speaker', '?')}: summarized passage {i + 1}"
                for i, entry in enumerate(transcript_chunk)
            ],
            warnings,
        )

    if not api_key:
        raise SystemExit("OpenRouter API key is required unless --dry-run is set.")

    user_prompt = (
        "Task: Convert each passage into a concise meeting-minutes bullet.\n"
        "Rules:\n"
        f"- Return EXACTLY {len(transcript_chunk)} bullets (one per passage), in the SAME order.\n"
        "- paraphrase the important facets of the comment with a special focus on key point, decision, follow-up, and agreement/challenge. Incorporate names when important.\n"
        "- target 30-50 words for each bullet. \n\n"
        f"Previous minutes (context):\n{_format_previous_minutes(previous_minutes)}\n\n"
        f"New passages ({len(transcript_chunk)}):\n{_format_entries(transcript_chunk)}\n\n"
        "Respond ONLY with JSON in this exact shape:\n"
        "{\n"
        "  \"minutes\": [\n"
        "    \"...\",\n"
        "    \"...\"\n"
        "  ]\n"
        "}\n"
        "No markdown. No extra keys. No extra text."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    payload: Dict[str, Any] = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "messages": messages,
        "temperature": TEMPERATURE,
        **_response_format_payload(),
    }

    def _request_minutes() -> List[Any]:
        retry_context = base_file or "(unknown base file)"
        if annotation_label:
            retry_context = f"{retry_context}, annotation={annotation_label}"

        retryable_errors = (ChunkedEncodingError, ReadTimeout, ConnectionError)

        print(
            "→ Requesting minutes: base="
            f"{base_file or '(unknown base file)'} "
            f"label={annotation_label or '(none)'} "
            f"passages={len(transcript_chunk)}"
        )

        for attempt in range(1, HTTP_MAX_RETRIES + 1):
            try:
                response = requests.post(
                    OPENROUTER_URL,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                    },
                    json=payload,
                    timeout=REQUEST_TIMEOUT,
                )

                if not response.ok:
                    print("\n=== OpenRouter error ===")
                    print("HTTP:", response.status_code)
                    print(
                        "Headers:",
                        {
                            k: v
                            for k, v in response.headers.items()
                            if k.lower()
                            in {
                                "x-request-id",
                                "x-ratelimit-remaining",
                                "x-ratelimit-limit",
                            }
                        },
                    )
                    print("Body:", response.text[:8000])
                    print("Context:", base_file, annotation_label)
                    print("Previous minutes used:", len(previous_minutes))
                    print(
                        "New passage speakers:",
                        [entry.get("speaker") for entry in transcript_chunk],
                    )
                    print(
                        "New passages preview:",
                        [str(entry.get("content", ""))[:200] for entry in transcript_chunk],
                    )
                    print("=== end OpenRouter error ===\n")

                response.raise_for_status()

                data = response.json()
                choice = data["choices"][0]
                finish_reason = choice.get("finish_reason")
                content = choice["message"]["content"]

                if finish_reason == "length":
                    raise RuntimeError("Model output truncated (finish_reason=length)")

                try:
                    parsed = json.loads(content)
                except JSONDecodeError as exc:
                    print("\n=== RAW MODEL OUTPUT (invalid JSON) ===")
                    print(content)
                    print("=== END RAW OUTPUT ===\n")
                    raise RuntimeError(f"Model did not return valid JSON: {exc}") from exc

                minutes_response = parsed.get("minutes")
                if not isinstance(minutes_response, list):
                    raise ValueError("Model response missing 'minutes' list")
                return minutes_response
            except retryable_errors as exc:
                if attempt == HTTP_MAX_RETRIES:
                    warning_msg = (
                        f"Transport error ({type(exc).__name__}) during minutes request for {retry_context}; "
                        "exhausted retry attempts."
                    )
                    warnings.append(warning_msg)
                    print(f"⚠️ {warning_msg}")
                    raise

                warning_msg = (
                    f"Transport error ({type(exc).__name__}) during minutes request for {retry_context}; "
                    f"retrying attempt {attempt + 1}/{HTTP_MAX_RETRIES} after backoff."
                )
                warnings.append(warning_msg)
                print(f"⚠️ {warning_msg}")
                _sleep_backoff(attempt)

    def _merge_extra_minutes(minutes_response: List[Any], expected: int) -> List[str]:
        truncated = [str(m) for m in minutes_response[: max(expected - 1, 0)]]
        merged_tail = " ".join(str(m) for m in minutes_response[expected - 1 :]).strip()
        if merged_tail:
            truncated.append(merged_tail)
        while len(truncated) < expected:
            truncated.append("[Placeholder] Missing minute after merging extra entries.")
        return [m.strip() for m in truncated[:expected]]

    def _reconcile_minutes(expected: int) -> List[str]:
        last_response: List[Any] | None = None

        for attempt in range(1, GEN_MAX_RETRIES + 1):
            minutes_response = _request_minutes()
            last_response = minutes_response

            if len(minutes_response) == expected:
                if attempt > 1:
                    warnings.append(
                        f"Resolved minutes length mismatch after {attempt} attempts."
                    )
                return [str(m).strip() for m in minutes_response]

            warning_prefix = (
                f"Model returned {len(minutes_response)} minutes but expected {expected}"
            )

            if attempt < GEN_MAX_RETRIES:
                warnings.append(
                    f"{warning_prefix}; retrying generation attempt {attempt + 1}/{GEN_MAX_RETRIES}."
                )
                _sleep_backoff(attempt)
                continue

            if len(minutes_response) > expected:
                extra = len(minutes_response) - expected
                warnings.append(
                    f"{warning_prefix}; truncated/merged {extra} extra minute entries."
                )
                return _merge_extra_minutes(minutes_response, expected)

            shortfall = expected - len(minutes_response)
            warnings.append(
                f"{warning_prefix}; padded {shortfall} placeholder minute(s) after retries."
            )
            padded = [str(m).strip() for m in minutes_response]
            placeholder = (
                f"[Placeholder] Shortfall of {shortfall} minute(s) after retry."
            )
            while len(padded) < expected:
                padded.append(placeholder)
            return padded

        # Fallback in case of unexpected flow
        return [str(m).strip() for m in last_response or []]

    expected_minutes = len(transcript_chunk)
    reconciled_minutes = _reconcile_minutes(expected_minutes)
    return reconciled_minutes, warnings


def _chunk_for_annotation(annotation: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[int]]:
    annotation_segment_idx = annotation.get("segment_idx")

    def _with_segment_idx(entry: Dict[str, Any]) -> Dict[str, Any]:
        if annotation_segment_idx is None or entry.get("segment_idx") is not None:
            return entry
        enriched = dict(entry)
        enriched["segment_idx"] = annotation_segment_idx
        return enriched

    if "entries" in annotation and isinstance(annotation["entries"], list):
        entries = annotation["entries"]
        chunk = [_with_segment_idx(item.get("entry", {})) for item in entries]
        insert_indices = [int(item.get("insert_index", annotation.get("window_start", 0))) for item in entries]
        return chunk, insert_indices

    if "entry" in annotation:
        return [_with_segment_idx(annotation.get("entry", {}))], [int(annotation.get("insert_index", 0))]

    raise ValueError("Annotation item missing 'entry' or 'entries' keys")


def _process_annotation(
    annotation: Dict[str, Any],
    base_file: str,
    base_minutes: List[Dict[str, Any]],
    api_key: str,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    window_start = int(annotation.get("window_start", 0))
    chunk, insert_indices = _chunk_for_annotation(annotation)
    context_minutes = _select_context_minutes(
        base_minutes, window_start, min(insert_indices), CONTEXT_LIMIT
    )
    generated_minutes, warnings = _call_minutes_api(
        chunk,
        context_minutes,
        api_key,
        base_file=base_file,
        annotation_label=f"window_start={window_start}, inserts={insert_indices}",
        dry_run=dry_run,
    )

    if "entries" in annotation and isinstance(annotation["entries"], list):
        minute_entries = []
        for minutes_text, item in zip(generated_minutes, annotation["entries"]):
            entry = item.get("entry", {})
            minute_entries.append(
                {
                    "insert_index": item.get("insert_index"),
                    "is_annotated": item.get("is_annotated"),
                    "speaker": entry.get("speaker", "?"),
                    "minute": minutes_text,
                    "topics_discussed": entry.get("topics_discussed"),
                    "segment_idx": entry.get("segment_idx", annotation.get("segment_idx")),
                    "transcript_entry": entry,
                }
            )
        prepared = {k: v for k, v in annotation.items() if k != "entries"}
        prepared["minute_entries"] = minute_entries
        prepared["context_minutes"] = context_minutes
        prepared["generated_count"] = len(minute_entries)
        if warnings:
            prepared["warnings"] = warnings
        return prepared

    entry = annotation.get("entry", {})
    prepared_single = {k: v for k, v in annotation.items() if k != "entry"}
    prepared_single.update(
        {
            "minute_entry": {
                "insert_index": annotation.get("insert_index"),
                "speaker": entry.get("speaker", "?"),
                "minute": generated_minutes[0],
                "topics_discussed": entry.get("topics_discussed"),
                "segment_idx": entry.get("segment_idx", annotation.get("segment_idx")),
                "transcript_entry": entry,
            },
            "context_minutes": context_minutes,
            "generated_count": 1,
        }
    )
    if warnings:
        prepared_single["warnings"] = warnings
    return prepared_single


def _gather_files(source_dirs: Sequence[Path]) -> List[Path]:
    files: List[Path] = []
    for directory in source_dirs:
        if directory.exists():
            files.extend(sorted(p for p in directory.glob("*.json") if p.is_file()))
    return files


def _expected_annotation_outputs(annotation: Dict[str, Any]) -> int:
    if "entries" in annotation and isinstance(annotation["entries"], list):
        return len(annotation["entries"])
    if "entry" in annotation:
        return 1
    return 0


def _is_annotation_complete(
    source_annotation: Dict[str, Any], output_annotation: Dict[str, Any]
) -> bool:
    if output_annotation.get("base_file") != source_annotation.get("base_file"):
        return False

    expected_count = _expected_annotation_outputs(source_annotation)
    if expected_count <= 0:
        return False

    if output_annotation.get("generated_count") != expected_count:
        return False

    if expected_count > 1:
        minute_entries = output_annotation.get("minute_entries")
        if not isinstance(minute_entries, list) or len(minute_entries) != expected_count:
            return False
    else:
        minute_entry = output_annotation.get("minute_entry")
        if not isinstance(minute_entry, dict):
            return False

    return True


def _is_output_complete(
    source_annotations: List[Dict[str, Any]], output_path: Path
) -> bool:
    try:
        output_data = _load_json(output_path)
    except (OSError, JSONDecodeError):
        return False

    output_annotations = output_data.get("annotations")
    if not isinstance(output_annotations, list):
        return False

    if len(output_annotations) != len(source_annotations):
        return False

    for source_annotation, output_annotation in zip(
        source_annotations, output_annotations
    ):
        if not _is_annotation_complete(source_annotation, output_annotation):
            return False

    return True


def _completed_annotations_from_output(
    source_annotations: List[Dict[str, Any]], existing_output: Dict[str, Any] | None
) -> Dict[int, Dict[str, Any]]:
    if not existing_output:
        return {}

    output_annotations = existing_output.get("annotations")
    if not isinstance(output_annotations, list):
        return {}

    completed: Dict[int, Dict[str, Any]] = {}
    for idx, (source_annotation, output_annotation) in enumerate(
        zip(source_annotations, output_annotations)
    ):
        if _is_annotation_complete(source_annotation, output_annotation):
            completed[idx] = output_annotation

    return completed


def process_file(
    path: Path,
    minutes_dir: Path,
    output_dir: Path,
    api_key: str,
    *,
    dry_run: bool = False,
    checkpoint_every: int | None = None,
    existing_output: Dict[str, Any] | None = None,
    annotation_workers: int = 4,
) -> Path:
    data = _load_json(path)
    annotations = data.get("annotations")
    if not isinstance(annotations, list):
        raise ValueError(f"{path} missing 'annotations' list")

    base_files = {annotation.get("base_file") for annotation in annotations}
    if None in base_files:
        raise ValueError(f"Annotation in {path} missing base_file")

    base_minutes_cache: Dict[str, List[Dict[str, Any]]] = {
        base_file: _load_minutes(str(base_file), minutes_dir)  # type: ignore[arg-type]
        for base_file in base_files
    }

    processed: List[Dict[str, Any] | None] = [None] * len(annotations)
    completed_annotations = _completed_annotations_from_output(
        annotations, existing_output
    )
    for idx, completed in completed_annotations.items():
        processed[idx] = completed

    def _write_output(current_annotations: List[Dict[str, Any]]) -> None:
        output_file_name = f"{path.stem}_minutes.json"
        output = {
            "source_file": output_file_name,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "model": MODEL,
            "minutes_dir": str(minutes_dir),
            "annotations": current_annotations,
        }

        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / output_file_name).open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

    completed_count = sum(1 for item in processed if item is not None)
    checkpoint_interval = checkpoint_every if checkpoint_every and checkpoint_every > 0 else None

    tasks: Dict[Any, int] = {}
    with ThreadPoolExecutor(max_workers=max(annotation_workers, 1)) as executor:
        for idx, annotation in enumerate(annotations):
            if processed[idx] is not None:
                continue

            base_file = annotation.get("base_file")
            if not base_file:
                raise ValueError(f"Annotation in {path} missing base_file")

            tasks[
                executor.submit(
                    _process_annotation,
                    annotation,
                    base_file,
                    base_minutes_cache[str(base_file)],
                    api_key,
                    dry_run=dry_run,
                )
            ] = idx

        for future in as_completed(tasks):
            idx = tasks[future]
            try:
                processed[idx] = future.result()
                completed_count += 1
            except Exception as exc:
                print(
                    f"❌ Failed to process annotation {idx + 1}/{len(annotations)} in {path.name}: {exc}"
                )
                raise

            if checkpoint_interval and completed_count % checkpoint_interval == 0 and completed_count < len(annotations):
                contiguous: List[Dict[str, Any]] = []
                for item in processed:
                    if item is None:
                        break
                    contiguous.append(item)
                if contiguous:
                    _write_output(contiguous)
                    print(
                        f"💾 Checkpointed {len(contiguous)}/{len(annotations)} annotations for {path.name}"
                    )

    if any(item is None for item in processed):
        missing = [str(i + 1) for i, item in enumerate(processed) if item is None]
        raise RuntimeError(
            f"Processing for {path.name} finished with missing annotations at indices: {', '.join(missing)}"
        )

    output_path = output_dir / f"{path.stem}_minutes.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_output([item for item in processed if item is not None])
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert segmented annotations into minutes.")
    parser.add_argument(
        "--source-dirs",
        nargs="+",
        type=Path,
        default=ANNOTATION_DIRS,
        help="Directories containing segmented annotation JSON files.",
    )
    parser.add_argument(
        "--minutes-dir",
        type=Path,
        default=MINUTES_DIR,
        help="Directory containing base minutes files (default: generated_transcripts/simple_runs_minutes).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_ROOT,
        help="Where to write segmented minutes (default: generated_transcripts/segmented_minutes).",
    )
    parser.add_argument(
        "--api-key",
        dest="api_key",
        default=os.getenv("OPENROUTER_API_KEY", ""),
        help="OpenRouter API key (falls back to OPENROUTER_API_KEY env var).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Skip API calls and emit placeholder minutes")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate minutes even if the output file already exists.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help=(
            "Write interim checkpoint files after this many annotations. "
            "Checkpoints are skipped when set to 0."
        ),
    )
    parser.add_argument(
        "--annotation-workers",
        type=int,
        default=4,
        help="Worker threads to use per annotation file (default: 4).",
    )
    args = parser.parse_args()

    files = _gather_files(args.source_dirs)
    if not files:
        raise SystemExit("No annotation JSON files found in the provided directories.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks: Dict[Any, Path] = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        for path in files:
            source_data = _load_json(path)
            source_annotations = source_data.get("annotations")
            if not isinstance(source_annotations, list):
                raise ValueError(f"{path} missing 'annotations' list")

            out_path = args.output_dir / f"{path.stem}_minutes.json"
            existing_output_data: Dict[str, Any] | None = None
            if out_path.exists() and not args.overwrite:
                try:
                    existing_output_data = _load_json(out_path)
                except (OSError, JSONDecodeError):
                    existing_output_data = None

            if out_path.exists() and not args.overwrite:
                if _is_output_complete(source_annotations, out_path):
                    print(f"⏩ Skipping {path.name} (minutes already exist)")
                    continue
                print(f"🔄 Reprocessing {path.name} (existing output incomplete)")
            tasks[
                executor.submit(
                    process_file,
                    path,
                    args.minutes_dir,
                    args.output_dir,
                    args.api_key,
                    dry_run=args.dry_run,
                    checkpoint_every=(args.checkpoint_every or None),
                    existing_output=existing_output_data,
                    annotation_workers=args.annotation_workers,
                )
            ] = path

        for future in as_completed(tasks):
            path = tasks[future]
            try:
                saved = future.result()
                print(f"✅ Saved segmented minutes to {saved}")
            except Exception as exc:
                print(f"❌ Failed to process {path.name}: {exc}")


if __name__ == "__main__":
    main()
