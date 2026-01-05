#!/usr/bin/env python3
"""
Generate Llama Factory training dataset (JSONL) from enriched annotations.
This version consumes JSON outputs under generated_transcripts_with_predictions,
including segmented minutes variants produced by the embedding pipeline.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from collections import Counter

# ----------------- Config -----------------
RAW_TRANSCRIPTS_DIR = Path("generated_transcripts")
PREDICTIONS_DIR = Path("generated_transcripts_with_predictions")
OUTPUT_FILE = Path("training_data.jsonl")
SKIPPED_OUTPUT_FILE = OUTPUT_FILE.with_name(f"{OUTPUT_FILE.stem}_skipped.json")
SANITY_OUTPUT_FILE = OUTPUT_FILE.with_name(f"{OUTPUT_FILE.stem}_sanity.json")
SANITY_SOURCE_OUTPUT_FILE = OUTPUT_FILE.with_name(
    f"{OUTPUT_FILE.stem}_sanity_source.json"
)
CONFUSION_DIR_TRANSCRIPTS = Path("confusion_matrices_transcript")
CONFUSION_DIR_MINUTES = Path("confusion_matrices_minutes")
EXPERTISE_ANNOTATIONS_DIR = RAW_TRANSCRIPTS_DIR / "expertise_topic_annotations"
MERGED_MINUTES_DIR = Path("merged_minutes")
MERGED_TRANSCRIPTS_DIR = Path("merged_transcripts")

TRANSCRIPT_DIRS: Tuple[Path, ...] = (
    RAW_TRANSCRIPTS_DIR / "simple_runs",
    RAW_TRANSCRIPTS_DIR,
)
MINUTES_DIRS: Tuple[Path, ...] = (
    RAW_TRANSCRIPTS_DIR / "segmented_minutes",
    RAW_TRANSCRIPTS_DIR / "simple_runs_minutes",
)
RAW_TRANSCRIPT_DIRS: Tuple[Path, ...] = (Path("raw_transcripts"),)
RAW_MINUTES_DIRS: Tuple[Path, ...] = (Path("minutes_transcripts"),)

ALLOWED_TOPICS = [
    "AI and Digital Transformation",
    "Risk Management",
    "Regulatory Compliance",
    "Sustainability and ESG",
    "Talent and Culture",
]

# ----------------- Definitions from analysis2.py -----------------
DEFINITIONS = {
    "topics_discussed": "Subset of 0-2 allowed themes explicitly discussed in the entry (or empty).",
    "agenda": "Single agenda item best aligned to the entry’s main intent.",
    "redundancy": (
        "topic_novel|perspective_novel|incremental|redundant. "
        "topic_novel = introduces a genuinely new substantive topic; "
        "perspective_novel = a major new angle/analysis on an existing topic; "
        "incremental = a modest new idea, nuance, or detail; "
        "redundant = recycles or restates previous points."
    ),
    "focus": (
        "on_topic|sidetracked|tangent|callback. Grade a bit harshly."
        "on_topic = directly advances current agenda item; "
        "sidetracked = still on the agenda topic but lost in minor/procedural weeds and doesn't push agenda forward; "
        "tangent = digression from current agenda such as an anecdote, tenuously relevant complaint, etc.; "
        "callback = returns to a previous agenda item or earlier point."
    ),
    "importance": (
        "ignored|medium|high (impact on subsequent discussion). "
        "ignored = largely ignored. No direct reaction to this comment; "
        "medium = gets some follow-up (support, questions, or mild pushback) but not pivotal; "
        "high = becomes a focal point that shapes later discussion. Very few comments should be 'high'."
    ),
    "expertise": (
        "mistake|vague|reasonable|incisive|domain_expert. Grade a bit harshly. "
        "mistake = clear factual or logical error; "
        "vague = handwavy with little analytic content or specific details; "
        "reasonable = plausible and basically correct but surface-level; "
        "incisive = excellent, clear-eyed analysis; "
        "domain_expert = Clear evidence of specialized technical or regulatory knowledge."
    ),
    "response_valence_triggered": (
        "unpopular|mixed_response|neutral|popular (how this passage was received later). Use popular sparingly. "
        "popular = clearly endorsed or built on positively later. No pushback or qualifications; "
        "unpopular = clearly challenged later; "
        "mixed_response = later engagement is ambivalent (a single response mixing positives and negatives, "
        "or a clear mixture of supportive and critical reactions overall); "
        "neutral = little or no evaluative reaction, or engagement that is informational rather than approving/disapproving. This covers no engagement as well as engagement that does not explicitly endorse or challenge."
    ),
}

LABEL_SETS: Dict[str, List[str]] = {
    "redundancy": ["topic_novel", "perspective_novel", "incremental", "redundant"],
    "focus": ["on_topic", "sidetracked", "tangent", "callback"],
    "importance": ["ignored", "medium", "high"],
    "response_valence_triggered": ["unpopular", "mixed_response", "neutral", "popular"],
    "expertise": ["mistake", "vague", "reasonable", "incisive", "domain_expert"],
}

CTRL_PATTERN = re.compile(r'[\x00-\x1f\x7f-\x9f]')
LIKELY_LABEL_THRESHOLD = 0.1


def _field_aliases(field: str) -> List[str]:
    if field == "response_valence_triggered":
        return ["response_valence"]
    return []

# ----------------- File helpers -----------------


def _with_sims_variants(filename: str) -> Set[str]:
    """Return filename variants that include or strip the ``.with_sims`` suffix."""

    name = Path(filename).name
    variants: Set[str] = {name}

    if name.endswith(".with_sims.json"):
        variants.add(name.replace(".with_sims", ""))
    elif name.endswith(".json"):
        variants.add(name.replace(".json", ".with_sims.json"))

    return variants


def _normalize_allowed_files(
    allowed_files: Optional[Iterable[str]],
) -> Tuple[Optional[Set[str]], Optional[Set[str]]]:
    """Normalize allowed file specs to names (with .with_sims variants) and paths."""

    if not allowed_files:
        return None, None

    allowed_names: Set[str] = set()
    allowed_paths: Set[str] = set()

    for spec in allowed_files:
        path = Path(spec)
        allowed_names.update(_with_sims_variants(path.name))
        allowed_paths.add(str(path))
        allowed_paths.add(str(path.resolve()))

    return allowed_names, allowed_paths


def _iter_prediction_files(
    predictions_dir: Path, allowed_files: Optional[Iterable[str]]
) -> List[Path]:
    allowed_names, allowed_paths = _normalize_allowed_files(allowed_files)

    return sorted(
        [
            p
            for p in predictions_dir.glob("*.json")
            if p.is_file()
            and (
                not allowed_names
                or p.name in allowed_names
                or str(p) in allowed_paths
                or str(p.resolve()) in allowed_paths
            )
        ]
    )

# ----------------- Helper Functions -----------------


def strip_ctrl(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = CTRL_PATTERN.sub(" ", s)
    return " ".join(s.split())


def first_n_words(text: str, n: int = 20) -> str:
    words = (text or "").strip().split()
    return " ".join(words[:n]) + ("..." if len(words) > n else "")


def window_text(window_entries: List[Dict[str, Any]]) -> str:
    lines = []
    for idx, e in enumerate(window_entries):
        speaker = strip_ctrl(e.get("speaker", "Unknown"))
        content = strip_ctrl(e.get("content", ""))
        lines.append(f"[{idx}] {speaker}: {content}")
    return "\n".join(lines)


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except Exception:
        return 0


def _compute_likely_labels(
    labels: List[str], matrix: List[List[Any]], threshold: float
) -> Dict[str, List[str]]:
    """Map predicted labels to likely ground-truth labels above ``threshold``."""

    likely: Dict[str, List[str]] = {}
    if not labels or not matrix or len(matrix) != len(labels):
        return likely

    for pred_idx, pred_label in enumerate(labels):
        counts: List[Tuple[str, int]] = []
        total = 0
        for true_idx, true_label in enumerate(labels):
            column = matrix[true_idx] if true_idx < len(matrix) else []
            count = _safe_int(column[pred_idx]) if pred_idx < len(column) else 0
            counts.append((true_label, count))
            total += count

        if total <= 0:
            continue

        over_threshold = [
            (label, count / total)
            for label, count in counts
            if total and (count / total) > threshold
        ]
        over_threshold.sort(key=lambda item: item[1], reverse=True)

        if over_threshold:
            likely[pred_label] = [label for label, _ in over_threshold]

    return likely


def _load_confusion_likelihoods(
    confusion_dir: Path, threshold: float = LIKELY_LABEL_THRESHOLD
) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, int]]:
    """
    Load per-construct likely-label mappings from confusion matrix JSONs.

    Returns both the lookup map and stats about what was encountered so callers
    can report why hints may be missing.
    """

    lookup: Dict[str, Dict[str, List[str]]] = {}
    stats: Dict[str, int] = {
        "missing_dir": int(not confusion_dir.exists()),
        "files_considered": 0,
        "constructs_with_hints": 0,
    }
    if stats["missing_dir"]:
        return lookup, stats

    for path in confusion_dir.glob("*_confusion.json"):
        stats["files_considered"] += 1
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        construct = payload.get("construct") or path.stem.replace("_confusion", "")
        confusion = payload.get("confusion", {})
        labels = confusion.get("labels") or []
        matrix = confusion.get("matrix") or []

        by_prediction = confusion.get("by_prediction") or {}
        per_prediction: Dict[str, List[str]] = {}
        if by_prediction:
            for pred_label, true_counts in by_prediction.items():
                if not isinstance(true_counts, dict):
                    continue
                total = sum(_safe_int(val) for val in true_counts.values())
                if total <= 0:
                    continue
                filtered = [
                    (label, _safe_int(count) / total)
                    for label, count in true_counts.items()
                    if total and (_safe_int(count) / total) > threshold
                ]
                filtered.sort(key=lambda item: item[1], reverse=True)
                if filtered:
                    per_prediction[pred_label] = [label for label, _ in filtered]

        if not per_prediction:
            per_prediction = _compute_likely_labels(labels, matrix, threshold)

        if per_prediction:
            lookup[construct] = per_prediction
            stats["constructs_with_hints"] += 1

    return lookup, stats


def _maybe_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-+").isdigit():
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _annotation_key(block: Any, fallback_idx: int) -> Tuple[Optional[str], int]:
    base = block.get("base_file") if isinstance(block, dict) else None

    resolved_idx: Optional[int] = None
    if isinstance(block, dict):
        for key in (
            "segment_idx",
            "entry_idx",
            "index",
        ):
            resolved_idx = _maybe_int(block.get(key))
            if resolved_idx is not None:
                break

        if resolved_idx is None:
            entry_obj = block.get("entry")
            if isinstance(entry_obj, dict):
                resolved_idx = _maybe_int(entry_obj.get("index"))

    if resolved_idx is None:
        resolved_idx = fallback_idx

    return base, resolved_idx


def _normalize_label_value(value: Any, field: str) -> Any:
    """Normalize assorted label encodings to a string value.

    The prediction/annotation payloads sometimes surface labels under
    ``pred_*`` keys or as numeric ``*_gt`` indices inside ``dict_*`` objects.
    This helper smooths those inputs into the canonical string labels used by
    the downstream instruction builder.
    """

    if value is None:
        return None

    labels = LABEL_SETS.get(field)

    if isinstance(value, (int, float)):
        if labels and 0 <= int(value) < len(labels):
            return labels[int(value)]
        return str(value)

    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None

    return value


def _resolve_predicted_label(entry: Dict[str, Any], field: str) -> Any:
    """Return a normalized predicted label if present on ``entry``.

    Predictions may live under alias keys (e.g., ``response_valence``) or inside
    ``dict_*`` objects with numeric indices. This helper checks common
    locations and normalizes whatever it finds into the canonical string label.
    """

    candidate_fields = [field, *_field_aliases(field)]
    for candidate in candidate_fields:
        value = entry.get(f"pred_{candidate}")
        if value is not None:
            return _normalize_label_value(value, field)

        nested = entry.get(f"dict_{candidate}")
        if isinstance(nested, dict):
            for key in (f"pred_{candidate}", f"{candidate}_pred", "pred"):
                if key in nested:
                    return _normalize_label_value(nested.get(key), field)

    return None


def _resolve_label_or_requested(entry: Dict[str, Any], field: str) -> Any:
    """Prefer the annotated label, then fall back to requested_* metadata."""

    aliases = _field_aliases(field)
    requested_aliases = [f"requested_{name}" for name in [field, *aliases]]

    def _dict_lookup(obj: Dict[str, Any], names: List[str]) -> Any:
        for base in names:
            nested = obj.get(f"dict_{base}")
            if not isinstance(nested, dict):
                continue
            for key in (base, f"{base}_gt", "gt"):
                if key in nested:
                    return nested.get(key)
        return None

    def _first_matching(names: List[str]) -> Any:
        for key in names:
            value = entry.get(key)
            if value is not None:
                return _normalize_label_value(value, field)

            dict_value = _dict_lookup(entry, [key])
            if dict_value is not None:
                return _normalize_label_value(dict_value, field)
        return None

    label_value = _first_matching([field, *aliases])
    if label_value:
        return label_value

    requested_value = _first_matching(requested_aliases)
    if requested_value:
        return requested_value

    return None


def _infer_minutes_mode(payload: Dict[str, Any], path: Path, default: bool) -> bool:
    """Infer minutes-vs-transcript mode from payload metadata or filename."""

    text_field = payload.get("text_field")
    if isinstance(text_field, str):
        lowered = text_field.lower()
        if lowered == "minute":
            return True
        if lowered == "content":
            return False

    stem = path.stem.lower()
    if "minutes" in stem:
        return True

    return default


def _build_topics_lookup(expertise_dir: Path) -> Dict[Tuple[str, int], List[str]]:
    """Map (base_file, insert_index) -> topics_discussed from expertise annotations."""

    lookup: Dict[Tuple[str, int], List[str]] = {}
    expertise_files = sorted(
        p for p in expertise_dir.glob("*.json") if p.is_file()
    )

    for path in expertise_files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        annotations = payload.get("annotations") or []
        for idx, block, _ in _annotations_iter(annotations, minutes=False):
            entry = _annotation_entry(block, minutes=False)
            if not entry:
                continue

            topics = entry.get("topics_discussed")
            if not topics:
                continue

            key_base, key_idx = _annotation_key(block, idx)
            if key_base:
                lookup[(key_base, key_idx)] = topics

    return lookup


def _available_labels(entry: Dict[str, Any]) -> Set[str]:
    """Return label fields present on an entry that have explicit annotations."""

    available: Set[str] = set()
    for field in LABEL_SETS.keys():
        dict_value = None
        value = None
        candidate_fields = [field, *_field_aliases(field)]

        for candidate in candidate_fields:
            value = entry.get(candidate)
            nested = entry.get(f"dict_{candidate}") if isinstance(entry, dict) else None
            if isinstance(nested, dict):
                for key in (candidate, f"{candidate}_gt", "gt"):
                    if key in nested:
                        dict_value = nested.get(key)
                        break
            if value is not None or dict_value is not None:
                break

        if value is not None or dict_value is not None:
            available.add(field)

    topics = entry.get("topics_discussed")
    if topics:
        available.add("topics_discussed")

    return available


def _likely_label_text(
    field: str, entry: Dict[str, Any], likelihoods: Dict[str, Dict[str, List[str]]]
) -> Tuple[Optional[str], Optional[str]]:
    """
    Return formatted likely-label text for ``field`` based on predictions.

    Returns a tuple of (hint_text, skip_reason) so callers can tally missing
    predictions or empty lookups when building examples.
    """

    if field == "topics_discussed":
        return None, None

    pred_label = _resolve_predicted_label(entry, field)
    if pred_label is None:
        return None, "missing_prediction"

    candidates = likelihoods.get(field, {}).get(str(pred_label))
    if not candidates:
        return None, "empty_lookup"

    return ", ".join(candidates), None


# ----------------- Concise Prompt Construction -----------------


def build_concise_instruction(
    agenda_items: List[str],
    window_entries: List[Dict[str, Any]],
    task_type: str,
    target_snippet: str,
    field_name: str,
    definition: str,
    allowed_values: List[str] | None = None,
    likely_label_hint: Optional[str] = None,
    *,
    minutes: bool = False,
    target_speaker: Optional[str] = None,
    target_full_text: Optional[str] = None,
) -> str:
    """
    Constructs a concise prompt:
    1. System/Context (Agenda + Topics)
    2. Window
    3. Specific Task (Snippet + Definition + Constraints)
    """

    # 1. System / Context
    context_label = "bank board meeting transcript"
    if minutes:
        context_label = "bank board meeting minutes (summary entries)"
    sys_block = (
        f"You are analyzing a {context_label}.\n"
        f"Agenda Items: {agenda_items}\n"
        f"Allowed Topics: {ALLOWED_TOPICS}\n"
    )
    if minutes:
        sys_block += (
            "Note: Passages are minutes entries rather than verbatim speaker turns.\n"
        )

    # 2. Window
    win_txt = window_text(window_entries)
    window_block = f"CONTEXT WINDOW (Speaker + Content):\n{win_txt}\n"

    # 3. Task
    if task_type == "enum":
        vals_str = ", ".join(allowed_values) if allowed_values else ""
        task_block = (
            f"TASK: Classify '{field_name}' for the passage starting: \"{target_snippet}\"\n"
            f"DEFINITION: {definition}\n"
            f"CONSTRAINT: Choose exactly one from {{{vals_str}}}.\n"
        )
        if field_name in {"importance", "response_valence_triggered"}:
            speaker_name = strip_ctrl(target_speaker or "the speaker")
            task_block += f"TARGET SPEAKER: {speaker_name}\n"
            if field_name == "importance":
                task_block += (
                    f"PREDICT: How much engagement {speaker_name} received in "
                    "response to this passage.\n"
                )
            else:
                task_block += (
                    f"PREDICT: The valence of the response to {speaker_name}.\n"
                )
        if likely_label_hint:
            task_block += (
                f"LIKELY LABELS (most→least likely): {likely_label_hint}\n"
            )
        task_block += "OUTPUT FORMAT: Just the label."
        if field_name == "expertise" and target_full_text:
            task_block += f"\nFULL TARGET PASSAGE:\n{strip_ctrl(target_full_text)}"
    elif task_type == "topics":
        vals_str = ", ".join(allowed_values) if allowed_values else ""
        task_block = (
            f"TASK: Identify '{field_name}' for the passage starting: \"{target_snippet}\"\n"
            f"DEFINITION: {definition}\n"
            f"CONSTRAINT: Choose 0-2 items from {{{vals_str}}}; use 'none' if no topics are present.\n"
            "OUTPUT FORMAT: List topics only (topic1 | topic2) or 'none' if no topics are present."
        )
    elif task_type == "topics_agenda":
        task_block = (
            f"TASK: Identify 'topics' and 'agenda' for the passage starting: \"{target_snippet}\"\n"
            f"DEFINITIONS:\n"
            f" - topics: Subset of allowed topics discussed (0-2 items).\n"
            f" - agenda: The single best-fitting agenda item.\n"
            "OUTPUT FORMAT:\n"
            "topics: <topic1 | topic2>\n"
            "agenda: <item>"
        )
    else:
        task_block = "Unknown task."

    return f"{sys_block}\n{window_block}\n{task_block}"


def build_single_label_instruction(
    agenda_items: List[str],
    window_entries: List[Dict[str, Any]],
    target_snippet: str,
    field_name: str,
    definition: str,
    allowed_values: List[str] | None = None,
    likely_label_hint: Optional[str] = None,
    *,
    minutes: bool = False,
    target_speaker: Optional[str] = None,
    target_full_text: Optional[str] = None,
) -> str:
    task_type = "topics" if field_name == "topics_discussed" else "enum"
    return build_concise_instruction(
        agenda_items,
        window_entries,
        task_type,
        target_snippet,
        field_name,
        definition,
        allowed_values,
        likely_label_hint,
        minutes=minutes,
        target_speaker=target_speaker,
        target_full_text=target_full_text,
    )


# ----------------- Main Processing -----------------
def _standardize_minutes_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    data = dict(payload)
    if "agenda_items" not in data and isinstance(data.get("agenda"), list):
        data["agenda_items"] = data["agenda"]

    if "transcript" not in data and "entries" not in data:
        minutes_block = data.get("minutes")
        if isinstance(minutes_block, list):
            data["transcript"] = [
                {
                    "speaker": item.get("speaker"),
                    "content": item.get("minute"),
                    "minute": item.get("minute"),
                }
                for item in minutes_block
            ]
    return data


def load_transcript(
    name: str, transcript_dirs: Tuple[Path, ...], *, minutes: bool = False
) -> Dict[str, Any] | None:
    if not name or not str(name).strip():
        print("⚠️ Skipping transcript load: empty base file name provided")
        return None

    attempted: List[Path] = []

    search_roots: Tuple[Path, ...] = (PREDICTIONS_DIR, *transcript_dirs)

    for directory in search_roots:
        candidates = [directory / name]
        if minutes:
            path_obj = Path(name)
            minutes_variant = directory / f"{path_obj.stem}_minutes{path_obj.suffix}"
            # Prefer the minutes variant when available to avoid pulling the simple transcript
            # as the primary source under --minutes.
            if "_minutes" not in path_obj.stem:
                candidates = [minutes_variant, directory / name]
            else:
                candidates.append(minutes_variant)

        for candidate in candidates:
            attempted.append(candidate)
            if candidate.is_dir():
                print(
                    "⚠️ Skipping transcript load: path points to a directory instead of a file",
                    f"(name={name}, path={candidate})",
                )
                continue
            if candidate.exists():
                try:
                    data = json.loads(candidate.read_text(encoding="utf-8"))
                    return _standardize_minutes_payload(data) if minutes else data
                except Exception as exc:  # pragma: no cover - defensive logging only
                    print(f"Error reading {candidate}: {exc}")
                    return None
    attempted_display = ", ".join(str(path) for path in attempted) or "<none>"
    print(
        f"⚠️ Could not locate base transcript for {name}; "
        f"attempted paths: {attempted_display}"
    )
    return None


def _minutes_file_name(name: Optional[str]) -> Optional[str]:
    """Append `_minutes` before the suffix when running with --minutes."""

    if not name or "_minutes" in name:
        return name

    path_obj = Path(name)
    return f"{path_obj.stem}_minutes{path_obj.suffix}"


def _training_lookup_key(
    payload: Dict[str, Any],
    block: Dict[str, Any],
    entry_idx: int,
    *,
    minutes: bool = False,
) -> Optional[Tuple[str, str, int]]:
    source_file = None
    base_file = None

    if isinstance(block, dict):
        source_file = block.get("source_file")
        base_file = block.get("base_file")

    if not source_file:
        source_file = payload.get("source_file")

    if minutes:
        base_file = _minutes_file_name(base_file)

    if not source_file or not base_file:
        return None

    return str(source_file), str(base_file), int(entry_idx)


def generate_examples_for_entry(
    transcript: List[Dict[str, Any]],
    agenda_items: List[str],
    idx: int,
    source_name: str,
    entry_index: int | None,
    skip_log: List[str],
    skip_counter: Counter[str],
    skip_records: Optional[List[Dict[str, Any]]] = None,
    label_skip_counter: Optional[Counter[str]] = None,
    skip_reason_by_label: Optional[Counter[tuple[str | None, str]]] = None,
    *,
    annotation_file: Optional[str] = None,
    training_mode: bool = False,
    likely_label_lookup: Optional[Dict[str, Dict[str, List[str]]]] = None,
    likely_hint_missing_counter: Optional[Counter[str]] = None,
    written_counter: Optional[Counter[str]] = None,
    likely_hint_written_counter: Optional[Counter[str]] = None,
    minutes: bool = False,
    allowed_labels: Optional[set[str]] = None,
    sanity_tables: Optional[Dict[str, Dict[str, Counter[str]]]] = None,
    source_sanity_tables: Optional[Dict[str, Dict[str, Counter[str]]]] = None,
) -> List[Dict[str, str]]:
    examples: List[Dict[str, str]] = []
    skip_records = skip_records if skip_records is not None else []
    label_skip_counter = label_skip_counter if label_skip_counter is not None else Counter()
    skip_reason_by_label = (
        skip_reason_by_label if skip_reason_by_label is not None else Counter()
    )
    n = len(transcript)
    likely_label_lookup = likely_label_lookup or {}
    written_counter = written_counter if written_counter is not None else Counter()
    likely_hint_written_counter = (
        likely_hint_written_counter
        if likely_hint_written_counter is not None
        else Counter()
    )
    sanity_tables = sanity_tables if sanity_tables is not None else {}
    source_sanity_tables = (
        source_sanity_tables if source_sanity_tables is not None else {}
    )

    def log_skip(label: str, reason: str) -> None:
        base_display = source_name or "unknown_base"
        message = f"{base_display} idx={entry_index}: skipped {label} - {reason}"
        if training_mode and annotation_file:
            message = (
                f"{base_display} (annotation={annotation_file}) "
                f"idx={entry_index}: skipped {label} - {reason}"
            )
        skip_log.append(message)
        skip_counter[reason] += 1
        skip_records.append(
            {
                "annotation_file": annotation_file,
                "source_file": base_display,
                "entry_index": entry_index,
                "label": label,
                "reason": reason,
            }
        )
        if label in LABEL_SETS or label == "topics_discussed":
            label_skip_counter[label] += 1
        skip_reason_by_label[(label, reason)] += 1

    if idx < 0 or idx >= n:
        log_skip("entry", f"invalid index ({idx}) for transcript length {n}")
        return examples

    entry = transcript[idx]
    entry_index = entry.get(
        "segment_idx",
        entry.get("index", entry_index if entry_index is not None else idx),
    )

    def label_value(field: str, *, training_mode: bool = False) -> Any:
        """Prefer the actual label but fall back to requested_* metadata."""

        aliases = _field_aliases(field)
        requested_aliases = [f"requested_{name}" for name in [field, *aliases]]

        def _dict_lookup(obj: Dict[str, Any]) -> Any:
            for base in [field, *aliases]:
                nested = obj.get(f"dict_{base}")
                if not isinstance(nested, dict):
                    continue
                for key in (base, f"{base}_gt", "gt"):
                    if key in nested:
                        return nested.get(key)
            return None

        candidates = []
        for key in [field, *aliases]:
            value = entry.get(key)
            if value is not None:
                candidates.append(value)

        dict_value = _dict_lookup(entry) if isinstance(entry, dict) else None
        if dict_value is not None:
            candidates.append(dict_value)

        for raw in candidates:
            normalized = _normalize_label_value(raw, field)
            if normalized:
                return normalized

        for req_key in requested_aliases:
            value = entry.get(req_key)
            if value:
                normalized = _normalize_label_value(value, field)
                if normalized:
                    return normalized

        return None

    def _format_for_sanity(field_name: str, value: Any) -> str:
        if field_name == "topics_discussed":
            if isinstance(value, list):
                return " | ".join(value)
        return str(value)

    def _entry_text(target_entry: Dict[str, Any]) -> str:
        return target_entry.get("content") or target_entry.get("minute") or ""

    def _entry_speaker(target_entry: Dict[str, Any]) -> str:
        return target_entry.get("speaker") or "Unknown"

    def record_sanity(field_name: str, formatted_value: str) -> None:
        if sanity_tables is None:
            return

        table = sanity_tables.setdefault(
            field_name, {"true": Counter(), "pred": Counter(), "pairs": Counter()}
        )
        if formatted_value:
            table["true"][formatted_value] += 1

        pred_label = _resolve_predicted_label(entry, field_name)
        pred_bucket = str(pred_label) if pred_label is not None else "<missing>"
        table["pred"][pred_bucket] += 1
        table["pairs"][(formatted_value, pred_bucket)] += 1

        if source_sanity_tables is None:
            return

        raw_label = _resolve_label_or_requested(entry, field_name)
        raw_formatted = (
            _format_for_sanity(field_name, raw_label) if raw_label is not None else "<missing>"
        )
        source_table = source_sanity_tables.setdefault(
            field_name, {"true": Counter(), "pred": Counter(), "pairs": Counter()}
        )
        source_table["true"][raw_formatted] += 1
        source_table["pred"][pred_bucket] += 1
        source_table["pairs"][(raw_formatted, pred_bucket)] += 1

    def _append_example(
        field_name: str,
        value: Any,
        window: List[Dict[str, Any]],
        snippet: str,
        allowed_values: List[str],
        definition: str,
        likely_hint: Optional[str] = None,
        hint_reason: Optional[str] = None,
        *,
        target_speaker: Optional[str] = None,
        target_full_text: Optional[str] = None,
    ) -> None:
        if field_name == "topics_discussed":
            if value is None:
                present = False
            elif isinstance(value, list):
                present = len(value) > 0
            else:
                present = bool(value)
        else:
            present = bool(value)
        if allowed_labels is not None and field_name not in allowed_labels:
            log_skip(field_name, "field not annotated in merged entry")
            return

        if not present:
            log_skip(field_name, "missing label value")
            return

        formatted_value = value
        if field_name == "topics_discussed":
            if isinstance(value, list):
                formatted_value = " | ".join(value)
            else:
                formatted_value = str(value)
        else:
            formatted_value = str(value)

        record_sanity(field_name, _format_for_sanity(field_name, formatted_value))

        instr = build_single_label_instruction(
            agenda_items,
            window,
            snippet,
            field_name,
            definition,
            allowed_values,
            likely_label_hint=likely_hint,
            minutes=minutes,
            target_speaker=target_speaker,
            target_full_text=target_full_text,
        )
        examples.append(
            {
                "instruction": instr,
                "output": str(formatted_value),
                "file": source_name,
                "index": entry_index,
                "speaker": strip_ctrl(entry.get("speaker", "")),
            }
        )

        if hint_reason and likely_hint_missing_counter is not None:
            likely_hint_missing_counter[hint_reason] += 1

        written_counter[field_name] += 1
        if likely_hint and likely_hint_written_counter is not None:
            likely_hint_written_counter[field_name] += 1

    # 1. Group A: Importance + Valence (Needs window [i, i+1, i+2, i+3])
    if idx + 3 < n:
        window = transcript[idx : idx + 4]
        first_snip = first_n_words(window[0].get("content", ""))
        target_speaker = _entry_speaker(window[0])

        importance = label_value("importance")
        response_valence_triggered = label_value("response_valence_triggered")
        importance_hint, importance_hint_reason = _likely_label_text(
            "importance", entry, likely_label_lookup
        )
        response_valence_hint, response_valence_hint_reason = _likely_label_text(
            "response_valence_triggered", entry, likely_label_lookup
        )

        _append_example(
            "importance",
            importance,
            window,
            first_snip,
            LABEL_SETS["importance"],
            DEFINITIONS["importance"],
            importance_hint,
            hint_reason=importance_hint_reason,
            target_speaker=target_speaker,
        )
        _append_example(
            "response_valence_triggered",
            response_valence_triggered,
            window,
            first_snip,
            LABEL_SETS["response_valence_triggered"],
            DEFINITIONS["response_valence_triggered"],
            response_valence_hint,
            hint_reason=response_valence_hint_reason,
            target_speaker=target_speaker,
        )
    else:
        log_skip(
            "importance",
            "insufficient forward context (need 3 following entries)",
        )
        log_skip(
            "response_valence_triggered",
            "insufficient forward context (need 3 following entries)",
        )

    # 2. Group B: Redundancy + Focus (Needs window [i-3, i-2, i-1, i])
    if idx - 3 >= 0:
        window = transcript[idx - 3 : idx + 1]
        last_snip = first_n_words(window[3].get("content", ""))

        redundancy = label_value("redundancy", training_mode=training_mode)
        focus = label_value("focus", training_mode=training_mode)
        redundancy_hint, redundancy_hint_reason = _likely_label_text(
            "redundancy", entry, likely_label_lookup
        )
        focus_hint, focus_hint_reason = _likely_label_text(
            "focus", entry, likely_label_lookup
        )

        _append_example(
            "redundancy",
            redundancy,
            window,
            last_snip,
            LABEL_SETS["redundancy"],
            DEFINITIONS["redundancy"],
            redundancy_hint,
            hint_reason=redundancy_hint_reason,
        )
        _append_example(
            "focus",
            focus,
            window,
            last_snip,
            LABEL_SETS["focus"],
            DEFINITIONS["focus"],
            focus_hint,
            hint_reason=focus_hint_reason,
        )
    else:
        log_skip(
            "redundancy",
            "insufficient backward context (need 3 preceding entries)",
        )
        log_skip(
            "focus",
            "insufficient backward context (need 3 preceding entries)",
        )

    # 3. Group C: Expertise + Topics (Needs window [i-3, i-2, i-1, i] with target last)
    if idx - 3 >= 0:
        window = transcript[idx - 3 : idx + 1]
        last_snip = first_n_words(window[3].get("content", ""))
        expertise_full_text = _entry_text(window[3])

        expertise = label_value("expertise", training_mode=training_mode)
        topics = entry.get("topics_discussed", [])
        expertise_hint, expertise_hint_reason = _likely_label_text(
            "expertise", entry, likely_label_lookup
        )

        _append_example(
            "expertise",
            expertise,
            window,
            last_snip,
            LABEL_SETS["expertise"],
            DEFINITIONS["expertise"],
            expertise_hint,
            hint_reason=expertise_hint_reason,
            target_full_text=expertise_full_text,
        )
        _append_example(
            "topics_discussed",
            topics,
            window,
            last_snip,
            ALLOWED_TOPICS,
            DEFINITIONS["topics_discussed"],
        )
    else:
        log_skip(
            "expertise",
            "insufficient backward context (need 3 preceding entries)",
        )
        log_skip(
            "topics_discussed",
            "insufficient backward context (need 3 preceding entries)",
        )

    return examples


def insert_entries(
    base_entries: List[Dict[str, Any]], insert_index: int, new_entries: Iterable[Dict[str, Any]]
):
    combined = list(base_entries)
    for offset, entry in enumerate(new_entries):
        combined.insert(insert_index + offset, entry)
    return combined


def _annotations_iter(
    annotations: Iterable[Dict[str, Any]], *, minutes: bool = False
) -> Iterable[Tuple[int, Dict[str, Any], int]]:
    def _merge_context_lists(primary: Any, secondary: Any) -> Optional[List[Dict[str, Any]]]:
        merged: List[Dict[str, Any]] = []

        def _extend(raw: Any) -> None:
            if isinstance(raw, list):
                merged.extend([c for c in raw if isinstance(c, dict)])

        _extend(primary)
        _extend(secondary)
        return merged if merged else None

    def _merge_parent_metadata(
        block: Any, ann: Any, *, include_context: bool
    ) -> Any:
        if not isinstance(block, dict) or not isinstance(ann, dict):
            return block

        merged = dict(block)
        for key, value in ann.items():
            if key in ("entries", "minute_entries", "minute_entry"):
                continue

            if include_context and key in ("context_transcript", "context"):
                combined = _merge_context_lists(value, merged.get(key))
                if combined is not None:
                    merged[key] = combined
                continue

            if key not in merged or merged[key] in (None, "", [], {}):
                merged[key] = value
        return merged

    def _to_int(value: Any) -> Optional[int]:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, str) and value.strip().lstrip("-+").isdigit():
            try:
                return int(value.strip())
            except ValueError:
                return None
        return None

    def _resolve_idx(block: Any, ann: Any, block_offset: int, fallback_idx: int) -> int:
        candidates = []
        for obj in (block, block.get("entry") if isinstance(block, dict) else None, ann):
            if not isinstance(obj, dict):
                continue
            for key in ("insert_index", "entry_idx", "entry_index"):
                idx_val = _to_int(obj.get(key))
                if idx_val is not None:
                    return idx_val
            window_start = _to_int(obj.get("window_start"))
            if window_start is not None:
                candidates.append(window_start + block_offset)

        if candidates:
            return candidates[0]
        return fallback_idx

    idx = 0
    group_id = 0
    entry_keys = (
        "minute_entries",
        "minute_entry",
        "entries",
    ) if minutes else ("entries",)

    for ann in annotations:
        if isinstance(ann, dict):
            handled = False
            for key in entry_keys:
                blocks = ann.get(key)
                if isinstance(blocks, list):
                    annotated_blocks: List[Tuple[int, Dict[str, Any]]] = []
                    context_candidates: List[Dict[str, Any]] = []
                    current_group = group_id

                    for offset, block in enumerate(blocks):
                        if not isinstance(block, dict):
                            continue
                        if block.get("is_annotated"):
                            annotated_blocks.append((offset, block))
                        else:
                            context_candidates.append(block)

                    if annotated_blocks:
                        handled = True
                        for offset, block in annotated_blocks:
                            merged_block = _merge_parent_metadata(
                                block, ann, include_context=not minutes
                            )

                            if minutes and key == "minute_entries":
                                merged_block["minute_entry"] = block

                            if minutes:
                                merged_context: List[Dict[str, Any]] = []
                                for source in (
                                    merged_block.get("context_minutes"),
                                    ann.get("context_minutes"),
                                    context_candidates,
                                ):
                                    if isinstance(source, list):
                                        merged_context.extend(
                                            [c for c in source if isinstance(c, dict)]
                                        )
                                if merged_context:
                                    merged_block["context_minutes"] = merged_context
                            else:
                                context_key = (
                                    "context_transcript"
                                    if "context_transcript" in ann
                                    or "context_transcript" in merged_block
                                    else "context"
                                )
                                merged_context = _merge_context_lists(
                                    merged_block.get(context_key), context_candidates
                                )
                                if merged_context:
                                    merged_block[context_key] = merged_context

                            yield _resolve_idx(
                                merged_block, merged_block, offset, idx
                            ), merged_block, current_group
                            idx += 1
                        break

                    for offset, block in enumerate(blocks):
                        merged_block = _merge_parent_metadata(
                            block, ann, include_context=not minutes
                        )
                        yield (
                            _resolve_idx(merged_block, merged_block, offset, idx),
                            merged_block,
                            current_group,
                        )
                        idx += 1
                    handled = True
                    group_id += 1
                    break
            if handled:
                continue

        yield _resolve_idx(ann, ann, 0, idx), ann, group_id
        idx += 1
        group_id += 1


def _prediction_blocks_iter(
    payload: Dict[str, Any], *, minutes: bool = False
) -> Iterable[Tuple[int, Dict[str, Any], int]]:
    """
    Yield blocks to process from either annotation-style or embed_merged2 payloads.

    embed_merged2 writes a flat transcript/minutes list (without ``annotations``)
    that already contains target entries; this helper normalizes both shapes.
    """

    annotations = payload.get("annotations")
    if isinstance(annotations, list) and annotations:
        yield from _annotations_iter(annotations, minutes=minutes)
        return

    for key in ("minutes", "transcript", "entries"):
        entries = payload.get(key)
        if not isinstance(entries, list):
            continue

        has_typed_entries = any(
            isinstance(entry, dict) and isinstance(entry.get("type"), str)
            for entry in entries
        )
        has_annotated_entries = any(
            isinstance(entry, dict) and entry.get("is_annotated") is True
            for entry in entries
        )

        for idx, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue

            if has_typed_entries:
                entry_type = (entry.get("type") or "").lower()
                if entry_type != "target":
                    continue
            elif has_annotated_entries and not entry.get("is_annotated"):
                continue

            yield _annotation_key(entry, idx)[1], entry, idx
        return


def _annotation_entry(block: Any, *, minutes: bool = False) -> Optional[Dict[str, Any]]:
    if not isinstance(block, dict):
        return None

    if minutes:
        if isinstance(block.get("minute_entry"), dict):
            return block.get("minute_entry")
        if isinstance(block.get("minute"), str):
            # Preserve any additional metadata (e.g., predictions) already attached
            # to the minutes entry so likely-label hints can resolve predictions.
            return dict(block)
        if isinstance(block.get("transcript_entry"), dict):
            return block.get("transcript_entry")

    entry = block.get("entry") if isinstance(block, dict) else None
    if isinstance(entry, dict):
        return entry
    return block if isinstance(block, dict) else None


def _normalize_entry(entry: Dict[str, Any], *, minutes: bool = False) -> Dict[str, Any]:
    normalized = dict(entry)
    if minutes and "content" not in normalized:
        normalized["content"] = normalized.get("minute") or normalized.get("content", "")
    return normalized


def _inject_requested_labels(
    entry: Dict[str, Any], block: Dict[str, Any], *, include_predictions: bool = True
) -> Dict[str, Any]:
    patched = dict(entry)
    minute_entry = block.get("minute_entry") if isinstance(block.get("minute_entry"), dict) else {}
    transcript_entry = (
        block.get("transcript_entry")
        if isinstance(block.get("transcript_entry"), dict)
        else {}
    )
    entry_block = block.get("entry") if isinstance(block.get("entry"), dict) else {}

    def _resolve_value(source: Dict[str, Any], names: List[str]) -> Any:
        for name in names:
            value = source.get(name)
            if value is not None:
                return value
            nested = source.get(f"dict_{name}")
            if isinstance(nested, dict):
                for key in (name, f"{name}_gt", "gt"):
                    if key in nested:
                        return nested.get(key)
        return None

    def _merge_prediction_fields(target: Dict[str, Any], source: Dict[str, Any], names: List[str]) -> None:
        if not isinstance(source, dict):
            return

        for name in names:
            pred_key = f"pred_{name}"
            if pred_key not in target and pred_key in source:
                target[pred_key] = source[pred_key]

            dict_key = f"dict_{name}"
            nested_source = source.get(dict_key)
            if isinstance(nested_source, dict):
                nested_target = target.get(dict_key)
                if isinstance(nested_target, dict):
                    for key in (f"pred_{name}", f"{name}_pred", "pred"):
                        if key in nested_source and key not in nested_target:
                            nested_target[key] = nested_source[key]
                elif nested_source:
                    target[dict_key] = dict(nested_source)

    for label in LABEL_SETS:
        alias_keys = _field_aliases(label)
        requested_keys = [f"requested_{name}" for name in [label, *alias_keys]]
        all_names = [label, *alias_keys]

        if include_predictions:
            for source in (minute_entry, transcript_entry, entry_block, block):
                _merge_prediction_fields(patched, source, all_names)

        if patched.get(label):
            continue

        alias_value = (
            _resolve_value(patched, all_names)
            or _resolve_value(minute_entry, all_names)
            or _resolve_value(transcript_entry, all_names)
            or _resolve_value(entry_block, all_names)
            or _resolve_value(block, all_names)
        )
        if alias_value:
            patched[label] = alias_value

        if patched.get(label):
            continue

        for req_key in requested_keys:
            requested = (
                _resolve_value(patched, [req_key])
                or _resolve_value(minute_entry, [req_key])
                or _resolve_value(transcript_entry, [req_key])
                or _resolve_value(entry_block, [req_key])
                or _resolve_value(block, [req_key])
            )
            if requested:
                patched[label] = requested
                break

        if patched.get(label):
            continue

        for pred_key in (f"pred_{label}", f"{label}_gt"):
            value = (
                patched.get(pred_key)
                or minute_entry.get(pred_key)
                or transcript_entry.get(pred_key)
                or block.get(pred_key)
            )
            if value is not None:
                patched[label] = value
                break

    if not patched.get("agenda_item") and block.get("agenda_item"):
        patched["agenda_item"] = block.get("agenda_item")
    if not patched.get("topics_discussed") and block.get("topics_discussed"):
        patched["topics_discussed"] = block.get("topics_discussed")
    return patched


def _resolve_agenda_items(
    block: Any, base_payload: Optional[Dict[str, Any]] | None = None
) -> List[str]:
    """Return agenda items from the block or base payload (first non-empty)."""

    def _normalize(raw: Any) -> List[str]:
        if isinstance(raw, list):
            return [item for item in raw if isinstance(item, str)]
        if isinstance(raw, str):
            return [raw]
        return []

    for source in (block, base_payload):
        if isinstance(source, dict):
            agenda = _normalize(source.get("agenda_items") or source.get("agenda"))
            if agenda:
                return agenda

    return []


def build_training_transcript(
    block: Dict[str, Any],
    entry: Dict[str, Any],
    entry_idx: int,
    *,
    minutes: bool = False,
) -> Tuple[List[Dict[str, Any]], int, List[int]]:
    context_keys = ["context_minutes"] if minutes else ["context_transcript", "context"]
    context_entries: List[Dict[str, Any]] = []
    for key in context_keys:
        ctx = block.get(key)
        if isinstance(ctx, list):
            context_entries = [c for c in ctx if isinstance(c, dict)]
            break

    entries_with_pos: List[Tuple[int, Dict[str, Any], bool]] = []

    def _resolved_pos(value: Any, fallback: int) -> int:
        def _to_int(raw: Any) -> Optional[int]:
            if isinstance(raw, bool):
                return None
            if isinstance(raw, (int, float)):
                return int(raw)
            if isinstance(raw, str) and raw.strip().lstrip("-+").isdigit():
                try:
                    return int(raw.strip())
                except ValueError:
                    return None
            return None

        if isinstance(value, dict):
            for key in ("index", "insert_index", "entry_idx", "entry_index", "position"):
                resolved = _to_int(value.get(key))
                if resolved is not None:
                    return resolved

        resolved_direct = _to_int(value)
        if resolved_direct is not None:
            return resolved_direct

        return fallback

    for idx, ctx_entry in enumerate(context_entries):
        pos = _resolved_pos(ctx_entry, idx)
        entries_with_pos.append((pos, _normalize_entry(ctx_entry, minutes=minutes), False))

    target_pos = _resolved_pos(block if isinstance(block, dict) else entry, entry_idx)
    entries_with_pos.append((target_pos, _normalize_entry(entry, minutes=minutes), True))

    ordered = sorted(entries_with_pos, key=lambda t: t[0])
    positions = [pos for pos, _, _ in ordered]
    transcript = [entry for _, entry, _ in ordered]
    target_idx = next((i for i, (_, _, is_target) in enumerate(ordered) if is_target), len(transcript) - 1)
    return transcript, target_idx, positions


def _merged_dirs(minutes: bool) -> Tuple[Path, ...]:
    if minutes:
        return (
            MERGED_MINUTES_DIR,
            RAW_TRANSCRIPTS_DIR / "merged_minutes",
        )
    return (
        MERGED_TRANSCRIPTS_DIR,
        RAW_TRANSCRIPTS_DIR / "merged_transcripts",
    )


class _LazyMergedLookup:
    """Lazy index over merged transcripts keyed by (source_file, base_file, entry_idx)."""

    def __init__(self, minutes: bool):
        self.minutes = minutes
        self._lookup: Dict[
            Tuple[str, str, int],
            Tuple[List[Dict[str, Any]], int, List[str], Dict[str, Any]],
        ] = {}
        self._agenda_cache: Dict[str, List[str]] = {}
        self._processed_paths: set[Path] = set()
        self._paths: Tuple[Path, ...] = tuple(
            p
            for directory in _merged_dirs(minutes)
            if directory.exists()
            for p in sorted(path for path in directory.glob("*.json") if path.is_file())
        )

    def __contains__(self, key: Tuple[str, str, int]) -> bool:
        self._ensure_loaded_for_key(key)
        return key in self._lookup

    def __getitem__(self, key: Tuple[str, str, int]):
        self._ensure_loaded_for_key(key)
        return self._lookup[key]

    def get(self, key: Tuple[str, str, int], default=None):
        self._ensure_loaded_for_key(key)
        return self._lookup.get(key, default)

    def _agenda_from_base(self, base_file: str) -> List[str]:
        cached = self._agenda_cache.get(str(base_file))
        if cached is not None:
            return cached

        base_payload = load_transcript(
            str(base_file),
            MINUTES_DIRS if self.minutes else TRANSCRIPT_DIRS,
            minutes=self.minutes,
        )
        resolved = _resolve_agenda_items({}, base_payload)
        self._agenda_cache[str(base_file)] = resolved
        return resolved

    def _candidate_paths(self, base_file: str) -> List[Path]:
        unprocessed = [p for p in self._paths if p not in self._processed_paths]
        if not unprocessed:
            return []

        base_name = Path(base_file).name
        base_stem = Path(base_file).stem
        filtered = [
            p
            for p in unprocessed
            if base_name in p.name or base_stem in p.stem
        ]

        return filtered or unprocessed

    def _ingest_path(self, path: Path) -> None:
        self._processed_paths.add(path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return

        agenda_items = _resolve_agenda_items(payload)
        entries_key = "minutes" if self.minutes else "transcript"
        raw_entries = payload.get(entries_key) or payload.get("entries")
        if not isinstance(raw_entries, list):
            return

        normalized_entries = [
            _normalize_entry(entry, minutes=self.minutes)
            for entry in raw_entries
            if isinstance(entry, dict)
        ]

        file_agenda = agenda_items
        for idx, entry in enumerate(normalized_entries):
            entry_idx = _maybe_int(entry.get("entry_idx", entry.get("index")))
            if entry_idx is None:
                continue

            source_file = entry.get("source_file") or payload.get("source_file")
            base_file = entry.get("base_file") or payload.get("source_file")
            if self.minutes:
                base_file = _minutes_file_name(base_file)

            if not source_file or not base_file:
                continue

            key = (str(source_file), str(base_file), int(entry_idx))
            if key in self._lookup:
                continue

            resolved_agenda = file_agenda
            if not resolved_agenda:
                resolved_agenda = self._agenda_from_base(str(base_file))
                if resolved_agenda:
                    file_agenda = resolved_agenda

            self._lookup[key] = (normalized_entries, idx, resolved_agenda, entry)

    def _ensure_loaded_for_key(self, key: Tuple[str, str, int]) -> None:
        if key in self._lookup:
            return

        _, base_file, _ = key
        for path in self._candidate_paths(base_file):
            if path in self._processed_paths:
                continue
            self._ingest_path(path)
            if key in self._lookup:
                return


def _build_merged_lookup(minutes: bool) -> _LazyMergedLookup:
    """Return a lazy merged lookup that loads entries on demand."""

    return _LazyMergedLookup(minutes)


def _augment_with_base_context(
    transcript: List[Dict[str, Any]],
    positions: List[int],
    base_entries: List[Dict[str, Any]],
    target_idx: int,
    *,
    minutes: bool = False,
) -> Tuple[List[Dict[str, Any]], List[int], int]:
    """Fill missing neighboring positions (±3) using the base transcript.

    Training-mode payloads sometimes provide only backward context. When the
    annotated entry lives near the end of the supplied window, forward entries
    are absent and the downstream generators skip importance/expertise topics
    due to insufficient context. This helper backfills up to three entries on
    either side of the target from the base transcript when available.
    """

    if not base_entries or target_idx >= len(positions):
        return transcript, positions, target_idx

    target_pos = positions[target_idx]
    existing_positions = {pos: entry for pos, entry in zip(positions, transcript)}

    def maybe_add(pos: int) -> None:
        if pos in existing_positions:
            return
        if 0 <= pos < len(base_entries):
            existing_positions[pos] = _normalize_entry(base_entries[pos], minutes=minutes)

    for offset in range(1, 4):
        maybe_add(target_pos - offset)
        maybe_add(target_pos + offset)

    ordered_positions = sorted(existing_positions.keys())
    updated_transcript = [existing_positions[pos] for pos in ordered_positions]
    updated_target_idx = ordered_positions.index(target_pos)
    return updated_transcript, ordered_positions, updated_target_idx


def _payload_transcript(
    payload: Dict[str, Any],
    entry: Dict[str, Any],
    entry_idx: int,
    *,
    minutes: bool = False,
) -> Tuple[List[Dict[str, Any]], List[str], int, str]:
    """Build a transcript directly from the payload (non-training mode).

    When ``--training`` is not set, raw transcripts already contain the full
    transcript/minutes list and do not rely on ``base_file`` indirection. This
    helper normalizes that inline data, patches in the annotated entry at the
    provided index, and returns the resolved agenda plus a source identifier.
    """

    transcript_key = "minutes" if minutes else "transcript"
    raw_entries = payload.get(transcript_key) or payload.get("entries") or []
    normalized_entries = [
        _normalize_entry(item, minutes=minutes)
        for item in raw_entries
        if isinstance(item, dict)
    ]

    agenda_items = _resolve_agenda_items(payload) or []
    if not agenda_items and normalized_entries:
        seen_agenda: set[str] = set()
        agenda_items = []
        for item in normalized_entries:
            agenda_value = item.get("agenda")
            if not isinstance(agenda_value, str):
                continue
            agenda_value = agenda_value.strip()
            if agenda_value and agenda_value not in seen_agenda:
                seen_agenda.add(agenda_value)
                agenda_items.append(agenda_value)

    if not normalized_entries:
        normalized_entries = [_normalize_entry(entry, minutes=minutes)]
        target_idx = 0
    else:
        target_idx = min(max(entry_idx, 0), len(normalized_entries) - 1)
        normalized_entries[target_idx] = _normalize_entry(entry, minutes=minutes)

    source_name = (
        payload.get("source_file")
        or payload.get("base_file")
        or payload.get("transcript_file")
        or ""
    )

    return normalized_entries, agenda_items, target_idx, source_name


def build_base_transcript(
    block: Dict[str, Any],
    transcript_dirs: Tuple[Path, ...],
    *,
    minutes: bool = False,
    entry_idx: Optional[int] = None,
) -> Tuple[Optional[List[Dict[str, Any]]], List[str], int, str]:
    base_name = block.get("base_file") or ""
    transcript_data = load_transcript(base_name, transcript_dirs, minutes=minutes)
    if not transcript_data:
        return None, [], 0, base_name

    base_entries = transcript_data.get("transcript") or transcript_data.get("entries") or []
    agenda_items = transcript_data.get("agenda_items", [])

    entry = _annotation_entry(block, minutes=minutes)
    if not entry:
        return None, agenda_items, 0, base_name

    normalized_entry = _normalize_entry(entry, minutes=minutes)
    fallback_idx = entry_idx if entry_idx is not None else 0
    _, insert_idx = _annotation_key(block, fallback_idx)

    def _matches_target(candidate: Dict[str, Any]) -> bool:
        target_idx_value = _maybe_int(normalized_entry.get("entry_idx")) or _maybe_int(
            normalized_entry.get("index")
        )
        candidate_idx = _maybe_int(candidate.get("entry_idx")) or _maybe_int(
            candidate.get("index")
        )
        if target_idx_value is not None and candidate_idx is not None:
            if target_idx_value == candidate_idx:
                return True

        target_content = (
            normalized_entry.get("content")
            or normalized_entry.get("minute")
            or ""
        ).strip()
        candidate_content = (
            candidate.get("content") or candidate.get("minute") or ""
        ).strip()
        if not target_content or target_content != candidate_content:
            return False

        target_speaker = (normalized_entry.get("speaker") or "").strip().lower()
        candidate_speaker = (candidate.get("speaker") or "").strip().lower()
        if target_speaker and candidate_speaker and target_speaker != candidate_speaker:
            return False
        return True

    matching_positions = [idx for idx, item in enumerate(base_entries) if _matches_target(item)]
    if matching_positions:
        target_position = insert_idx if insert_idx in matching_positions else matching_positions[0]
        matching_lookup = set(matching_positions)
        deduped: List[Dict[str, Any]] = []
        for idx, item in enumerate(base_entries):
            if idx in matching_lookup and idx != target_position:
                continue
            if idx == target_position:
                deduped.append(normalized_entry)
                continue
            deduped.append(item)

        return deduped, agenda_items, target_position, base_name

    combined = insert_entries(base_entries, insert_idx, [normalized_entry])
    return combined, agenda_items, insert_idx, base_name


def main():
    parser = argparse.ArgumentParser(description="Generate training JSONL from annotations.")
    parser.add_argument(
        "--minutes",
        action="store_true",
        help=(
            "Use minutes JSON files when resolving base transcripts (minutes_transcripts "
            "for standard runs or generated_transcripts minutes variants with --training)."
        ),
    )
    parser.add_argument(
        "--training",
        action="store_true",
        help=(
            "Expect segmented annotation syntax (context_minutes/context_transcript) "
            "instead of raw transcript merges."
        ),
    )
    parser.add_argument(
        "--confusion-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing *_confusion.json files produced by minimal_inference.py. "
            "These files are used to add likely label hints to prompts. "
            "Defaults to confusion_matrices_minutes when --minutes is set and "
            "confusion_matrices_transcript otherwise."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Only process the first N annotated entries across all prediction files. "
            "Useful for spot checks or quick iteration."
        ),
    )
    parser.add_argument(
        "--files",
        nargs="*",
        help="Optional subset of prediction JSON files to include.",
    )
    args = parser.parse_args()

    if args.training:
        transcript_dirs = MINUTES_DIRS if args.minutes else TRANSCRIPT_DIRS
    else:
        transcript_dirs = RAW_MINUTES_DIRS if args.minutes else RAW_TRANSCRIPT_DIRS
    default_confusion_dir = (
        CONFUSION_DIR_MINUTES if args.minutes else CONFUSION_DIR_TRANSCRIPTS
    )
    confusion_dir = args.confusion_dir or default_confusion_dir
    likely_label_lookup, confusion_stats = _load_confusion_likelihoods(
        confusion_dir
    )
    if confusion_stats.get("missing_dir"):
        print(
            f"⚠️ Confusion directory {confusion_dir} not found; likely-label hints disabled."
        )
    elif confusion_stats.get("files_considered", 0) == 0:
        print(
            f"⚠️ No *_confusion.json files found under {confusion_dir}; likely-label hints disabled."
        )
    elif not likely_label_lookup:
        print(
            "⚠️ Confusion matrices loaded but produced no likely-label mappings;"
            " likely-label hints disabled."
        )
    else:
        print(
            f"Loaded likely-label hints for {confusion_stats.get('constructs_with_hints', 0)} construct(s)."
        )
    topics_lookup: Dict[Tuple[str, int], List[str]] = {}
    if args.minutes:
        topics_lookup = _build_topics_lookup(EXPERTISE_ANNOTATIONS_DIR)

    merged_lookup: Optional[_LazyMergedLookup] = None
    if args.training:
        merged_lookup = _build_merged_lookup(args.minutes)

    all_examples: List[Dict[str, str]] = []
    skip_log: List[str] = []
    skip_counter: Counter[str] = Counter()
    skip_reason_by_label: Counter[tuple[str | None, str]] = Counter()
    skip_records: List[Dict[str, Any]] = []
    label_skip_counter: Counter[str] = Counter()
    likely_hint_missing_counter: Counter[str] = Counter()
    written_counter: Counter[str] = Counter()
    likely_hint_written_counter: Counter[str] = Counter()
    sanity_tables: Dict[str, Dict[str, Counter[str]]] = {}
    source_sanity_tables: Dict[str, Dict[str, Counter[str]]] = {}
    processed_entries = 0

    def record_annotation_skip(
        annotation_file: str,
        entry_idx: Optional[int],
        reason: str,
        *,
        label: Optional[str] = None,
        source_file: Optional[str] = None,
    ) -> None:
        skip_records.append(
            {
                "annotation_file": annotation_file,
                "source_file": source_file,
                "entry_index": entry_idx,
                "label": label,
                "reason": reason,
            }
        )
        if label in LABEL_SETS or label == "topics_discussed":
            label_skip_counter[label] += 1
        skip_reason_by_label[(label, reason)] += 1
    input_files = _iter_prediction_files(PREDICTIONS_DIR, args.files)
    if not input_files:
        print(f"No prediction files found in {PREDICTIONS_DIR} (minutes={args.minutes}).")
        return

    for path in input_files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"Error reading {path}: {exc}")
            continue

        payload_minutes = _infer_minutes_mode(payload, path, args.minutes)
        if payload_minutes != args.minutes:
            skip_reason = (
                "minutes payload" if payload_minutes else "transcript payload"
            )
            skip_log.append(
                f"{path.name}: skipped file - expected minutes={args.minutes} ({skip_reason})"
            )
            skip_counter[skip_reason] += 1
            record_annotation_skip(path.name, None, skip_reason)
            continue

        annotations = payload.get("annotations")
        ann_count = len(annotations) if isinstance(annotations, list) else 0
        print(f"Processing {path.name} with {ann_count} annotation(s)...")

        for entry_idx, block, _ in _prediction_blocks_iter(
            payload, minutes=args.minutes
        ):
            if args.limit is not None and processed_entries >= args.limit:
                break
            entry = _annotation_entry(block, minutes=args.minutes)
            if not entry:
                skip_reason = "missing entry payload"
                skip_log.append(
                    f"{path.name} idx={entry_idx}: skipped annotation - {skip_reason}"
                )
                skip_counter[skip_reason] += 1
                record_annotation_skip(path.name, entry_idx, skip_reason)
                processed_entries += 1
                continue

            allowed_labels: Optional[set[str]] = None

            if args.training:
                lookup_key = _training_lookup_key(
                    payload, block if isinstance(block, dict) else {}, entry_idx, minutes=args.minutes
                )
                if not lookup_key:
                    skip_reason = "missing merged lookup key"
                    skip_log.append(
                        f"{path.name} idx={entry_idx}: skipped annotation - {skip_reason}"
                    )
                    skip_counter[skip_reason] += 1
                    record_annotation_skip(path.name, entry_idx, skip_reason)
                    processed_entries += 1
                    continue

                merged_hit = merged_lookup.get(lookup_key)
                if not merged_hit:
                    skip_reason = "no merged transcript match"
                    skip_log.append(
                        f"{path.name} idx={entry_idx}: skipped annotation - {skip_reason}"
                    )
                    skip_counter[skip_reason] += 1
                    record_annotation_skip(path.name, entry_idx, skip_reason)
                    processed_entries += 1
                    continue

                transcript, target_idx, agenda_items, merged_entry = merged_hit
                patched_entry = _inject_requested_labels(
                    merged_entry, block if isinstance(block, dict) else {}, include_predictions=True
                )
                transcript = list(transcript)
                transcript[target_idx] = patched_entry
                source_name = lookup_key[0]
                allowed_labels = _available_labels(merged_entry)
            else:
                patched_entry = _inject_requested_labels(
                    entry,
                    block if isinstance(block, dict) else {},
                    include_predictions=True,
                )

                if args.minutes:
                    key_base, key_idx = _annotation_key(block, entry_idx)
                    topics = topics_lookup.get((key_base, key_idx)) if key_base else None
                    if topics and not patched_entry.get("topics_discussed"):
                        patched_entry["topics_discussed"] = topics

                agenda_items = _resolve_agenda_items(block)
                transcript = None
                target_idx = entry_idx
                source_name = block.get("base_file") if isinstance(block, dict) else None
                if args.minutes:
                    source_name = _minutes_file_name(source_name)

                block_payload = dict(block) if isinstance(block, dict) else {}
                if args.minutes and "minute_entry" in block_payload:
                    block_payload["minute_entry"] = patched_entry
                elif not args.minutes and "entry" in block_payload:
                    block_payload["entry"] = patched_entry

                _, resolved_idx = _annotation_key(block_payload, entry_idx)
                transcript, agenda_items, target_idx, source_file = _payload_transcript(
                    payload,
                    patched_entry,
                    resolved_idx,
                    minutes=args.minutes,
                )
                source_name = source_file or source_name or path.name

            if transcript is None:
                skip_reason = "unresolvable base transcript"
                skip_log.append(
                    f"{path.name} idx={entry_idx}: skipped annotation - {skip_reason}"
                )
                skip_counter[skip_reason] += 1
                record_annotation_skip(path.name, entry_idx, skip_reason)
                processed_entries += 1
                continue

            examples = generate_examples_for_entry(
                transcript,
                agenda_items,
                target_idx,
                source_name or path.name,
                entry_idx,
                skip_log,
                skip_counter,
                skip_records,
                label_skip_counter,
                skip_reason_by_label,
                annotation_file=path.name,
                training_mode=args.training,
                likely_label_lookup=likely_label_lookup,
                likely_hint_missing_counter=likely_hint_missing_counter,
                written_counter=written_counter,
                likely_hint_written_counter=likely_hint_written_counter,
                minutes=args.minutes,
                allowed_labels=allowed_labels,
                sanity_tables=sanity_tables,
                source_sanity_tables=source_sanity_tables,
            )
            all_examples.extend(examples)
            processed_entries += 1

        if args.limit is not None and processed_entries >= args.limit:
            break

    print(f"Generated {len(all_examples)} training examples.")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Saved to {OUTPUT_FILE}")

    with open(SKIPPED_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(skip_records, f, ensure_ascii=False, indent=2)

    print(f"Saved skipped annotations to {SKIPPED_OUTPUT_FILE}")

    if skip_counter:
        print("\nSkip summary (by reason):")
        for reason, count in skip_counter.most_common():
            print(f"  {reason}: {count}")

    if skip_reason_by_label:
        print("\nSkip summary (by label & reason):")
        for (label, reason), count in skip_reason_by_label.most_common():
            label_display = label or "<none>"
            print(f"  {label_display}: {reason} -> {count}")

    if likely_hint_missing_counter:
        print("\nLikely-label hints skipped (written examples):")
        for reason, count in likely_hint_missing_counter.most_common():
            print(f"  {reason}: {count}")

    annotation_fields = (
        "redundancy",
        "focus",
        "importance",
        "response_valence_triggered",
        "expertise",
        "topics_discussed",
    )

    sanity_output: Dict[str, Dict[str, Any]] = {}
    source_sanity_output: Dict[str, Dict[str, Any]] = {}

    def _confusion_labels(field_name: str, table: Dict[str, Counter[str]]) -> List[str]:
        base_order = LABEL_SETS.get(field_name, [])
        observed: Set[str] = set(table.get("true", Counter()).keys())
        observed.update(table.get("pred", Counter()).keys())
        observed.update({pair[0] for pair in table.get("pairs", Counter()).keys()})
        observed.update({pair[1] for pair in table.get("pairs", Counter()).keys()})

        ordered = [label for label in base_order if label in observed]
        remaining = sorted(observed - set(ordered))
        return ordered + remaining

    def _build_confusion(table: Dict[str, Counter[str]], field_name: str) -> Dict[str, Any]:
        labels = _confusion_labels(field_name, table)
        matrix: List[List[int]] = []
        for true_label in labels:
            row: List[int] = []
            for pred_label in labels:
                row.append(int(table.get("pairs", Counter()).get((true_label, pred_label), 0)))
            matrix.append(row)

        return {
            "labels": labels,
            "matrix": matrix,
            "true_totals": dict(table.get("true", Counter())),
            "pred_totals": dict(table.get("pred", Counter())),
        }

    for field in annotation_fields:
        table = sanity_tables.get(
            field, {"true": Counter(), "pred": Counter(), "pairs": Counter()}
        )
        source_table = source_sanity_tables.get(
            field, {"true": Counter(), "pred": Counter(), "pairs": Counter()}
        )

        sanity_output[field] = _build_confusion(table, field)
        source_sanity_output[field] = _build_confusion(source_table, field)

    with open(SANITY_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump({"tables": sanity_output}, f, ensure_ascii=False, indent=2)

    print(f"Saved sanity tables to {SANITY_OUTPUT_FILE}")

    with open(SANITY_SOURCE_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump({"tables": source_sanity_output}, f, ensure_ascii=False, indent=2)

    print(f"Saved source-label sanity tables to {SANITY_SOURCE_OUTPUT_FILE}")

    print("\nWritten examples (by annotation field):")
    for field in annotation_fields:
        print(f"  {field}: {written_counter.get(field, 0)}")

    print("\nLikely-label hints applied (by annotation field):")
    for field in annotation_fields:
        print(f"  {field}: {likely_hint_written_counter.get(field, 0)}")

    print("\nSkip summary (by annotation field):")
    for field in annotation_fields:
        print(f"  {field}: {label_skip_counter.get(field, 0)}")


if __name__ == "__main__":
    main()
