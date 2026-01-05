
#!/usr/bin/env python3
"""
Heuristic parser for board meeting documents.

Pipeline:
1. Load .txt or .docx into an intermediate representation (Blocks).
2. Detect agenda items via multiple regex/layout patterns; score patterns and pick the best.
3. Detect speaker-start patterns using provided names; score and pick best.
4. Group minutes as spans between speaker/agenda boundaries.
5. Optionally visualize in a lightweight Flask UI.

Usage:
    python meeting_parser.py input.txt

Flask usage:
    python parsedoc.py example1.docx --mode flask
"""

from __future__ import annotations

import argparse
import csv
import html
import importlib
import json
import math
import time
import os
import re
import subprocess
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

from topics_config import (
    DEFAULT_ALLOWED_TOPICS,
    load_allowed_topics,
    save_allowed_topics,
)

def _module_available(module_name: str) -> bool:
    try:
        util = importlib.util  # type: ignore[attr-defined]
        spec = util.find_spec(module_name)
        if spec is not None:
            return True
    except AttributeError:
        # In some environments importlib may be shadowed and lack .util/.find_spec
        pass

    try:
        importlib.import_module(module_name)
        return True
    except ImportError:
        return False


HAS_FLASK = _module_available("flask")
if HAS_FLASK:
    from flask import Flask, jsonify, redirect, request, send_from_directory, url_for
else:  # pragma: no cover - defensive fallback for type checking
    Flask = Any  # type: ignore
    jsonify = redirect = request = None  # type: ignore

# -------------------------------------------------------------------
# Optional: DOCX support
# -------------------------------------------------------------------
HAS_DOCX = _module_available("docx")
if HAS_DOCX:
    import docx  # python-docx

HAS_PDF = _module_available("PyPDF2")
PyPDF2 = importlib.import_module("PyPDF2") if HAS_PDF else None

# -------------------------------------------------------------------
# Data structures
# -------------------------------------------------------------------

@dataclass
class Block:
    index: int
    raw_text: str
    tokens: List[str] = field(default_factory=list)
    is_bullet: bool = False
    is_all_caps: bool = False
    line_breaks_before: int = 1  # number of blank lines before in original
    line_breaks_after: int = 1   # number of blank lines after in original

    # Styling flags (only populated for DOCX, otherwise defaults)
    is_bold: bool = False
    is_italic: bool = False
    is_underlined: bool = False
    heading_level: Optional[int] = None

    def __post_init__(self):
        if not self.tokens:
            # Basic tokenization
            self.tokens = self.raw_text.strip().split()
        if not self.is_bullet:
            stripped = self.raw_text.lstrip()
            self.is_bullet = stripped.startswith(("-", "*", "•"))
        # All-caps heuristic
        letters = [c for c in self.raw_text if c.isalpha()]
        if letters:
            upper = sum(1 for c in letters if c.isupper())
            self.is_all_caps = (upper / len(letters)) >= 0.7
        else:
            self.is_all_caps = False


@dataclass
class AgendaPatternResult:
    pattern_name: str
    indices: List[int]
    score: float
    diagnostics: Dict[str, Any]


@dataclass
class SpeakerPatternResult:
    pattern_name: str
    starts: List[Tuple[int, str]]  # (block_index, speaker_id)
    score: float
    diagnostics: Dict[str, Any]


@dataclass
class MinuteSpan:
    start_idx: int
    end_idx: int
    speaker_id: Optional[str]
    agenda_id: Optional[int]
    quality: float = 0.0


# -------------------------------------------------------------------
# Loading and IR construction
# -------------------------------------------------------------------

def load_text_from_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_text_from_pdf(path: Path) -> str:
    if not HAS_PDF or PyPDF2 is None:
        raise RuntimeError("PyPDF2 not installed; cannot read .pdf files")

    reader = PyPDF2.PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # pragma: no cover - defensive parsing guard
            continue

    return "\n\n".join(pages)


def load_text_from_docx(path: Path) -> List[Block]:
    """Return list of Blocks directly, preserving paragraph-level styling."""
    if not HAS_DOCX:
        raise RuntimeError("python-docx not installed; cannot read .docx files")
    document = docx.Document(path)
    blocks: List[Block] = []
    index = 0
    prev_was_blank = True
    blank_run = 0

    for para in document.paragraphs:
        text = para.text.rstrip()
        if not text.strip():
            # blank line
            prev_was_blank = True
            blank_run += 1
            continue

        # style attributes (rough, per-paragraph)
        is_bold = any(run.bold for run in para.runs if run.text.strip())
        is_italic = any(run.italic for run in para.runs if run.text.strip())
        is_underlined = any(run.underline for run in para.runs if run.text.strip())

        heading_level = None
        style_name = (para.style.name or "").lower()
        m = re.search(r"heading\s*(\d+)", style_name)
        if m:
            heading_level = int(m.group(1))

        block = Block(
            index=index,
            raw_text=text,
            line_breaks_before=blank_run if prev_was_blank else 1,
            line_breaks_after=1,
            is_bold=is_bold,
            is_italic=is_italic,
            is_underlined=is_underlined,
            heading_level=heading_level,
        )
        blocks.append(block)
        index += 1
        prev_was_blank = False
        blank_run = 0

    # We don't track line_breaks_after precisely; leave at 1 for now.
    return blocks


def parse_text_to_blocks(text: str) -> List[Block]:
    """
    Simple paragraph-based splitting for plain text.
    Treat consecutive non-empty lines as a single block, separated by blank lines.
    """
    blocks: List[Block] = []
    index = 0

    lines = text.splitlines()
    current_lines: List[str] = []
    blank_run = 0
    prev_was_blank = True

    def flush_block():
        nonlocal index, current_lines, blank_run, prev_was_blank
        if not current_lines:
            return
        raw = "\n".join(current_lines).rstrip()
        block = Block(
            index=index,
            raw_text=raw,
            line_breaks_before=blank_run if prev_was_blank else 1,
            line_breaks_after=1,
        )
        blocks.append(block)
        index += 1
        current_lines = []
        blank_run = 0
        prev_was_blank = False

    for line in lines:
        if not line.strip():
            # blank line: ends current block
            blank_run += 1
            prev_was_blank = True
            flush_block()
            continue
        current_lines.append(line)
        prev_was_blank = False

    flush_block()
    return blocks


def load_blocks(path: Path) -> List[Block]:
    if path.suffix.lower() == ".txt":
        text = load_text_from_txt(path)
        return parse_text_to_blocks(text)
    elif path.suffix.lower() == ".pdf":
        text = load_text_from_pdf(path)
        return parse_text_to_blocks(text)
    elif path.suffix.lower() == ".docx":
        return load_text_from_docx(path)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}. Use .txt, .pdf, or .docx.")


# -------------------------------------------------------------------
# Agenda pattern detection & scoring
# -------------------------------------------------------------------

AGENDA_NUMBER_PATTERNS = {
    "number_dot": r"^\s*\d+(\.\d+)*\.\s+\S+",  # 1., 1.1. , etc.
    "number_paren": r"^\s*\d+(\.\d+)*\)\s+\S+",  # 1) or 1.1)
    "number_mixed": r"^\s*\d+(\.\d+)*[.)]\s+\S+",  # fallback that accepts both
}


def agenda_pattern_numbered(blocks: List[Block], pattern_key: str) -> List[int]:
    indices: List[int] = []
    regex = AGENDA_NUMBER_PATTERNS[pattern_key]
    pattern = re.compile(regex)
    for b in blocks:
        first_line = b.raw_text.splitlines()[0]
        if pattern.match(first_line):
            indices.append(b.index)
    return indices


def agenda_pattern_all_caps_short(blocks: List[Block]) -> List[int]:
    indices = []
    for b in blocks:
        first_line = b.raw_text.splitlines()[0].strip()
        if 2 <= len(b.tokens) <= 12 and b.is_all_caps:
            # Exclude lines that look like generic headings like "MINUTES OF THE MEETING"
            if not re.search(r"minutes of the meeting", first_line, re.I):
                indices.append(b.index)
    return indices


def agenda_pattern_bullets_under_agenda(blocks: List[Block]) -> List[int]:
    indices = []
    agenda_start_idx = None
    for b in blocks:
        if re.search(r"\bagenda\b", b.raw_text, re.I):
            agenda_start_idx = b.index
            break
    if agenda_start_idx is None:
        return indices
    for b in blocks:
        if b.index <= agenda_start_idx:
            continue
        # stop if we hit a big gap (two+ blank lines before) or another heading-like line
        if b.line_breaks_before > 2:
            break
        if b.is_bullet and len(b.tokens) >= 2:
            indices.append(b.index)
        # End when bullets stop after we've started
        elif indices:
            break
    return indices


def is_heading_like(block: Block) -> bool:
    if block.heading_level is not None:
        return True
    first_line = block.raw_text.splitlines()[0].strip()
    if re.match(r"^\s*\d+(\.\d+)*[.)]\s+\S+", first_line):
        return True
    if block.is_all_caps and 2 <= len(block.tokens) <= 12:
        return True
    return False


def score_agenda_candidates(
    name: str,
    indices: List[int],
    blocks: List[Block],
) -> AgendaPatternResult:
    diagnostics: Dict[str, Any] = {}
    n_blocks = len(blocks)
    k = len(indices)
    diagnostics["num_items"] = k

    if k == 0:
        return AgendaPatternResult(name, indices, 0.0, diagnostics)

    # Score for number of items
    if 3 <= k <= 15:
        count_score = 1.0
    elif k < 3:
        count_score = k / 3.0
    else:  # k > 15
        count_score = 15.0 / k
    diagnostics["count_score"] = count_score

    # Spacing regularity
    indices_sorted = sorted(indices)
    # Compute character offsets to evaluate gaps between agenda items.
    start_offsets = {}
    current_offset = 0
    for b in blocks:
        start_offsets[b.index] = current_offset
        current_offset += len(b.raw_text) + 1  # +1 to roughly account for a newline

    gap_chars = []
    gap_scores = []
    for i in range(len(indices_sorted) - 1):
        current_idx = indices_sorted[i]
        next_idx = indices_sorted[i + 1]
        current_block = blocks[current_idx]
        start_current = start_offsets[current_idx]
        end_current = start_current + len(current_block.raw_text)
        start_next = start_offsets[next_idx]
        gap = max(0, start_next - end_current)
        gap_chars.append(gap)
        if 200 <= gap <= 5000:
            gap_scores.append(1.0)
        elif gap < 200:
            gap_scores.append(gap / 200.0)
        else:  # gap > 5000
            gap_scores.append(5000.0 / gap)

    spacing_score = statistics.mean(gap_scores) if gap_scores else 1.0
    diagnostics["gap_chars"] = gap_chars
    diagnostics["gap_scores"] = gap_scores
    diagnostics["spacing_score"] = spacing_score

    # Content per item: counts of non-heading blocks with some length
    content_counts = []
    for i, idx in enumerate(indices_sorted):
        end = indices_sorted[i+1] if i+1 < len(indices_sorted) else n_blocks
        cnt = 0
        for j in range(idx+1, end):
            b = blocks[j]
            if len(b.tokens) > 5 and not is_heading_like(b):
                cnt += 1
        content_counts.append(cnt)
    avg_content = statistics.mean(content_counts) if content_counts else 0.0
    # Penalize sequences where agenda items follow one another with no text blocks
    between_item_counts = content_counts[:-1] if len(content_counts) >= 2 else []
    zero_content_pairs = sum(1 for c in between_item_counts if c == 0)
    zero_content_ratio = (
        zero_content_pairs / len(between_item_counts) if between_item_counts else 0.0
    )
    zero_content_penalty = max(0.0, 1.0 - 1.5 * zero_content_ratio)

    # Good if avg_content >= 2, then apply gap penalty
    content_score = min(1.0, avg_content / 2.0) * zero_content_penalty
    diagnostics["avg_content_blocks"] = avg_content
    diagnostics["zero_content_pairs"] = zero_content_pairs
    diagnostics["zero_content_penalty"] = zero_content_penalty
    diagnostics["content_score"] = content_score

    # Position: first item not too late, last item not at very end
    first_rel = indices_sorted[0] / max(1, n_blocks - 1)
    last_rel = indices_sorted[-1] / max(1, n_blocks - 1)
    # Want first_rel < 0.4, last_rel < 0.9
    pos_score = 1.0
    if first_rel > 0.4:
        pos_score *= max(0.0, (0.8 - first_rel) / 0.4)
    if last_rel > 0.9:
        pos_score *= max(0.0, (1.0 - last_rel) / 0.1)
    diagnostics["first_rel"] = first_rel
    diagnostics["last_rel"] = last_rel
    diagnostics["position_score"] = pos_score

    # Weighted sum
    score = (
        0.35 * count_score
        + 0.25 * spacing_score
        + 0.25 * content_score
        + 0.15 * pos_score
    )
    diagnostics["total_score"] = score
    return AgendaPatternResult(name, indices_sorted, score, diagnostics)


def detect_best_agenda(blocks: List[Block]) -> Tuple[AgendaPatternResult, List[AgendaPatternResult]]:
    candidates: Dict[str, List[int]] = {
        f"numbered_{name}": agenda_pattern_numbered(blocks, name)
        for name in AGENDA_NUMBER_PATTERNS
    }
    candidates.update(
        {
            "all_caps_short": agenda_pattern_all_caps_short(blocks),
            "bullets_under_agenda": agenda_pattern_bullets_under_agenda(blocks),
        }
    )
    results = [
        score_agenda_candidates(name, idxs, blocks)
        for name, idxs in candidates.items()
    ]
    best = max(results, key=lambda r: r.score)
    return best, results


# -------------------------------------------------------------------
# Speaker-start detection & scoring
# -------------------------------------------------------------------

def build_speaker_aliases(names: List[str]) -> Dict[str, List[str]]:
    """
    Build simple alias list for each canonical speaker name:
    - full name
    - first name
    - last name
    """
    aliases: Dict[str, List[str]] = {}
    for name in names:
        name = name.strip()
        if not name:
            continue
        parts = name.split()
        base_aliases = {name}
        if len(parts) >= 1:
            base_aliases.add(parts[0])      # first name
        if len(parts) >= 2:
            base_aliases.add(parts[-1])     # last name
        aliases[name] = sorted(base_aliases, key=len, reverse=True)
    return aliases


def _find_alias_in_tokens(
    block: Block,
    speaker_aliases: Dict[str, List[str]],
    max_tokens: int,
    require_colon: bool,
) -> Optional[str]:
    """Return canonical speaker name if alias found within first max_tokens."""
    tokens = block.tokens[:max_tokens]
    prefix_text = " ".join(tokens)
    for canonical, aliases in speaker_aliases.items():
        for alias in aliases:
            # Word boundary match
            m = re.search(rf"\b{re.escape(alias)}\b", prefix_text)
            if not m:
                continue
            # Check colon requirement
            if require_colon:
                # There should be a colon or dash after the alias
                after = prefix_text[m.end():]
                if ":" not in after and "-" not in after and "–" not in after and "—" not in after:
                    continue
            return canonical
    return None


def speaker_pattern_strict(blocks: List[Block], speaker_aliases: Dict[str, List[str]]) -> List[Tuple[int, str]]:
    """Alias in first 8 tokens and followed by colon/dash."""
    starts: List[Tuple[int, str]] = []
    for b in blocks:
        speaker = _find_alias_in_tokens(b, speaker_aliases, max_tokens=8, require_colon=True)
        if speaker:
            starts.append((b.index, speaker))
    return starts


def speaker_pattern_relaxed(blocks: List[Block], speaker_aliases: Dict[str, List[str]]) -> List[Tuple[int, str]]:
    """Alias in first 8 tokens (colon not required)."""
    starts: List[Tuple[int, str]] = []
    for b in blocks:
        speaker = _find_alias_in_tokens(b, speaker_aliases, max_tokens=8, require_colon=False)
        if speaker:
            starts.append((b.index, speaker))
    return starts


def score_speaker_candidates(
    name: str,
    starts: List[Tuple[int, str]],
    blocks: List[Block],
    speaker_list: List[str],
    pattern_sources: int = 1,
) -> SpeakerPatternResult:
    diagnostics: Dict[str, Any] = {}
    n_blocks = len(blocks)
    m = len(starts)
    diagnostics["num_starts"] = m

    if m == 0:
        return SpeakerPatternResult(name, starts, 0.0, diagnostics)

    # Number of starts vs doc length
    ratio = m / max(1, n_blocks)
    # Want something like 0.05–0.6 of blocks being starts, soft constraints:
    if 0.05 <= ratio <= 0.6:
        count_score = 1.0
    elif ratio < 0.05:
        count_score = ratio / 0.05
    else:
        count_score = (1.0 - ratio) / 0.4 if ratio < 1.0 else 0.0
    count_score = max(0.0, min(1.0, count_score))
    diagnostics["count_score"] = count_score
    diagnostics["ratio_starts"] = ratio

    # Speaker coverage
    speakers_found = {s for _, s in starts}
    coverage = len(speakers_found) / max(1, len(speaker_list))
    coverage_score = min(1.0, coverage * 2.0)  # 0.5 coverage -> 1
    diagnostics["speaker_coverage"] = coverage
    diagnostics["coverage_score"] = coverage_score

    # Turn length distribution: gaps between start indices
    starts_sorted = sorted(starts, key=lambda x: x[0])
    gaps = []
    for i in range(len(starts_sorted) - 1):
        start_idx = starts_sorted[i][0]
        next_idx = starts_sorted[i+1][0]
        gaps.append(max(1, next_idx - start_idx))
    if gaps:
        median_gap = statistics.median(gaps)
    else:
        median_gap = n_blocks
    # Good if median_gap between 1 and ~6
    if 1 <= median_gap <= 6:
        gap_score = 1.0
    elif median_gap < 1:
        gap_score = 0.5
    else:
        gap_score = max(0.0, (12 - median_gap) / 12.0)
    diagnostics["median_gap"] = median_gap
    diagnostics["gap_score"] = gap_score

    # Position: avoid header zone only
    header_cutoff = max(2, int(0.1 * n_blocks))
    non_header_starts = sum(1 for idx, _ in starts if idx > header_cutoff)
    pos_ratio = non_header_starts / m
    pos_score = pos_ratio  # want most starts outside header region
    diagnostics["pos_score"] = pos_score

    # Content quality proxy: treat grouped spans as candidate minutes and score length/format
    spans = _build_raw_spans(blocks, starts, [])
    span_quality_scores = [minute_span_quality(span, blocks) for span in spans]
    if span_quality_scores:
        quality_score = statistics.mean(span_quality_scores)
        diagnostics["span_quality_median"] = statistics.median(span_quality_scores)
    else:
        quality_score = 0.0
        diagnostics["span_quality_median"] = 0.0
    diagnostics["span_quality_score"] = quality_score

    combo_penalty = 0.05 * max(0, pattern_sources - 1)

    score = (
        0.30 * count_score
        + 0.25 * coverage_score
        + 0.20 * gap_score
        + 0.15 * pos_score
        + 0.10 * quality_score
        - combo_penalty
    )
    score = max(0.0, score)
    diagnostics["total_score"] = score
    return SpeakerPatternResult(name, sorted(starts, key=lambda x: x[0]), score, diagnostics)


def detect_best_speakers(
    blocks: List[Block], speaker_names: List[str]
) -> Tuple[SpeakerPatternResult, List[SpeakerPatternResult]]:
    aliases = build_speaker_aliases(speaker_names)
    base_candidates = {
        "strict_alias_colon": speaker_pattern_strict(blocks, aliases),
        "relaxed_alias": speaker_pattern_relaxed(blocks, aliases),
    }

    # Allow combinations of patterns with a small penalty to encourage consistent formats
    candidates: Dict[str, Tuple[List[Tuple[int, str]], int]] = {
        name: (starts, 1) for name, starts in base_candidates.items()
    }
    combined = list(base_candidates.items())
    if combined:
        merged_starts: List[Tuple[int, str]] = []
        for _, starts in combined:
            merged_starts.extend(starts)
        # Deduplicate by index while preserving the earliest occurrence per block
        merged_dict: Dict[int, str] = {}
        for idx, sp in sorted(merged_starts, key=lambda x: x[0]):
            merged_dict.setdefault(idx, sp)
        candidates["combined_speaker_patterns"] = (list(merged_dict.items()), len(combined))

    results = [
        score_speaker_candidates(name, starts, blocks, speaker_names, pattern_sources)
        for name, (starts, pattern_sources) in candidates.items()
    ]
    best = max(results, key=lambda r: r.score)
    return best, results


# -------------------------------------------------------------------
# Minute grouping (how minutes are concluded)
# -------------------------------------------------------------------

def compute_agenda_id_for_block(block_idx: int, agenda_indices: List[int]) -> Optional[int]:
    if not agenda_indices:
        return None
    # map to nearest preceding agenda index
    prev = [idx for idx in agenda_indices if idx <= block_idx]
    if not prev:
        return None
    return max(prev)


def _build_raw_spans(
    blocks: List[Block],
    speaker_starts: List[Tuple[int, str]],
    agenda_indices: List[int],
) -> List[MinuteSpan]:
    """Construct raw spans without filtering/quality checks."""
    spans: List[MinuteSpan] = []
    if not speaker_starts:
        return spans

    n_blocks = len(blocks)
    agenda_indices_sorted = sorted(agenda_indices)
    speaker_starts_sorted = sorted(speaker_starts, key=lambda x: x[0])

    # Quick lookup sets
    speaker_start_set = {idx for idx, _ in speaker_starts_sorted}
    agenda_idx_set = set(agenda_indices_sorted)

    for i, (start_idx, speaker_id) in enumerate(speaker_starts_sorted):
        # determine potential end boundaries
        # next speaker-start
        next_speaker_idx = (
            speaker_starts_sorted[i + 1][0]
            if i + 1 < len(speaker_starts_sorted)
            else n_blocks
        )
        # next agenda index after start_idx
        next_agenda_idx = min(
            (idx for idx in agenda_indices_sorted if idx > start_idx),
            default=n_blocks,
        )

        hard_end = min(next_speaker_idx, next_agenda_idx)

        end_idx = start_idx
        for j in range(start_idx + 1, hard_end):
            b = blocks[j]
            # big gap
            if b.line_breaks_before > 2:
                break
            # Don't cross another detected start
            if j in speaker_start_set or j in agenda_idx_set:
                break
            end_idx = j

        for block_idx in range(start_idx, end_idx + 1):
            agenda_id = compute_agenda_id_for_block(block_idx, agenda_indices_sorted)
            spans.append(
                MinuteSpan(
                    block_idx,
                    block_idx,
                    speaker_id,
                    agenda_id,
                )
            )
    return spans


def _after_speaker_text(block: Block, speaker_id: str) -> str:
    first_line = block.raw_text.splitlines()[0].strip()
    m = re.search(rf"{re.escape(speaker_id)}\s*[:\-–—]?\s*(.*)", first_line, re.I)
    if m:
        return m.group(1).strip()
    return first_line


def minute_span_quality(span: MinuteSpan, blocks: List[Block]) -> float:
    """
    Score a span by length and formatting:
    - Bonus if the speaker line includes clear punctuation (:
      or -) after the name.
    - Penalize extremely short lead text after the name.
    - Prefer total span length between 100 and 1000 characters.
    """

    start_block = blocks[span.start_idx]
    after_text = _after_speaker_text(start_block, span.speaker_id or "")
    after_len = len(after_text)
    has_clear_prefix = bool(
        re.search(rf"{re.escape(span.speaker_id or '')}\s*[:\-–—]\s", start_block.raw_text, re.I)
    )

    # Aggregate text for length evaluation
    span_text = "\n".join(
        blocks[i].raw_text.strip() for i in range(span.start_idx, span.end_idx + 1)
    )
    span_len = len(span_text)

    if 100 <= span_len <= 1000:
        length_score = 1.0
    elif span_len < 100:
        # Emphasize how little content exists between one speaker name and the next.
        # Very short spans (often just a single name line) should contribute almost
        # no quality signal.
        length_score = max(0.0, (span_len / 100.0) ** 2)
    else:
        # decay after 1000 characters, dropping to 0 once we double the target range
        length_score = max(0.0, 1.0 - (span_len - 1000) / 1000.0)

    short_penalty = 0.0
    if after_len < 20:
        short_penalty = 0.6
    elif after_len < 60:
        short_penalty = 0.3

    adjacency_penalty = 0.0
    if span.end_idx == span.start_idx:
        # Next speaker/agenda follows immediately after a line break; penalize hard
        # when there is little body text anchored to the speaker name.
        adjacency_penalty = 0.6 * max(0.0, 1.0 - min(span_len, 120) / 120.0)

    score = length_score - short_penalty - adjacency_penalty
    if has_clear_prefix:
        score += 0.2

    return max(0.0, min(1.0, score))


def group_minutes(
    blocks: List[Block],
    speaker_starts: List[Tuple[int, str]],
    agenda_indices: List[int],
) -> List[MinuteSpan]:
    """
    Group minutes as spans starting at speaker-starts.
    End when we hit:
      - next speaker-start
      - next agenda heading
      - or a big vertical gap (line_breaks_before > 2).
    """
    raw_spans = _build_raw_spans(blocks, speaker_starts, agenda_indices)
    if not raw_spans:
        return []

    has_agenda = bool(agenda_indices)
    scored_spans: List[MinuteSpan] = []
    for span in raw_spans:
        if has_agenda and span.agenda_id is None:
            # If we have an agenda, discard pre-agenda items.
            continue
        span.quality = minute_span_quality(span, blocks)
        scored_spans.append(span)

    if not has_agenda:
        # Without an agenda, keep moderately reasonable spans.
        return [s for s in scored_spans if s.quality >= 0.1]

    spans_by_agenda: Dict[int, List[MinuteSpan]] = {}
    for span in scored_spans:
        if span.agenda_id is None:
            continue
        spans_by_agenda.setdefault(span.agenda_id, []).append(span)

    filtered: List[MinuteSpan] = []
    median_by_agenda: Dict[int, float] = {}
    for agenda_id, spans in spans_by_agenda.items():
        if not spans:
            continue
        median_by_agenda[agenda_id] = statistics.median(s.quality for s in spans)

    global_agenda_median = (
        statistics.median(median_by_agenda.values()) if median_by_agenda else None
    )

    for agenda_id, spans in spans_by_agenda.items():
        # Drop the whole section if everything looks bad.
        if all(s.quality < 0.35 for s in spans):
            continue
        # If this agenda's spans are dramatically worse than the global median agenda
        # quality, drop the entire chunk. Use both a relative and an absolute gap to
        # guard against borderline medians.
        if global_agenda_median and agenda_id in median_by_agenda:
            agenda_median = median_by_agenda[agenda_id]
            if (
                agenda_median < 0.5 * global_agenda_median
                and (global_agenda_median - agenda_median) >= 0.2
            ):
                continue
        filtered.extend(spans)
    return filtered


# -------------------------------------------------------------------
# Debug helpers
# -------------------------------------------------------------------

def _agenda_result_to_dict(result: AgendaPatternResult) -> Dict[str, Any]:
    return {
        "pattern_name": result.pattern_name,
        "score": result.score,
        "indices": result.indices,
        "diagnostics": result.diagnostics,
    }


def _speaker_result_to_dict(result: SpeakerPatternResult) -> Dict[str, Any]:
    return {
        "pattern_name": result.pattern_name,
        "score": result.score,
        "starts": result.starts,
        "diagnostics": result.diagnostics,
    }


def _span_to_dict(span: MinuteSpan, blocks: List[Block]) -> Dict[str, Any]:
    preview = ""
    if 0 <= span.start_idx < len(blocks):
        preview = blocks[span.start_idx].raw_text.replace("\n", " ")[:160]
    return {
        "start_idx": span.start_idx,
        "end_idx": span.end_idx,
        "speaker_id": span.speaker_id,
        "agenda_id": span.agenda_id,
        "quality": span.quality,
        "start_preview": preview,
    }


def _block_to_dict(block: Block) -> Dict[str, Any]:
    return {
        "index": block.index,
        "raw_text": block.raw_text,
        "tokens": block.tokens,
        "is_bullet": block.is_bullet,
        "is_all_caps": block.is_all_caps,
        "line_breaks_before": block.line_breaks_before,
        "line_breaks_after": block.line_breaks_after,
        "is_bold": block.is_bold,
        "is_italic": block.is_italic,
        "is_underlined": block.is_underlined,
        "heading_level": block.heading_level,
    }


def build_debug_report(
    input_path: Path,
    blocks: List[Block],
    agenda_best: AgendaPatternResult,
    agenda_candidates: List[AgendaPatternResult],
    speaker_best: SpeakerPatternResult,
    speaker_candidates: List[SpeakerPatternResult],
    spans: List[MinuteSpan],
    speaker_names: List[str],
) -> Dict[str, Any]:
    return {
        "input_file": str(input_path),
        "num_blocks": len(blocks),
        "speaker_names": speaker_names,
        "blocks": [_block_to_dict(b) for b in blocks],
        "agenda": {
            "best": _agenda_result_to_dict(agenda_best),
            "candidates": [_agenda_result_to_dict(r) for r in agenda_candidates],
        },
        "speakers": {
            "best": _speaker_result_to_dict(speaker_best),
            "candidates": [_speaker_result_to_dict(r) for r in speaker_candidates],
        },
        "spans": [_span_to_dict(span, blocks) for span in spans],
    }


# -------------------------------------------------------------------
# Simple CLI printing
# -------------------------------------------------------------------

def print_summary(
    blocks: List[Block],
    agenda_result: AgendaPatternResult,
    speaker_result: SpeakerPatternResult,
    spans: List[MinuteSpan],
):
    print("=== Agenda Pattern ===")
    print(f"Chosen: {agenda_result.pattern_name} (score={agenda_result.score:.3f})")
    print("Diagnostics:", agenda_result.diagnostics)
    print("Agenda headings at blocks:", agenda_result.indices)
    for idx in agenda_result.indices:
        b = blocks[idx]
        print(f"  [{idx}] {b.raw_text.splitlines()[0][:80]}")

    print("\n=== Speaker Pattern ===")
    print(f"Chosen: {speaker_result.pattern_name} (score={speaker_result.score:.3f})")
    print("Diagnostics:", speaker_result.diagnostics)
    print("Speaker starts (first 80 chars):")
    for idx, sp in speaker_result.starts[:20]:
        clean = blocks[idx].raw_text.replace("\n", " ")[:80]
        print(f"  [{idx}] {sp}: {clean}")
    if len(speaker_result.starts) > 20:
        print(f"  ... {len(speaker_result.starts) - 20} more")

    print("\n=== Minute Spans (first 10) ===")
    for span in spans[:10]:
        text = blocks[span.start_idx].raw_text.replace("\n", " ")[:80]
        print(
            f"  span {span.start_idx}-{span.end_idx} | speaker={span.speaker_id} "
            f"| agenda_block={span.agenda_id} | '{text}'"
        
        )
    if len(spans) > 10:
        print(f"  ... {len(spans) - 10} more")


# -------------------------------------------------------------------
# Streamlit visualization
# -------------------------------------------------------------------

def block_to_html(block: Block) -> str:
    """Return safe HTML for a block with lightweight formatting hints."""
    text = html.escape(block.raw_text).replace("\n", "<br>")
    prefix = ""
    if block.heading_level:
        prefix = f'<span class="heading-label">Heading {block.heading_level}</span> '
    if block.is_bold:
        text = f"<strong>{text}</strong>"
    if block.is_italic:
        text = f"<em>{text}</em>"
    if block.is_underlined:
        text = f"<u>{text}</u>"
    if block.is_bullet and not text.lstrip().startswith("&#8226;"):
        text = f"&bull; {text}"
    return f"{prefix}{text}"


def _safe_json(obj: Any) -> str:
    """Serialize to JSON safe for embedding inside <script> tags."""

    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def build_membership(
    blocks: List[Block],
    agenda_result: AgendaPatternResult,
    speaker_result: SpeakerPatternResult,
    spans: List[MinuteSpan],
) -> Dict[int, Dict[str, bool]]:
    agenda_set: set[int] = set(agenda_result.indices)
    speaker_starts = {idx for idx, _ in speaker_result.starts}
    minute_blocks: set[int] = set()
    for span in spans:
        minute_blocks.update(range(span.start_idx, span.end_idx + 1))

    membership: Dict[int, Dict[str, bool]] = {}
    for block in blocks:
        is_agenda = block.index in agenda_set
        membership[block.index] = {
            "agenda": is_agenda,
            "speaker": block.index in speaker_starts,
            "minute": block.index in minute_blocks and not is_agenda,
        }
    return membership


def build_block_embeddings(blocks: List[Block], speaker_names: List[str]) -> List[List[float]]:
    speaker_tokens = set()
    for name in speaker_names:
        parts = name.split()
        speaker_tokens.update(p.lower() for p in parts if p)

    embeddings: List[List[float]] = []
    for block in blocks:
        text = block.raw_text
        first_line = text.splitlines()[0] if text else ""
        length_ratio = len(text) / (len(text) + 100)

        tokens_lower = [t.lower() for t in block.tokens[:6]]
        prefix_text = " ".join(tokens_lower)
        name_in_prefix = any(tok in speaker_tokens for tok in tokens_lower)
        name_with_colon = False
        if speaker_tokens and block.tokens:
            name_pattern = r"|".join(re.escape(tok) for tok in speaker_tokens if tok)
            if name_pattern:
                name_with_colon = bool(re.search(rf"^(?:{name_pattern})[^\n]*[:\-–—]", first_line, re.I))

        starts_with_number_dot = bool(re.match(r"^\s*\d+\.\s+", first_line))
        starts_with_number_paren = bool(re.match(r"^\s*\d+\)\s+", first_line))
        starts_with_number_mix = bool(re.match(r"^\s*\d+(?:\.\d+)*[.)]\s+", first_line))
        bullet_dash = bool(re.match(r"^\s*-[^-]?\s+", first_line))
        bullet_star = bool(re.match(r"^\s*\*\s+", first_line))
        bullet_dot = bool(re.match(r"^\s*[•●]\s+", first_line))
        numbered_bullet = bool(re.match(r"^\s*[\-\*•●]\s*\d+", first_line))

        leading_tab = text.startswith("\t")
        leading_indent = bool(re.match(r"^ {4,}", text))

        starts_with_caps_name = bool(re.match(r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?", first_line))
        caps_with_punct = bool(re.match(r"^[A-Z][A-Za-z]+\s*[:\-–—]", first_line))

        has_colon = ":" in first_line
        has_semicolon = ";" in first_line
        has_dash = "-" in first_line
        has_mdash = "—" in first_line or "–" in first_line
        has_bullet_char = any(ch in first_line for ch in ["•", "●", "▪", "–", "—"])

        heading_flags = [
            float(block.heading_level == lvl) for lvl in (1, 2, 3)
        ]
        other_heading_flag = float(block.heading_level is not None and block.heading_level not in {1, 2, 3})

        feature_vector: List[float] = [
            length_ratio,
            float(block.is_bold),
            float(block.is_italic),
            float(block.is_underlined),
            float(block.heading_level is not None),
            *heading_flags,
            other_heading_flag,
            float(block.is_all_caps),
            float(block.is_bullet),
            float(bullet_dash),
            float(bullet_star),
            float(bullet_dot),
            float(numbered_bullet),
            float(starts_with_number_dot),
            float(starts_with_number_paren),
            float(starts_with_number_mix),
            float(leading_tab),
            float(leading_indent),
            float(has_colon),
            float(has_semicolon),
            float(has_dash),
            float(has_mdash),
            float(has_bullet_char),
            float(name_in_prefix),
            float(name_with_colon),
            float(starts_with_caps_name),
            float(caps_with_punct),
            float(prefix_text.count("\t") > 0),
        ]

        embeddings.append(feature_vector)

    return embeddings


def normalize_embeddings(embeddings: List[List[float]]) -> List[List[float]]:
    if not embeddings:
        return embeddings

    num_dims = len(embeddings[0])
    stdevs: List[float] = []
    for dim in range(num_dims):
        values = [vec[dim] for vec in embeddings]
        stdev = statistics.pstdev(values)
        stdevs.append(stdev if stdev > 0 else 1.0)

    normalized: List[List[float]] = []
    for vec in embeddings:
        normalized.append([val / stdevs[i] for i, val in enumerate(vec)])

    return normalized


def render_html_blocks(
    blocks: List[Block],
    membership: Dict[int, Dict[str, bool]],
    spans: Optional[List[MinuteSpan]] = None,
    speaker_names: Optional[List[str]] = None,
    template_entries: Optional[List[Dict[str, Any]]] = None,
    latest_template: Optional[Dict[str, Any]] = None,
    queue_state: Optional[Dict[str, Any]] = None,
    template_debug: bool = False,
):
    embeddings = build_block_embeddings(blocks, speaker_names or [])

    agenda_flags = [membership.get(block.index, {}).get("agenda", False) for block in blocks]
    minute_flags = [
        membership.get(block.index, {}).get("minute", False) and not membership.get(block.index, {}).get("agenda", False)
        for block in blocks
    ]

    span_payload = []
    for span in spans or []:
        span_payload.append(
            {
                "start": span.start_idx,
                "end": span.end_idx,
                "speaker": span.speaker_id,
                "agenda": span.agenda_id,
            }
        )

    block_divs = []
    for i, block in enumerate(blocks):
        classes = ["doc-block"]
        meta = membership.get(block.index, {})

        for key in ("agenda", "speaker", "minute"):
            if meta.get(key):
                classes.append(key)

        if meta.get("agenda"):
            classes.append("agenda")

        data_tags = " ".join(key for key in ("agenda", "speaker", "minute") if meta.get(key))
        block_divs.append(
            f"""
            <div class=\"{' '.join(classes)}\" data-index=\"{i}\" data-tags=\"{data_tags}\">
                <div class=\"block-inner\">
                    <div class=\"block-number\">{i + 1}</div>
                    <div class=\"block-text\">{block_to_html(block)}</div>
                </div>
            </div>
            """
        )

    embeddings_json = _safe_json(embeddings)
    agenda_json = _safe_json(agenda_flags)
    minute_json = _safe_json(minute_flags)
    spans_json = _safe_json(span_payload)
    block_texts_json = _safe_json([block.raw_text for block in blocks])
    template_json = _safe_json(template_entries or [])
    latest_template_json = _safe_json(latest_template or {})
    fallback_label = CURRENT_DOC.name if CURRENT_DOC else ""
    queue_state_json = _safe_json(
        queue_state or {"current": 1, "total": 1, "label": fallback_label}
    )
    template_debug_flag = "true" if template_debug else "false"

    full_html = f"""
    <style>
        .blocks-container {{
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        .doc-block {{
            border: 1px solid #ddd;
            border-radius: 0.35rem;
            margin-bottom: 0.35rem;
            background-color: #ffffff;
            transition: background-color 0.15s ease-in-out;
            cursor: pointer;
        }}
        .doc-block.selected {{
            background-color: #cce5ff;
        }}
        .doc-block.agenda {{
            background-color: #fff3cd;
            border-color: #ffda6a;
        }}
        .doc-block.agenda-locked {{
            background-color: #d1e7dd;
            border-color: #95d5b2;
        }}
        .doc-block.minute {{
            background-color: #cce5ff;
            border-color: #7cb4ff;
        }}
        .doc-block.locked {{
            cursor: default;
        }}
        .block-inner {{
            display: flex;
            align-items: flex-start;
            padding: 0.4rem 0.6rem;
        }}
        .block-number {{
            flex: 0 0 auto;
            min-width: 2.5rem;
            text-align: right;
            margin-right: 0.75rem;
            font-weight: 600;
            color: #555;
            user-select: none;
        }}
        .block-text {{
            flex: 1 1 auto;
            white-space: normal;
            word-wrap: break-word;
        }}
        .heading-label {{
            display: inline-block;
            margin-right: 0.35rem;
            padding: 0.05rem 0.35rem;
            background: #f1f3f4;
            border-radius: 0.25rem;
            font-size: 0.85rem;
            color: #5f6368;
        }}
        .toolbar {{
            margin-bottom: 0.5rem;
        }}
        .toolbar-actions {{
            display: flex;
            gap: 0.5rem;
            flex-wrap: wrap;
            align-items: center;
        }}
        .template-bar {{
            margin-top: 0.5rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
            flex-wrap: wrap;
        }}
        .template-group {{
            display: flex;
            gap: 0.5rem;
            align-items: center;
            flex-wrap: wrap;
        }}
        .template-group input[type="text"],
        .template-group select {{
            padding: 0.35rem 0.5rem;
            border: 1px solid #d1d5db;
            border-radius: 0.35rem;
            min-width: 10rem;
        }}
        .template-notice {{
            color: #374151;
            font-size: 0.9rem;
        }}
        .queue-label {{
            font-weight: 600;
            color: #1f2937;
        }}
        .smart-toggle {{
            border: 1px solid #6c757d;
            background: #ffffff;
            color: #343a40;
            border-radius: 0.4rem;
            padding: 0.35rem 0.65rem;
            cursor: pointer;
            font-size: 0.95rem;
            transition: background-color 0.15s ease, color 0.15s ease;
        }}
        .smart-toggle.active {{
            background: #343a40;
            color: #ffffff;
        }}
        .smart-toggle:disabled {{
            cursor: not-allowed;
            opacity: 0.6;
        }}
        .minutes-view {{
            border-top: 1px solid #e5e7eb;
            margin-top: 1rem;
            padding-top: 1rem;
        }}
        .minute-span {{
            border: 1px solid #e5e7eb;
            border-radius: 0.35rem;
            padding: 0.65rem;
            margin-bottom: 0.75rem;
            background: #f8fafc;
        }}
        .minute-header {{
            font-weight: 600;
            margin-bottom: 0.35rem;
        }}
        .minute-body {{
            white-space: pre-wrap;
        }}
        .hidden {{
            display: none;
        }}
        .sample-block {{
            margin-top: 0.75rem;
            padding: 0.75rem 0.85rem;
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 0.65rem;
        }}
        .sample-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.5rem;
            font-weight: 600;
            color: #111827;
        }}
        .sample-meter {{
            width: 100%;
            height: 12px;
            background: #e5e7eb;
            border-radius: 999px;
            overflow: hidden;
        }}
        .sample-meter-fill {{
            height: 100%;
            width: 0%;
            background: #ef4444;
            transition: width 0.25s ease, background 0.25s ease;
        }}
        .sample-description {{
            margin-top: 0.35rem;
            color: #374151;
            font-size: 0.95rem;
        }}
    </style>
    <div class=\"blocks-container\">
        <div class=\"toolbar\">
            <div class=\"toolbar-actions\">
                <button id=\"smart-select-toggle\" type=\"button\" class=\"smart-toggle\">
                    Smart select similar blocks: On
                </button>
                <button id=\"confirm-agenda\" type=\"button\" class=\"smart-toggle\">Confirm Agenda Items</button>
            </div>
            <div class=\"template-bar\">
                <div class=\"template-group\">
                    <button id=\"save-template-toggle\" type=\"button\" class=\"smart-toggle\">Save Template: Off</button>
                    <input id=\"template-name\" type=\"text\" placeholder=\"Template name\" value=\"{html.escape(latest_template.get('name', '') if latest_template else '')}\" />
                    <select id=\"template-select\"></select>
                    <button id=\"load-template\" type=\"button\" class=\"smart-toggle\">Load</button>
                    <button id=\"remove-template\" type=\"button\" class=\"smart-toggle\">Remove Template</button>
                    <span id=\"template-notice\" class=\"template-notice\"></span>
                </div>
                <div class=\"template-group\">
                    <span id=\"queue-label\" class=\"queue-label\"></span>
                </div>
            </div>
        </div>
        {''.join(block_divs)}
        <div id=\"minutes-view\" class=\"minutes-view hidden\"></div>
    </div>
    <script>
        const toggleButton = document.getElementById('smart-select-toggle');
        const SMART_SELECT_STORAGE_KEY = 'parsedoc-smart-select-enabled';
        const confirmButton = document.getElementById('confirm-agenda');
        const saveTemplateButton = document.getElementById('save-template-toggle');
        const templateNameInput = document.getElementById('template-name');
        const templateSelect = document.getElementById('template-select');
        const loadTemplateButton = document.getElementById('load-template');
        const removeTemplateButton = document.getElementById('remove-template');
        const templateNotice = document.getElementById('template-notice');
        const queueLabel = document.getElementById('queue-label');
        const templateDebugEnabled = {template_debug_flag};
        const embeddings = {embeddings_json};
        const agendaState = {agenda_json};
        const minuteState = {minute_json};
        const minuteSpans = {spans_json};
        const blockTexts = {block_texts_json};
        let templateEntries = {template_json};
        let activeTemplate = Object.keys({latest_template_json}).length ? {latest_template_json} : null;
        const queueState = {queue_state_json};
        const totalItems = embeddings.length;

        function blockPreview(idx, words = 8) {{
            const sourceTexts = typeof blockTexts !== 'undefined' && Array.isArray(blockTexts) ? blockTexts : [];
            const raw = (sourceTexts[idx] || '').toString().trim();
            if (!raw) return '';
            return raw.split(/\s+/).slice(0, words).join(' ');
        }}

        function loadSmartSelectPreference() {{
            if (typeof localStorage === 'undefined') return true;
            const stored = localStorage.getItem(SMART_SELECT_STORAGE_KEY);
            if (stored === null) return true;
            return stored === 'true';
        }}

        function persistSmartSelectPreference(isEnabled) {{
            if (typeof localStorage === 'undefined') return;
            localStorage.setItem(SMART_SELECT_STORAGE_KEY, isEnabled ? 'true' : 'false');
        }}

        let smartSelectEnabled = loadSmartSelectPreference();
        let agendaLocked = false;
        let minuteLocked = false;
        let selectionStage = 'agenda';
        let agendaSegments = new Array(totalItems).fill(0);
        let manualCache = {{ selected: {{}}, deselected: {{}} }};
        let manualHistory = {{ agenda: {{ selected: {{}}, deselected: {{}} }}, minutes: {{ selected: {{}}, deselected: {{}} }} }};
        const scalingCache = {{ agenda: null, minutes: null }};
        let saveTemplateEnabled = false;
        let templateApplied = {{ agenda: false, minutes: false }};
        let templateApplicationLog = {{
            agenda: {{ selected: new Set(), deselected: new Set() }},
            minutes: {{ selected: new Set(), deselected: new Set() }},
        }};
        let allBlocks = [];

        function invalidateScalingCache() {{
            scalingCache.agenda = null;
            scalingCache.minutes = null;
        }}

        function resetManualCache() {{
            manualCache = {{ selected: {{}}, deselected: {{}} }};
            invalidateScalingCache();
        }}

        function cloneManualCacheState(cache) {{
            const cloneEntries = (entries) => Object.fromEntries(Object.entries(entries || {{}}).map(([key, value]) => [
                key,
                {{
                    vector: value && Array.isArray(value.vector) ? [...value.vector] : value ? value.vector : null,
                    preview: (value && value.preview) || '',
                    sourceIndex: value && typeof value.sourceIndex === 'number' ? value.sourceIndex : null,
                }},
            ]));
            return {{
                selected: cloneEntries(cache.selected || {{}}),
                deselected: cloneEntries(cache.deselected || {{}}),
            }};
        }}

        function seedManualCacheFromTemplate(stage) {{
            resetManualCache();
            if (!activeTemplate || !activeTemplate[stage]) {{
                return;
            }}
            let selectIdx = -1;
            (activeTemplate[stage].selected || []).forEach((entry) => {{
                const vector = Array.isArray(entry) ? entry : Array.isArray(entry.vector) ? entry.vector : null;
                const preview = entry && typeof entry === 'object' ? entry.preview || '' : '';
                const sourceIndex = entry && typeof entry.sourceIndex === 'number' ? entry.sourceIndex : null;
                if (!Array.isArray(vector)) return;
                manualCache.selected[selectIdx] = {{ vector, preview, sourceIndex }};
                selectIdx -= 1;
            }});
            let deselectIdx = -1000;
            (activeTemplate[stage].deselected || []).forEach((entry) => {{
                const vector = Array.isArray(entry) ? entry : Array.isArray(entry.vector) ? entry.vector : null;
                const preview = entry && typeof entry === 'object' ? entry.preview || '' : '';
                const sourceIndex = entry && typeof entry.sourceIndex === 'number' ? entry.sourceIndex : null;
                if (!Array.isArray(vector)) return;
                manualCache.deselected[deselectIdx] = {{ vector, preview, sourceIndex }};
                deselectIdx -= 1;
            }});
            invalidateScalingCache();
        }}

        function resetTemplateImprint() {{
            templateApplicationLog = {{
                agenda: {{ selected: new Set(), deselected: new Set() }},
                minutes: {{ selected: new Set(), deselected: new Set() }},
            }};
        }}

        function resetTemplateImprintStage(stage) {{
            if (!templateApplicationLog[stage]) return;
            templateApplicationLog[stage].selected.clear();
            templateApplicationLog[stage].deselected.clear();
        }}

        function hasTemplateImprint(stage = null) {{
            const hasEntries = (bucket) => bucket.selected.size > 0 || bucket.deselected.size > 0;
            if (stage) return hasEntries(templateApplicationLog[stage]);
            return ['agenda', 'minutes'].some((name) => hasEntries(templateApplicationLog[name]));
        }}

        function updateTemplateNotice(message) {{
            if (!templateNotice) return;
            templateNotice.textContent = message || '';
        }}

        function updateTemplateControls() {{
            if (removeTemplateButton) {{
                removeTemplateButton.disabled = !activeTemplate && !hasTemplateImprint();
                removeTemplateButton.classList.toggle('active', !!activeTemplate);
            }}
        }}

        function clearTemplateState(stage) {{
            const targets = templateApplicationLog[stage];
            if (!targets) return;
            const applyFn = stage === 'agenda' ? applyAgenda : applyMinutes;
            const indices = new Set([
                ...Array.from(targets.selected.values()),
                ...Array.from(targets.deselected.values()),
            ]);
            if (!indices.size) return;

            applyFn(Array.from(indices), false);
            indices.forEach((idx) => {{
                delete manualCache.selected[idx];
                delete manualCache.deselected[idx];
            }});
            invalidateScalingCache();
            if (stage === 'agenda') {{
                recomputeAgendaSegments();
            }}
            refreshBlockClasses();
        }}

        function removeActiveTemplate() {{
            if (!activeTemplate && !hasTemplateImprint()) {{
                updateTemplateNotice('No template to remove.');
                return;
            }}

            ['agenda', 'minutes'].forEach((stage) => clearTemplateState(stage));
            resetTemplateImprint();
            activeTemplate = null;
            templateApplied = {{ agenda: false, minutes: false }};
            if (templateNameInput) {{
                templateNameInput.value = '';
            }}
            if (templateSelect) {{
                templateSelect.value = '';
            }}
            updateTemplateControls();
            updateTemplateNotice('Removed template selections.');
        }}

        function updateQueueLabel() {{
            if (!queueLabel) return;
            if (!queueState) {{
                queueLabel.textContent = '';
                return;
            }}
            const label = queueState.label || 'Current document';
            queueLabel.textContent = `Document ${{queueState.current || 1}} of ${{queueState.total || 1}}: ${{label}}`;
        }}

        async function refreshTemplates(desiredName = null) {{
            try {{
                const resp = await fetch('/templates');
                if (!resp.ok) return;
                const payload = await resp.json();
                templateEntries = payload.templates || [];
                if (templateSelect) {{
                    templateSelect.innerHTML = '';
                    templateEntries.forEach((entry) => {{
                        const opt = document.createElement('option');
                        opt.value = entry.name;
                        opt.textContent = `${{entry.name}} (${{entry.saved_at || ''}})`;
                        templateSelect.appendChild(opt);
                    }});
                    if (templateEntries.length) {{
                        templateSelect.value = desiredName || templateEntries[0].name;
                    }}
                }}
                const latest = payload.latest || null;
                if (latest && (!activeTemplate || desiredName === latest.name)) {{
                    activeTemplate = latest;
                    if (templateNameInput) {{
                        templateNameInput.value = latest.name || '';
                    }}
                    seedManualCacheFromTemplate(selectionStage);
                    templateApplied = {{ agenda: false, minutes: false }};
                    resetTemplateImprint();
                    updateTemplateControls();
                    applyTemplateIfAvailable(selectionStage);
                }}
                updateTemplateControls();
            }} catch (err) {{
                console.error('Unable to refresh templates', err);
            }}
        }}

        function snapshotHistory(stage) {{
            manualHistory[stage] = cloneManualCacheState(manualCache);
        }}

        function captureSelectionsAsManual(stage) {{
            const selectionState = stage === 'agenda' ? agendaState : minuteState;
            const snapshot = cloneManualCacheState(manualHistory[stage] || {{ selected: {{}}, deselected: {{}} }});

            selectionState.forEach((isSelected, idx) => {{
                if (!isSelected) return;
                snapshot.selected[idx] = {{
                    vector: getRawVector(idx),
                    preview: blockPreview(idx),
                    sourceIndex: idx,
                }};
                delete snapshot.deselected[idx];
            }});

            return snapshot;
        }}

        function snapshotSelectionsForTemplate() {{
            manualHistory.agenda = captureSelectionsAsManual('agenda');
            manualHistory.minutes = captureSelectionsAsManual('minutes');
        }}

        function serializeManualVectors(cache) {{
            const serializeEntries = (entries) =>
                Object.entries(entries || {{}})
                    .map(([idx, entry]) => {{
                        const vector = entry ? entry.vector : null;
                        return {{
                            vector,
                            preview: (entry && entry.preview) || blockPreview(Number(idx)),
                            sourceIndex: entry && typeof entry.sourceIndex === 'number' ? entry.sourceIndex : Number(idx),
                        }};
                    }})
                    .filter((entry) => Array.isArray(entry.vector));

            return {{
                selected: serializeEntries(cache.selected),
                deselected: serializeEntries(cache.deselected),
            }};
        }}

        async function maybeSaveTemplate() {{
            if (!saveTemplateEnabled) return;
            if (!templateNameInput) return;
            const templateName = templateNameInput.value.trim();
            if (!templateName) {{
                updateTemplateNotice('Enter a template name before saving.');
                return;
            }}

            snapshotSelectionsForTemplate();

            const payload = {{
                name: templateName,
                agenda: serializeManualVectors(manualHistory.agenda || {{}}),
                minutes: serializeManualVectors(manualHistory.minutes || {{}}),
            }};
            try {{
                const resp = await fetch('/templates', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify(payload),
                }});
                if (resp.ok) {{
                    updateTemplateNotice(`Saved template "${{templateName}}"`);
                    await refreshTemplates(templateName);
                }} else {{
                    updateTemplateNotice('Unable to save template.');
                }}
            }} catch (err) {{
                console.error('Unable to save template', err);
            }}
        }}

        async function loadTemplateByName(name) {{
            if (!name) return;
            try {{
                const resp = await fetch(`/templates/${{encodeURIComponent(name)}}`);
                if (!resp.ok) return;
                const payload = await resp.json();
                if (payload.template) {{
                    activeTemplate = payload.template;
                    if (templateNameInput) {{
                        templateNameInput.value = activeTemplate.name || '';
                    }}
                    seedManualCacheFromTemplate(selectionStage);
                    snapshotHistory(selectionStage === 'agenda' ? 'agenda' : 'minutes');
                    templateApplied = {{ agenda: false, minutes: false }};
                    resetTemplateImprint();
                    updateTemplateControls();
                    applyTemplateIfAvailable(selectionStage);
                    updateTemplateNotice(`Loaded template "${{activeTemplate.name}}"`);
                }}
            }} catch (err) {{
                console.error('Unable to load template', err);
            }}
        }}

        async function advanceQueueIfAvailable() {{
            try {{
                const resp = await fetch('/next-doc', {{ method: 'POST' }});
                if (!resp.ok) return;
                const payload = await resp.json();
                if (payload.next) {{
                    window.location.href = payload.next;
                    return;
                }}
                if (payload.done) {{
                    updateTemplateNotice('All uploaded documents have been processed.');
                }}
            }} catch (err) {{
                console.error('Unable to advance queue', err);
            }}
        }}

        async function emitEventToBackend(payload) {{
            const manualSelected = Object.keys(manualCache.selected).map((idx) => Number(idx)).sort((a, b) => a - b);
            const manualDeselected = Object.keys(manualCache.deselected).map((idx) => Number(idx)).sort((a, b) => a - b);
            const enriched = {{
                ...payload,
                timestamp: Date.now(),
                stage: selectionStage,
                selectedIndices: getSelectionIndices(),
                agendaIndices: getAgendaIndices(),
                minuteIndices: getMinuteIndices(),
                manualSelected,
                manualDeselected,
            }};
            try {{
                await fetch('/event', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify(enriched),
                }});
            }} catch (err) {{
                console.error('Failed to send event', err);
            }}
        }}

        function getAgendaIndices() {{
            return agendaState
                .map((flag, idx) => flag ? idx : -1)
                .filter((idx) => idx >= 0)
                .sort((a, b) => a - b);
        }}

        function getMinuteIndices() {{
            return minuteState
                .map((flag, idx) => flag ? idx : -1)
                .filter((idx) => idx >= 0)
                .sort((a, b) => a - b);
        }}

        function getSelectionIndices() {{
            return selectionStage === 'agenda' ? getAgendaIndices() : getMinuteIndices();
        }}

        function recomputeAgendaSegments() {{
            const agendaIndices = getAgendaIndices();
            const maxAgenda = agendaIndices.length;
            agendaSegments = agendaState.map((_, idx) => {{
                let segment = 0;
                for (let i = 0; i < agendaIndices.length; i++) {{
                    if (agendaIndices[i] <= idx) {{
                        segment += 1;
                    }}
                }}
                return maxAgenda > 0 ? segment / maxAgenda : 0;
            }});
            invalidateScalingCache();
        }}

        recomputeAgendaSegments();

        function dotProduct(a, b) {{
            let sum = 0;
            for (let i = 0; i < Math.min(a.length, b.length); i++) {{
                sum += a[i] * b[i];
            }}
            return sum;
        }}

        function cosineDistance(a, b) {{
            const dot = dotProduct(a, b);
            const normA = Math.sqrt(dotProduct(a, a)) || 1e-9;
            const normB = Math.sqrt(dotProduct(b, b)) || 1e-9;
            const cosineSim = dot / (normA * normB);
            return 1 - cosineSim;
        }}

        function normalizeVector(vec) {{
            const norm = Math.sqrt(vec.reduce((sum, val) => sum + val * val, 0)) || 1e-9;
            return vec.map((val) => val / norm);
        }}

        function computeMeans(vectors) {{
            if (!vectors.length) return [];
            const numDims = vectors[0].length;
            const sums = new Array(numDims).fill(0);
            vectors.forEach((vec) => {{
                for (let i = 0; i < numDims; i++) {{
                    sums[i] += vec[i];
                }}
            }});
            return sums.map((sum) => sum / vectors.length);
        }}

        function computeStdev(vectors, useSample = false) {{
            if (!vectors.length) return [];
            const means = computeMeans(vectors);
            const numDims = means.length;
            const denom = useSample && vectors.length > 1 ? vectors.length - 1 : vectors.length || 1;
            const sums = new Array(numDims).fill(0);
            vectors.forEach((vec) => {{
                for (let i = 0; i < numDims; i++) {{
                    const diff = vec[i] - means[i];
                    sums[i] += diff * diff;
                }}
            }});
            return sums.map((sum, idx) => {{
                if (useSample && vectors.length === 1) return 0;
                return Math.sqrt(sum / (denom || 1)) || 0;
            }});
        }}

        function getScalingVectors(includeAgendaFlag = false, includeSegment = false) {{
            const baseVectors = getAllVectors(includeAgendaFlag, includeSegment);
            const manualVectors = [
                ...getManualVectors(manualCache.selected),
                ...getManualVectors(manualCache.deselected),
            ];
            return manualVectors.length ? baseVectors.concat(manualVectors) : baseVectors;
        }}

        function getScalingForStage(includeAgendaFlag = false, includeSegment = false, stage = selectionStage) {{
            const key = stage === 'minutes' ? 'minutes' : 'agenda';
            if (scalingCache[key]) return scalingCache[key];
            const stdevs = computeStdev(getScalingVectors(includeAgendaFlag, includeSegment), false).map((value) => (value > 0 ? value : 1));
            scalingCache[key] = stdevs;
            return stdevs;
        }}

        function normalizeWithScaling(vector, includeAgendaFlag = false, stage = selectionStage, includeSegment = false) {{
            const stdevs = getScalingForStage(includeAgendaFlag, includeSegment, stage);
            return vector.map((value, idx) => (stdevs[idx] ? value / stdevs[idx] : value));
        }}

        function smartSelectFromVector(vector, includeAgendaFlag = false, exclusionMask = null, stage = selectionStage, includeSegment = false, debugCollector = null) {{
            if (!Array.isArray(vector)) return [];
            const previewText = (idx, words = 8) => {{
                if (typeof blockPreview === 'function') {{
                    return blockPreview(idx, words);
                }}
                const texts = typeof blockTexts !== 'undefined' && Array.isArray(blockTexts) ? blockTexts : [];
                const raw = (texts[idx] || '').toString().trim();
                if (!raw) return '';
                return raw.split(/\s+/).slice(0, words).join(' ');
            }};
            const normalizeWithScalingFn =
                typeof normalizeWithScaling === 'function'
                    ? normalizeWithScaling
                    : (vec) => vec;
            const normalizedVector = normalizeVector(
                normalizeWithScalingFn(vector, includeAgendaFlag, stage, includeSegment)
            );
            const candidates = embeddings
                .map((_, idx) => {{
                    const compareVec = normalizeVector(
                        normalizeWithScalingFn(
                            getVectorWithSegment(idx, includeAgendaFlag, includeSegment),
                            includeAgendaFlag,
                            stage,
                            includeSegment,
                        ),
                    );
                    const distance = cosineDistance(normalizedVector, compareVec);
                    return {{ idx, distance }};
                }})
                .filter((entry) => !(exclusionMask && exclusionMask[entry.idx]));

            if (!candidates.length) {{
                return [];
            }}

            candidates.sort((a, b) => a.distance - b.distance);
            const nearest = candidates[0].distance;
            const furthest = candidates[candidates.length - 1].distance;
            const denom = Math.max(1e-9, furthest - nearest);

            const selectedEntries = [];
            const processedCandidates = [];
            for (let i = 0; i < candidates.length; i++) {{
                const current = candidates[i];
                const nextDistance = i + 1 < candidates.length ? candidates[i + 1].distance : furthest;
                const distToItem = (current.distance - nearest) / denom;
                const distToNext = (totalItems - 1) * (nextDistance - current.distance) / denom;
                const cutoffValue = distToItem * distToNext;
                const rank = selectedEntries.length;
                processedCandidates.push({{
                    idx: current.idx,
                    distance: current.distance,
                    nextDistance,
                    cutoffValue,
                    preview: previewText(current.idx),
                }});
                if (cutoffValue > 0.2) {{
                    break;
                }}
                selectedEntries.push({{
                    idx: current.idx,
                    distance: current.distance,
                    cutoffValue,
                    preview: previewText(current.idx),
                    rank,
                }});
            }}

            if (typeof debugCollector === 'function') {{
                debugCollector({{
                    normalizedVector,
                    processedCandidates,
                    selectedPreviews: selectedEntries.map((entry) => ({{ idx: entry.idx, preview: entry.preview }})),
                    selected: selectedEntries,
                    includeAgendaFlag,
                    includeSegment,
                    stage,
                }});
            }}
            return selectedEntries;
        }}

        function applyTemplateVectors(stage) {{
            if (!activeTemplate || !activeTemplate[stage]) return;
            resetTemplateImprintStage(stage);
            const templateState = activeTemplate[stage] || {{}};
            const includeAgendaFlag = false;
            const includeSegment = false;
            const exclusionMask = stage === 'minutes' ? agendaState : null;
            const applyFn = stage === 'agenda' ? applyAgenda : applyMinutes;
            const targetState = stage === 'agenda' ? agendaState : minuteState;

            for (let i = 0; i < targetState.length; i++) {{
                targetState[i] = false;
            }}

            const resolutionCandidates = new Map();
            const resolutionTrace = {{}};
            const considerDecision = (decision) => {{
                const current = resolutionCandidates.get(decision.idx);
                const candidateCutoff = typeof decision.cutoffValue === 'number' ? decision.cutoffValue : Infinity;
                const currentCutoff = current && typeof current.cutoffValue === 'number' ? current.cutoffValue : Infinity;
                const candidateDistance = typeof decision.distance === 'number' ? decision.distance : Infinity;
                const currentDistance = current && typeof current.distance === 'number' ? current.distance : Infinity;
                const candidateRank = typeof decision.rank === 'number' ? decision.rank : Infinity;
                const currentRank = current && typeof current.rank === 'number' ? current.rank : Infinity;

                const candidateIsBetter =
                    (decision.isManual && !(current && current.isManual)) ||
                    candidateCutoff < currentCutoff ||
                    (candidateCutoff === currentCutoff && candidateDistance < currentDistance) ||
                    (candidateCutoff === currentCutoff && candidateDistance === currentDistance && candidateRank < currentRank) ||
                    (candidateCutoff === currentCutoff && candidateDistance === currentDistance && candidateRank === currentRank &&
                        decision.isManual && current && !current.isManual) ||
                    (candidateCutoff === currentCutoff && candidateDistance === currentDistance && candidateRank === currentRank &&
                        decision.state === 'selected' && current && current.state === 'deselected');

                const traceEntry = resolutionTrace[decision.idx] || {{ candidates: [] }};
                traceEntry.candidates.push(decision);
                resolutionTrace[decision.idx] = traceEntry;

                if (!current || candidateIsBetter) {{
                    resolutionCandidates.set(decision.idx, decision);
                }}
            }};

            const registerSelections = (entries = [], state = 'selected', templatePreview = '', sourceIndex = null) => {{
                entries.forEach((entry) => {{
                    considerDecision({{
                        ...entry,
                        state,
                        templatePreview,
                        sourceIndex,
                    }});
                }});
            }};
            const templateDebugLog = templateDebugEnabled
                ? {{
                      stage,
                      templateName: activeTemplate ? activeTemplate.name || '' : '',
                      timestamp: new Date().toISOString(),
                      selected: [],
                      deselected: [],
                  }}
                : null;
            (templateState.selected || []).forEach((entry) => {{
                const vector = Array.isArray(entry) ? entry : Array.isArray(entry.vector) ? entry.vector : null;
                const templatePreview = entry && typeof entry === 'object' ? entry.preview || '' : '';
                const sourceIndex = entry && typeof entry.sourceIndex === 'number' ? entry.sourceIndex : null;
                if (!Array.isArray(vector)) return;
                const collector = templateDebugLog
                    ? (trace) => {{
                          templateDebugLog.selected.push({{
                              vector,
                              templatePreview,
                              sourceIndex,
                              processedCandidates: trace.processedCandidates,
                              normalizedVector: trace.normalizedVector,
                              selectedIndices: trace.selected.map((entry) => entry.idx),
                              selectedPreviews: trace.selectedPreviews,
                              rankedSelections: trace.selected,
                          }});
                      }}
                    : null;
                const rankedSelections = smartSelectFromVector(
                    vector || [],
                    includeAgendaFlag,
                    exclusionMask,
                    stage,
                    includeSegment,
                    collector,
                );
                registerSelections(rankedSelections, 'selected', templatePreview, sourceIndex);
            }});

            (templateState.deselected || []).forEach((entry) => {{
                const vector = Array.isArray(entry) ? entry : Array.isArray(entry.vector) ? entry.vector : null;
                const templatePreview = entry && typeof entry === 'object' ? entry.preview || '' : '';
                const sourceIndex = entry && typeof entry.sourceIndex === 'number' ? entry.sourceIndex : null;
                if (!Array.isArray(vector)) return;
                const collector = templateDebugLog
                    ? (trace) => {{
                          templateDebugLog.deselected.push({{
                              vector,
                              templatePreview,
                              sourceIndex,
                              processedCandidates: trace.processedCandidates,
                              normalizedVector: trace.normalizedVector,
                              selectedIndices: trace.selected.map((entry) => entry.idx),
                              selectedPreviews: trace.selectedPreviews,
                              rankedSelections: trace.selected,
                          }});
                      }}
                    : null;
                const rankedSelections = smartSelectFromVector(
                    vector || [],
                    includeAgendaFlag,
                    exclusionMask,
                    stage,
                    includeSegment,
                    collector,
                );
                registerSelections(rankedSelections, 'deselected', templatePreview, sourceIndex);
            }});

            Object.entries(manualCache.selected || {{}})
                .filter(([idx]) => Number(idx) >= 0)
                .forEach(([idx, entry]) => {{
                    considerDecision({{
                        idx: Number(idx),
                        cutoffValue: 0,
                        distance: 0,
                        rank: -Infinity,
                        preview: (entry && entry.preview) || blockPreview(Number(idx)),
                        sourceIndex: entry && typeof entry.sourceIndex === 'number' ? entry.sourceIndex : Number(idx),
                        state: 'selected',
                        isManual: true,
                    }});
                }});

            Object.entries(manualCache.deselected || {{}})
                .filter(([idx]) => Number(idx) >= 0)
                .forEach(([idx, entry]) => {{
                    considerDecision({{
                        idx: Number(idx),
                        cutoffValue: 0,
                        distance: 0,
                        rank: -Infinity,
                        preview: (entry && entry.preview) || blockPreview(Number(idx)),
                        sourceIndex: entry && typeof entry.sourceIndex === 'number' ? entry.sourceIndex : Number(idx),
                        state: 'deselected',
                        isManual: true,
                    }});
                }});

            const filterAgenda = (idx) => !includeAgendaFlag || !agendaState[idx];
            const finalSelected = Array.from(resolutionCandidates.values())
                .filter((entry) => entry.state === 'selected')
                .filter((entry) => filterAgenda(entry.idx))
                .map((entry) => entry.idx);
            if (finalSelected.length) {{
                const changed = applyFn(finalSelected, true);
                changed.forEach((idx) => templateApplicationLog[stage].selected.add(idx));
            }}
            const finalDeselected = Array.from(resolutionCandidates.values())
                .filter((entry) => entry.state === 'deselected')
                .filter((entry) => filterAgenda(entry.idx))
                .map((entry) => entry.idx);
            if (finalDeselected.length) {{
                const changed = applyFn(finalDeselected, false);
                changed.forEach((idx) => templateApplicationLog[stage].deselected.add(idx));
            }}

            if (stage === 'agenda') {{
                recomputeAgendaSegments();
            }}
            refreshBlockClasses();
            templateApplied[stage] = true;

            if (templateDebugLog) {{
                templateDebugLog.candidatesEvaluatedAgainst = totalItems;
                templateDebugLog.resolution = Object.fromEntries(
                    Array.from(resolutionCandidates.entries()).map(([idx, decision]) => [
                        idx,
                        {{
                            chosenState: decision.state,
                            cutoffValue: decision.cutoffValue,
                            distance: decision.distance,
                            rank: decision.rank,
                            templatePreview: decision.templatePreview,
                            sourceIndex: decision.sourceIndex,
                            isManual: decision.isManual,
                            contenders: resolutionTrace[idx] ? resolutionTrace[idx].candidates : [],
                        }},
                    ]),
                );
                try {{
                    const logPayload = JSON.stringify(templateDebugLog, null, 2);
                    console.log('Template debug log:', logPayload);
                }} catch (err) {{
                    console.warn('Unable to serialize template debug log', err);
                }}
            }}
        }}

        function applyTemplateIfAvailable(stage) {{
            if (!activeTemplate || templateApplied[stage]) return;
            applyTemplateVectors(stage);
        }}

        function getRawVector(idx) {{
            return embeddings[idx] || [];
        }}

        function getVectorWithSegment(idx, includeAgendaFlag = false, includeSegment = false) {{
            const base = embeddings[idx] || [];
            const extras = [];
            if (includeSegment) {{
                extras.push(agendaSegments[idx] ?? 0);
            }}
            if (includeAgendaFlag) {{
                extras.push(agendaState[idx] ? 1 : 0);
            }}
            return [...base, ...extras];
        }}

        function getBaseVector(idx, includeAgendaFlag = false, includeSegment = false) {{
            const cacheEntry = manualCache.selected[idx] || manualCache.deselected[idx];
            if (cacheEntry && Array.isArray(cacheEntry.vector)) {{
                return cacheEntry.vector;
            }}
            return getVectorWithSegment(idx, includeAgendaFlag, includeSegment);
        }}

        function getAllVectors(includeAgendaFlag = false, includeSegment = false) {{
            return embeddings.map((_, idx) => getVectorWithSegment(idx, includeAgendaFlag, includeSegment));
        }}

        function getAllScaledVectors(includeAgendaFlag = false, includeSegment = false, stage = selectionStage) {{
            return getAllVectors(includeAgendaFlag, includeSegment).map((vec) => normalizeWithScaling(vec, includeAgendaFlag, stage));
        }}

        function getManualVectors(cache) {{
            return Object.values(cache)
                .map((entry) => entry.vector)
                .filter((vec) => Array.isArray(vec));
        }}

        function rescaleVector(baseVector, manualVectors, counterpartVectors, allVectors, minManualForScaling) {{
            if (!manualVectors.length && !counterpartVectors.length) {{
                return baseVector;
            }}

            const stdevAll = computeStdev(allVectors, false);
            const stdevManual = computeStdev(manualVectors, true);
            const meanManual = computeMeans(manualVectors);
            const meanCounterpart = computeMeans(counterpartVectors);

            const hasBoth = manualVectors.length > 0 && counterpartVectors.length > 0;
            const rescaled = baseVector.map((value, idx) => {{
                const allStdev = stdevAll[idx] || 0;
                const manualStdev = stdevManual[idx] || 0;
                const manualMean = meanManual[idx] || 0;
                const counterpartMean = meanCounterpart[idx] || 0;

                const baseTerm = manualVectors.length >= minManualForScaling
                    ? (1.1 * (allStdev || 1e-9)) / (manualStdev + (allStdev || 1e-9) / 10)
                    : 1;
                const diffTerm = hasBoth
                    ? (3 * Math.abs(manualMean - counterpartMean)) / (allStdev || 1e-9)
                    : 0;
                const multiplier = baseTerm + diffTerm;
                return value * multiplier;
            }});

            return normalizeVector(rescaled);
        }}

        function getVectorForAction(
            idx,
            includeAgendaFlag = false,
            actionType = null,
            stage = selectionStage,
            includeSegment = false,
        ) {{
            const baseVector = normalizeWithScaling(
                getBaseVector(idx, includeAgendaFlag, includeSegment),
                includeAgendaFlag,
                stage,
                includeSegment,
            );
            const manualSelectedVectors = getManualVectors(manualCache.selected).map((vec) =>
                normalizeWithScaling(vec, includeAgendaFlag, stage, includeSegment)
            );
            const manualDeselectedVectors = getManualVectors(manualCache.deselected).map((vec) =>
                normalizeWithScaling(vec, includeAgendaFlag, stage, includeSegment)
            );

            if (actionType === 'select') {{
                const hasTwoSelects = manualSelectedVectors.length >= 2;
                const hasBoth = manualSelectedVectors.length > 0 && manualDeselectedVectors.length > 0;
                if (hasTwoSelects || hasBoth) {{
                    return rescaleVector(
                        baseVector,
                        manualSelectedVectors,
                        manualDeselectedVectors,
                        getAllScaledVectors(includeAgendaFlag, includeSegment, stage),
                        2,
                    );
                }}
            }}

            if (actionType === 'deselect') {{
                const hasTwoDeselections = manualDeselectedVectors.length >= 2;
                const hasBoth = manualDeselectedVectors.length > 0 && manualSelectedVectors.length > 0;
                if (hasTwoDeselections || hasBoth) {{
                    return rescaleVector(
                        baseVector,
                        manualDeselectedVectors,
                        manualSelectedVectors,
                        getAllScaledVectors(includeAgendaFlag, includeSegment, stage),
                        2,
                    );
                }}
            }}

            return normalizeVector(baseVector);
        }}

        function distanceWithSegment(aIdx, bIdx, includeAgendaFlag = false, actionType = null, stage = selectionStage, includeSegment = false) {{
            return cosineDistance(
                getVectorForAction(aIdx, includeAgendaFlag, actionType, stage, includeSegment),
                getVectorForAction(bIdx, includeAgendaFlag, actionType, stage, includeSegment)
            );
        }}

        function recordManualCache(idx, isSelected, recordAsManual = true) {{
            if (!recordAsManual) return;

            const vector = getRawVector(idx);
            if (isSelected) {{
                manualCache.selected[idx] = {{ vector, preview: blockPreview(idx), sourceIndex: idx }};
                delete manualCache.deselected[idx];
            }} else {{
                manualCache.deselected[idx] = {{ vector, preview: blockPreview(idx), sourceIndex: idx }};
                delete manualCache.selected[idx];
            }}
            invalidateScalingCache();
        }}

        function updateToggleLabel() {{
            if (!toggleButton) return;
            toggleButton.textContent = smartSelectEnabled
                ? 'Smart select similar blocks: On'
                : 'Smart select similar blocks: Off';
            toggleButton.classList.toggle('active', smartSelectEnabled);
            persistSmartSelectPreference(smartSelectEnabled);
        }}

        function updateAgendaClass(el, isAgenda) {{
            const showAgenda = selectionStage === 'agenda';
            el.classList.toggle('agenda', showAgenda && isAgenda);
            el.classList.toggle('agenda-locked', !showAgenda && isAgenda);
            el.classList.toggle('locked', !showAgenda && isAgenda);
        }}

        function updateMinuteClass(el, isMinute) {{
            const showMinutes = selectionStage !== 'agenda';
            const idx = Number(el.dataset.index);
            const isAgenda = agendaState[idx];
            el.classList.toggle('minute', showMinutes && isMinute && !isAgenda);
        }}

        function applyAgenda(indices, value) {{
            const changedIndices = [];
            indices.forEach(function(idx) {{
                if (agendaState[idx] === value) return;
                agendaState[idx] = value;
                changedIndices.push(idx);
                const element = document.querySelector(`.doc-block[data-index="${{idx}}"]`);
                if (element) {{
                    updateAgendaClass(element, value);
                }}
            }});
            if (changedIndices.length) {{
                recomputeAgendaSegments();
            }}
            return changedIndices;
        }}

        function applyMinutes(indices, value) {{
            const changedIndices = [];
            indices.forEach(function(idx) {{
                if (agendaState[idx]) return;
                if (minuteState[idx] === value) return;
                minuteState[idx] = value;
                changedIndices.push(idx);
                const element = document.querySelector(`.doc-block[data-index="${{idx}}"]`);
                if (element) {{
                    updateMinuteClass(element, value);
                }}
            }});
            return changedIndices;
        }}

        function findSimilarIndices(
            targetIdx,
            includeAgendaFlag = false,
            exclusionMask = null,
            actionType = null,
            stage = selectionStage,
            includeSegment = false,
        ) {{
            const blockPreview = (idx, words = 5) => {{
                const raw = (blockTexts[idx] || '').toString().trim();
                if (!raw) return '';
                return raw.split(/\s+/).slice(0, words).join(' ');
            }};

            const targetEmbedding = getVectorForAction(targetIdx, includeAgendaFlag, actionType, stage, includeSegment);
            const targetPreview = blockPreview(targetIdx);
            const distances = embeddings
                .map(function(_, idx) {{
                    const otherVec = getVectorForAction(idx, includeAgendaFlag, actionType, stage, includeSegment);
                    return {{ idx, distance: cosineDistance(targetEmbedding, otherVec), dot: dotProduct(targetEmbedding, otherVec) }};
                }})
                .filter(function(entry) {{ return entry.idx !== targetIdx && !(exclusionMask && exclusionMask[entry.idx]); }})
                .sort(function(a, b) {{ return a.distance - b.distance; }});

            if (!distances.length) {{
                return [targetIdx];
            }}

            const nearest = distances[0].distance;
            const furthest = distances[distances.length - 1].distance;
            const denom = Math.max(1e-9, furthest - nearest);

            const selected = [targetIdx];
            for (let i = 0; i < distances.length; i++) {{
                const current = distances[i];
                const nextDistance = i + 1 < distances.length ? distances[i + 1].distance : furthest;
                const distToItem = (current.distance - nearest) / denom;
                const distToNext = (totalItems - 1) * (nextDistance - current.distance) / denom;
                const cutoffValue = distToItem * distToNext;
                console.log(
                    `cutoff check idx=${{current.idx}} (` +
                        `${{blockPreview(current.idx)}}...) vs target=${{targetIdx}} (${{targetPreview}}...) ` +
                        `distToItem=${{distToItem}} distToNext=${{distToNext}} cutoff=${{cutoffValue}}`
                );
                selected.push(current.idx);
                if (cutoffValue > 0.2) {{
                    break;
                }}
            }}
            return selected;
        }}

        function closerToManualDeselection(candidateIdx, referenceIdx, includeAgendaFlag, actionType, stage = selectionStage, includeSegment = false) {{
            const referenceDistance = distanceWithSegment(candidateIdx, referenceIdx, includeAgendaFlag, actionType, stage, includeSegment);
            return Object.keys(manualCache.deselected)
                .map(Number)
                .some((idx) => distanceWithSegment(idx, candidateIdx, includeAgendaFlag, actionType, stage, includeSegment) < referenceDistance);
        }}

        function closerToManualSelection(candidateIdx, referenceIdx, includeAgendaFlag, actionType, stage = selectionStage, includeSegment = false) {{
            const referenceDistance = distanceWithSegment(candidateIdx, referenceIdx, includeAgendaFlag, actionType, stage, includeSegment);
            return Object.keys(manualCache.selected)
                .map(Number)
                .filter((idx) => idx !== referenceIdx)
                .some((idx) => distanceWithSegment(idx, candidateIdx, includeAgendaFlag, actionType, stage, includeSegment) < referenceDistance);
        }}

        function renderMinutesView() {{
            const container = document.getElementById('minutes-view');
            if (!container) return;
            container.innerHTML = '';
            container.classList.remove('hidden');
            if (!minuteSpans.length) {{
                container.textContent = 'No minute spans detected.';
                return;
            }}

            minuteSpans.forEach((span, idx) => {{
                const wrapper = document.createElement('div');
                wrapper.className = 'minute-span';

                const header = document.createElement('div');
                header.className = 'minute-header';
                const startBlock = span.start + 1;
                const endBlock = span.end + 1;
                header.textContent = `Minute ${{idx + 1}}: Blocks ${{startBlock}}-${{endBlock}}`;
                wrapper.appendChild(header);

                const body = document.createElement('div');
                body.className = 'minute-body';
                const texts = [];
                for (let i = span.start; i <= span.end && i < blockTexts.length; i++) {{
                    texts.push(`[${{i + 1}}] ${{blockTexts[i]}}`);
                }}
                body.textContent = texts.join('\\n\\n');
                wrapper.appendChild(body);

                container.appendChild(wrapper);
            }});
        }}

        function refreshBlockClasses() {{
            allBlocks.forEach((block) => {{
                const idx = Number(block.dataset.index);
                updateAgendaClass(block, agendaState[idx]);
                updateMinuteClass(block, minuteState[idx]);
            }});
        }}

        function lockAgendaSelection() {{
            agendaLocked = true;
            snapshotHistory('agenda');
            selectionStage = 'minutes';
            seedManualCacheFromTemplate('minutes');
            snapshotHistory('minutes');
            applyTemplateIfAvailable('minutes');
            updateToggleLabel();
            if (toggleButton) {{
                toggleButton.disabled = false;
            }}
            if (confirmButton) {{
                confirmButton.textContent = 'Confirm Minutes/Dialogue';
                confirmButton.disabled = false;
            }}
            refreshBlockClasses();
            emitEventToBackend({{
                action: 'confirm_agenda',
                targetIdx: null,
                changedIndices: [],
                selectedDelta: [],
                deselectedDelta: [],
            }});
        }}

        async function finalizeMinutesSelection() {{
            if (selectionStage !== 'minutes' || minuteLocked) return;
            minuteLocked = true;
            selectionStage = 'done';
            updateToggleLabel();
            if (confirmButton) {{
                confirmButton.disabled = true;
            }}
            snapshotHistory('minutes');
            renderMinutesView();
            emitEventToBackend({{
                action: 'confirm_minutes',
                targetIdx: null,
                changedIndices: [],
                selectedDelta: [],
                deselectedDelta: [],
            }});
            await maybeSaveTemplate();
            await advanceQueueIfAvailable();
        }}

        updateQueueLabel();
        seedManualCacheFromTemplate('agenda');
        snapshotHistory('agenda');
        refreshTemplates(activeTemplate ? activeTemplate.name : null);
        applyTemplateIfAvailable('agenda');
        updateTemplateControls();

        if (toggleButton) {{
            toggleButton.addEventListener('click', function() {{
                smartSelectEnabled = !smartSelectEnabled;
                updateToggleLabel();
                emitEventToBackend({{
                    action: smartSelectEnabled ? 'smart_select_enabled' : 'smart_select_disabled',
                    targetIdx: null,
                    changedIndices: [],
                    selectedDelta: [],
                    deselectedDelta: [],
                }});
            }});
            updateToggleLabel();
        }}

        if (confirmButton) {{
            confirmButton.addEventListener('click', async function() {{
                if (selectionStage === 'agenda' && !agendaLocked) {{
                    lockAgendaSelection();
                }} else if (selectionStage === 'minutes' && !minuteLocked) {{
                    await finalizeMinutesSelection();
                }}
            }});
        }}

        if (saveTemplateButton) {{
            saveTemplateButton.addEventListener('click', function() {{
                saveTemplateEnabled = !saveTemplateEnabled;
                saveTemplateButton.classList.toggle('active', saveTemplateEnabled);
                saveTemplateButton.textContent = saveTemplateEnabled ? 'Save Template: On' : 'Save Template: Off';
            }});
            saveTemplateButton.classList.toggle('active', saveTemplateEnabled);
        }}

        if (loadTemplateButton && templateSelect) {{
            loadTemplateButton.addEventListener('click', function() {{
                const name = templateSelect.value || '';
                loadTemplateByName(name);
            }});
        }}

        if (removeTemplateButton) {{
            removeTemplateButton.addEventListener('click', function() {{
                removeActiveTemplate();
            }});
        }}

        if (templateSelect && templateEntries && Array.isArray(templateEntries)) {{
            templateSelect.innerHTML = '';
            templateEntries.forEach((entry) => {{
                const opt = document.createElement('option');
                opt.value = entry.name;
                opt.textContent = `${{entry.name}} (${{entry.saved_at || ''}})`;
                templateSelect.appendChild(opt);
            }});
            if (activeTemplate && activeTemplate.name) {{
                templateSelect.value = activeTemplate.name;
            }}
        }}

        allBlocks = Array.from(document.querySelectorAll('.doc-block'));
        refreshBlockClasses();
        allBlocks.forEach(function(block) {{
            block.addEventListener('click', function() {{
                const targetIdx = Number(block.dataset.index);
                if (selectionStage === 'done') {{
                    return;
                }}
                if (selectionStage === 'agenda' && agendaLocked) {{
                    return;
                }}
                if (selectionStage === 'minutes' && (minuteLocked || agendaState[targetIdx])) {{
                    return;
                }}

                const useAgendaFlag = false;
                const includeSegment = false;
                const stage = selectionStage;
                const exclusionMask = selectionStage === 'minutes' ? agendaState : null;
                const currentState = selectionStage === 'agenda' ? agendaState : minuteState;
                const applyFn = selectionStage === 'agenda' ? applyAgenda : applyMinutes;

                let changedIndices = [];
                if (smartSelectEnabled) {{
                    const actionType = currentState[targetIdx] ? 'deselect' : 'select';
                    const similar = findSimilarIndices(targetIdx, useAgendaFlag, exclusionMask, actionType, stage, includeSegment);
                    if (currentState[targetIdx]) {{
                        const filtered = similar.filter((idx) => idx === targetIdx || !closerToManualSelection(idx, targetIdx, useAgendaFlag, actionType, stage, includeSegment));
                        changedIndices = applyFn(filtered, false);
                        recordManualCache(targetIdx, false);
                        emitEventToBackend({{
                            action: 'deselect',
                            targetIdx,
                            changedIndices,
                            deselectedDelta: changedIndices,
                            selectedDelta: [],
                        }});
                    }} else {{
                        const filtered = similar.filter((idx) => idx === targetIdx || !closerToManualDeselection(idx, targetIdx, useAgendaFlag, actionType, stage, includeSegment));
                        changedIndices = applyFn(filtered, true);
                        recordManualCache(targetIdx, true);
                        emitEventToBackend({{
                            action: 'select',
                            targetIdx,
                            changedIndices,
                            selectedDelta: changedIndices,
                            deselectedDelta: [],
                        }});
                    }}
                }} else {{
                    const newValue = !currentState[targetIdx];
                    changedIndices = applyFn([targetIdx], newValue);
                    recordManualCache(targetIdx, newValue);
                    emitEventToBackend({{
                        action: newValue ? 'select' : 'deselect',
                        targetIdx,
                        changedIndices,
                        selectedDelta: newValue ? changedIndices : [],
                        deselectedDelta: newValue ? [] : changedIndices,
                    }});
                }}
            }});
        }});

        recomputeAgendaSegments();
    </script>
    """

    return full_html


def _int_list(value: Any) -> List[int]:
    result: List[int] = []
    if isinstance(value, list):
        for item in value:
            try:
                result.append(int(item))
            except (TypeError, ValueError):  # pragma: no cover - defensive
                continue
    return sorted(result)


def log_ui_event(event: Any) -> None:
    if not isinstance(event, dict):
        return

    action = event.get("action", "event")
    target = event.get("targetIdx")
    selected_delta = _int_list(event.get("selectedDelta"))
    deselected_delta = _int_list(event.get("deselectedDelta"))
    selected_indices = _int_list(event.get("selectedIndices"))
    manual_selected = _int_list(event.get("manualSelected"))
    manual_deselected = _int_list(event.get("manualDeselected"))

    print(
        "[ui event]",
        f"action={action}",
        f"target={target}",
        f"selected_delta={selected_delta}",
        f"deselected_delta={deselected_delta}",
        f"current_selected={selected_indices}",
        f"manual_selected={manual_selected}",
        f"manual_deselected={manual_deselected}",
        flush=True,
    )

    if action == "confirm_minutes":
        _persist_minutes_payload(event)


CURRENT_DOC: Optional[Path] = None
CURRENT_BLOCKS: Optional[List[Block]] = None
CURRENT_AGENDA_RESULT: Optional[AgendaPatternResult] = None
CURRENT_SPEAKER_RESULT: Optional[SpeakerPatternResult] = None
CURRENT_SPANS: Optional[List[MinuteSpan]] = None
TEMPLATE_STORE_PATH = Path("template_saves.json")
UPLOAD_QUEUE: List[Path] = []
CURRENT_QUEUE_INDEX = 0
UPLOAD_DIR = Path("uploaded_docs")
UPLOAD_METADATA: Dict[str, Dict[str, Any]] = {}
CURRENT_SPEAKER_NAMES: List[str] = ["Other Speaker"]
CURRENT_DOC_KIND = "transcript"
GENERATED_TRANSCRIPTS_DIR = Path("generated_transcripts")
RAW_TRANSCRIPTS_DIR = GENERATED_TRANSCRIPTS_DIR / "raw_transcripts"
MINUTES_TRANSCRIPTS_DIR = GENERATED_TRANSCRIPTS_DIR / "minutes_transcripts"
ORCHESTRATE_PIPELINE_PATH = Path(__file__).parent / "orchestrate_inference_pipeline.py"
BOARD_PLOTS_DIR = Path(__file__).parent / "board_plots"
ANALYSIS_PROCESS: Optional[subprocess.Popen] = None
ANALYSIS_STARTED_AT: Optional[float] = None
ANALYSIS_LAST_EXIT: Optional[int] = None
LLM_PROGRESS_TRAINING_DATA = Path("training_data.jsonl")
LLM_PROGRESS_PREDICTIONS = Path("board_eval_predictions.jsonl")
LLM_PROGRESS_RAW = Path("board_eval_raw_outputs.jsonl")
LLM_PROGRESS_RUN_STATE = Path("llm_progress_run_state.json")
LLM_MAX_LINES = 6000  # mirrors testboard.py default
LLM_CONSTRUCTS = [
    "redundancy",
    "focus",
    "importance",
    "response_valence_triggered",
    "expertise",
]

_DUAL_LABEL_RE = re.compile(
    r"(redundancy|focus|importance|response_valence_triggered|expertise|topics_discussed)\s*:\s*([^,\n]+)",
    flags=re.IGNORECASE,
)


def _infer_construct_from_instruction(instruction: str) -> Optional[str]:
    inst_lower = instruction.lower()
    for construct in LLM_CONSTRUCTS:
        if f"classify '{construct}'" in inst_lower:
            return construct
    return None


def _parse_dual_labels(instruction: str, combined_output: str) -> dict[str, str]:
    text = f"{instruction}\n{combined_output}"
    matches = _DUAL_LABEL_RE.findall(text)
    labels: dict[str, str] = {}
    for construct, label in matches:
        construct_key = construct.lower()
        if construct_key in LLM_CONSTRUCTS:
            labels[construct_key] = label.strip().rstrip(".")
    return labels


def _estimate_llm_total_calls(training_data_path: Path) -> Optional[int]:
    if not training_data_path.exists():
        return None

    total = 0
    lines_seen = 0
    try:
        with training_data_path.open("r", encoding="utf-8") as f:
            for raw_line in f:
                if lines_seen >= LLM_MAX_LINES:
                    break
                line = raw_line.strip()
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

                construct = _infer_construct_from_instruction(instruction)
                if construct:
                    total += 1
                    continue

                dual_labels = _parse_dual_labels(instruction, gold_label)
                total += len(dual_labels)
    except OSError:
        return None

    return total or None


def _count_completed_llm_calls(predictions_path: Path) -> int:
    if not predictions_path.exists():
        return 0

    try:
        with predictions_path.open("r", encoding="utf-8") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def _load_llm_run_state() -> Optional[Dict[str, Any]]:
    if not LLM_PROGRESS_RUN_STATE.exists():
        return None

    try:
        state = json.loads(LLM_PROGRESS_RUN_STATE.read_text())
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(state, dict):
        return None
    return state


def _clear_llm_run_state() -> None:
    try:
        LLM_PROGRESS_RUN_STATE.unlink()
    except FileNotFoundError:
        return


def _seed_llm_run_state_metadata(
    started_at: float, pid: Optional[int], extra: Optional[Dict[str, Any]] = None
) -> None:
    state = {"run_id": int(started_at), "started_at": started_at}
    if pid is not None:
        state["pid"] = pid
    if extra:
        state.update(extra)

    _clear_llm_run_state()
    try:
        LLM_PROGRESS_RUN_STATE.write_text(json.dumps(state, indent=2))
    except OSError:
        return


def _prime_local_llm_progress(
    minutes_mode: bool, selected_files: List[Path]
) -> Dict[str, Any]:
    """Estimate totals/baselines for local llama-server runs.

    This mirrors the API progress wiring by pre-populating the run state with
    a best-effort total call count plus any existing prediction/raw baselines.
    The detailed state will be refreshed once ``orchestrate_inference_pipeline``
    emits ``training_data.jsonl`` via ``_persist_llm_run_state_from_path``.
    """

    total_calls = _estimate_api_total_calls(minutes_mode, selected_files)
    baseline_predictions = _count_completed_llm_calls(LLM_PROGRESS_PREDICTIONS)
    baseline_raw = _count_completed_llm_calls(LLM_PROGRESS_RAW)

    preferred_source = "predictions"
    if baseline_raw > 0 or LLM_PROGRESS_RAW.exists():
        preferred_source = "raw"
    if LLM_PROGRESS_PREDICTIONS.exists():
        preferred_source = "predictions"

    state: Dict[str, Any] = {
        "preferred_source": preferred_source,
        "baseline_predictions": baseline_predictions,
        "baseline_raw": baseline_raw,
    }

    if total_calls is not None:
        state["total_calls"] = total_calls

    return state


def _persist_llm_run_state_from_path(training_path: Path, started_at: float) -> None:
    existing_state = _load_llm_run_state() or {}
    preferred_source_override = None
    api_progress_path = None
    api_total_calls = None
    if existing_state.get("preferred_source") == "api_progress":
        preferred_source_override = "api_progress"
        api_progress_path = existing_state.get("api_progress_path")
        api_total_calls = existing_state.get("api_total_calls")

    _clear_llm_run_state()

    total_calls = _estimate_llm_total_calls(training_path)
    baseline_predictions = _count_completed_llm_calls(LLM_PROGRESS_PREDICTIONS)
    baseline_raw = _count_completed_llm_calls(LLM_PROGRESS_RAW)

    preferred_source = "predictions"
    if baseline_raw > 0 or LLM_PROGRESS_RAW.exists():
        preferred_source = "raw"
    if LLM_PROGRESS_PREDICTIONS.exists():
        preferred_source = "predictions"

    state = {
        "run_id": int(started_at),
        "started_at": started_at,
        "total_calls": total_calls,
        "baseline_predictions": baseline_predictions,
        "baseline_raw": baseline_raw,
        "preferred_source": preferred_source,
    }

    if preferred_source_override:
        state["preferred_source"] = preferred_source_override
        if api_progress_path:
            state["api_progress_path"] = api_progress_path
        if api_total_calls is not None:
            state["api_total_calls"] = api_total_calls
            state["total_calls"] = api_total_calls

    try:
        LLM_PROGRESS_RUN_STATE.write_text(json.dumps(state, indent=2))
    except OSError:
        # If persisting fails, let progress tracking fall back to ramp mode.
        return


def _persist_llm_run_state(started_at: float) -> None:
    _persist_llm_run_state_from_path(LLM_PROGRESS_TRAINING_DATA, started_at)


PROGRESS_PREP_PORTION = 33
PROGRESS_INFERENCE_PORTION = 67


def _llm_inference_progress() -> tuple[Optional[int], Optional[str]]:
    state = _load_llm_run_state()
    if not state:
        return None, None

    preferred_source = state.get("preferred_source", "predictions")
    total_calls = state.get("total_calls")

    if preferred_source == "api_progress":
        progress_path_raw = state.get("api_progress_path")
        progress_path = Path(progress_path_raw) if progress_path_raw else _analysis3_progress_path()

        try:
            payload = json.loads(progress_path.read_text())
        except (OSError, json.JSONDecodeError):
            return None, None

        completed = int(payload.get("completed_calls", 0))
        run_total = int(payload.get("total_calls") or state.get("api_total_calls") or total_calls)

        if run_total <= 0:
            return None, None

        completed = min(completed, run_total)
        progress = PROGRESS_PREP_PORTION + int(
            PROGRESS_INFERENCE_PORTION * (completed / run_total)
        )
        if completed >= run_total:
            progress = min(progress, 99)
            message = "Generating final analysis"
        else:
            progress = min(progress, 99)
            message = (
                "API inference progress (current run): "
                f"{completed}/{run_total} calls completed."
            )
        return progress, message

    if not total_calls:
        return None, None

    baseline_predictions = state.get("baseline_predictions", 0)
    baseline_raw = state.get("baseline_raw", 0)

    prediction_calls = _count_completed_llm_calls(LLM_PROGRESS_PREDICTIONS)
    raw_calls = _count_completed_llm_calls(LLM_PROGRESS_RAW)

    if preferred_source == "raw":
        completed = max(raw_calls - baseline_raw, 0)
        run_total = max(total_calls - baseline_raw, 0)
        if completed == 0 and prediction_calls > baseline_predictions:
            completed = max(prediction_calls - baseline_predictions, 0)
            run_total = max(total_calls - baseline_predictions, 0)
    else:
        completed = max(prediction_calls - baseline_predictions, 0)
        run_total = max(total_calls - baseline_predictions, 0)
        if completed == 0 and not LLM_PROGRESS_PREDICTIONS.exists():
            alt_completed = max(raw_calls - baseline_raw, 0)
            if alt_completed > 0 or baseline_raw > 0:
                completed = alt_completed
                run_total = max(total_calls - baseline_raw, 0)

    if run_total == 0:
        # Avoid division by zero and treat the run as effectively done.
        progress = 99
        message = "LLM inference progress: no new calls scheduled for this run."
        return progress, message

    completed = min(completed, run_total)
    # Reserve ~1/3 for setup/cleanup and devote the remaining 2/3 to LLM inference
    progress = PROGRESS_PREP_PORTION + int(
        PROGRESS_INFERENCE_PORTION * (completed / run_total)
    )
    progress = min(progress, 99)
    message = f"LLM inference progress (current run): {completed}/{run_total} calls completed."
    return progress, message


def _parse_document(path: Path, speaker_names: List[str]) -> tuple[
    List[Block],
    AgendaPatternResult,
    List[AgendaPatternResult],
    SpeakerPatternResult,
    List[SpeakerPatternResult],
    List[MinuteSpan],
    Dict[int, Dict[str, bool]],
]:
    blocks = load_blocks(path)
    agenda_result, agenda_candidates = detect_best_agenda(blocks)
    speaker_result, speaker_candidates = detect_best_speakers(blocks, speaker_names)
    spans = group_minutes(blocks, speaker_result.starts, agenda_result.indices)
    membership = build_membership(blocks, agenda_result, speaker_result, spans)
    return (
        blocks,
        agenda_result,
        agenda_candidates,
        speaker_result,
        speaker_candidates,
        spans,
        membership,
    )


def _first_words(text: str, limit: int) -> str:
    tokens = re.findall(r"[A-Za-z][A-Za-z'\-]*", text)
    return " ".join(tokens[:limit])


def _name_match_variants(name: str) -> List[str]:
    words = [part for part in re.findall(r"[A-Za-z][A-Za-z'\-]*", name) if part]
    if not words:
        return []

    variants: List[str] = []
    full_name = " ".join(words)
    variants.append(full_name)

    for start in range(len(words)):
        for end in range(start + 1, len(words) + 1):
            candidate = " ".join(words[start:end])
            if len(re.sub(r"\s+", "", candidate)) >= 5:
                variants.append(candidate)

    # Preserve order while removing duplicates
    seen = set()
    ordered_variants = []
    for candidate in variants:
        normalized = candidate.lower()
        if normalized not in seen:
            seen.add(normalized)
            ordered_variants.append(candidate)
    return ordered_variants


def _name_matches_content(name: str, text: str, max_words: int = 8) -> bool:
    if not name or not text:
        return False

    search_space = _first_words(text, max_words).lower()
    for candidate in _name_match_variants(name):
        pattern = rf"\b{re.escape(candidate.lower())}\b"
        if re.search(pattern, search_space):
            return True
    return False


def _extract_speaker_from_text(text: str, speaker_names: List[str]) -> Optional[str]:
    first_line = text.strip().splitlines()[0] if text else ""
    for name in speaker_names:
        if re.search(rf"^{re.escape(name)}\b.*[:\-–—]", first_line, re.I) and _name_matches_content(
            name, text
        ):
            return name
    inferred = re.match(r"^([A-Z][A-Za-z]+\s+[A-Z][A-Za-z]+)\b.*[:\-–—]", first_line)
    if inferred:
        inferred_name = inferred.group(1)
        if inferred_name in speaker_names and _name_matches_content(inferred_name, text):
            return inferred_name
    return None


def _speaker_name_for_block(
    block_idx: int,
    spans: Optional[List[MinuteSpan]],
    blocks: List[Block],
    speaker_names: List[str],
) -> str:
    block_text = blocks[block_idx].raw_text
    if spans:
        for span in spans:
            if span.start_idx <= block_idx <= span.end_idx and span.speaker_id:
                if _name_matches_content(span.speaker_id, block_text):
                    return span.speaker_id
    fallback = _extract_speaker_from_text(block_text, speaker_names)
    return fallback or "Other Speaker"


def _agenda_label_for_block(block_idx: int, agenda_indices: List[int], blocks: List[Block]) -> str:
    agenda_id = compute_agenda_id_for_block(block_idx, agenda_indices)
    if agenda_id is None:
        return ""
    return blocks[agenda_id].raw_text.strip()


def _build_transcript_payload(
    doc_path: Path,
    agenda_indices: List[int],
    minute_indices: List[int],
    speaker_names: List[str],
    spans: Optional[List[MinuteSpan]],
) -> Dict[str, Any]:
    sorted_agenda = sorted(set(agenda_indices))
    sorted_minutes = sorted(set(minute_indices))
    agenda_items = [
        CURRENT_BLOCKS[idx].raw_text.strip() if CURRENT_BLOCKS else ""
        for idx in sorted_agenda
    ]

    transcript_entries: List[Dict[str, Any]] = []
    if CURRENT_BLOCKS:
        for idx in sorted_minutes:
            if not (0 <= idx < len(CURRENT_BLOCKS)):
                continue
            block = CURRENT_BLOCKS[idx]
            transcript_entries.append(
                {
                    "speaker": _speaker_name_for_block(idx, spans, CURRENT_BLOCKS, speaker_names),
                    "agenda": _agenda_label_for_block(idx, sorted_agenda, CURRENT_BLOCKS),
                    "content": block.raw_text.strip(),
                }
            )

    payload = {
        "board": doc_path.stem or "board_1",
        "agenda_index": 0,
        "agenda_items": agenda_items,
        "transcript": transcript_entries,
    }
    return payload


def _normalize_header_map(fieldnames: Optional[List[str]]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for name in fieldnames or []:
        mapping[name.strip().lower()] = name
    return mapping


def _resolve_header(mapping: Dict[str, str], candidates: List[str]) -> Optional[str]:
    for candidate in candidates:
        if candidate in mapping:
            return mapping[candidate]
    return None


def _build_payload_from_csv(csv_path: Path, board_label: Optional[str] = None) -> Dict[str, Any]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header_map = _normalize_header_map(reader.fieldnames)

        agenda_header = _resolve_header(header_map, ["agenda item", "agenda_item", "agenda"])
        speaker_header = _resolve_header(header_map, ["speaker", "speakers"])
        content_header = _resolve_header(
            header_map, ["minutes/text", "minutes", "text", "content"]
        )

        if not (agenda_header and speaker_header and content_header):
            raise ValueError(
                "CSV must include Agenda Item, Speaker, and Minutes/Text columns"
            )

        agenda_items: List[str] = []
        agenda_seen: set[str] = set()
        transcript_entries: List[Dict[str, Any]] = []

        for row in reader:
            agenda_value = (row.get(agenda_header) or "").strip()
            content_value = (row.get(content_header) or "").strip()
            speaker_value = (row.get(speaker_header) or "Other Speaker").strip()

            if not agenda_value and not content_value:
                continue

            if agenda_value and agenda_value not in agenda_seen:
                agenda_seen.add(agenda_value)
                agenda_items.append(agenda_value)

            transcript_entries.append(
                {
                    "speaker": speaker_value or "Other Speaker",
                    "agenda": agenda_value,
                    "content": content_value,
                }
            )

    payload = {
        "board": board_label or csv_path.stem or "board_1",
        "agenda_index": 0,
        "agenda_items": agenda_items,
        "transcript": transcript_entries,
    }
    return payload


def _persist_minutes_payload(event: Dict[str, Any]) -> None:
    if CURRENT_DOC is None or CURRENT_BLOCKS is None:
        return
    agenda_indices = event.get("agendaIndices") or []
    minute_indices = event.get("minuteIndices") or event.get("selectedIndices") or []
    meta = _metadata_for_path(CURRENT_DOC)
    speaker_names = meta.get("names") or CURRENT_SPEAKER_NAMES or ["Other Speaker"]
    doc_kind = meta.get("kind", CURRENT_DOC_KIND)
    payload = _build_transcript_payload(
        CURRENT_DOC,
        agenda_indices,
        minute_indices,
        speaker_names,
        CURRENT_SPANS,
    )

    target_dir = MINUTES_TRANSCRIPTS_DIR if doc_kind == "minutes" else RAW_TRANSCRIPTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{CURRENT_DOC.stem}.json"
    target_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[persist] Wrote {target_path} for action={event.get('action')}")


def _load_template_store() -> List[Dict[str, Any]]:
    if TEMPLATE_STORE_PATH.exists():
        try:
            return json.loads(TEMPLATE_STORE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:  # pragma: no cover - defensive
            return []
    return []


def _write_template_store(entries: List[Dict[str, Any]]) -> None:
    TEMPLATE_STORE_PATH.write_text(
        json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _latest_template_entry() -> Optional[Dict[str, Any]]:
    entries = _load_template_store()
    if not entries:
        return None
    return sorted(entries, key=lambda x: x.get("saved_at", ""))[-1]


def _set_upload_queue(paths: List[Path]) -> None:
    global UPLOAD_QUEUE, CURRENT_QUEUE_INDEX
    UPLOAD_QUEUE = paths
    CURRENT_QUEUE_INDEX = 0


def _active_queue_path(fallback: Optional[Path]) -> Optional[Path]:
    if UPLOAD_QUEUE and 0 <= CURRENT_QUEUE_INDEX < len(UPLOAD_QUEUE):
        return UPLOAD_QUEUE[CURRENT_QUEUE_INDEX]
    return fallback


def _ensure_generated_dirs() -> None:
    GENERATED_TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    MINUTES_TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)


def _list_available_jsons() -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    _ensure_generated_dirs()
    minutes_files = sorted(MINUTES_TRANSCRIPTS_DIR.glob("*.json"))
    transcript_files = sorted(RAW_TRANSCRIPTS_DIR.glob("*.json"))
    return (
        [(path, _count_entries(path)) for path in minutes_files],
        [(path, _count_entries(path)) for path in transcript_files],
    )


def _collect_plot_index(plots_dir: Path = BOARD_PLOTS_DIR) -> Dict[str, Any]:
    plots_dir.mkdir(parents=True, exist_ok=True)

    index_candidates = ["index_per_speaker_simple.png", "index_per_speaker.png"]
    index_plot = None
    for candidate in index_candidates:
        if (plots_dir / candidate).exists():
            index_plot = candidate
            break

    speaker_entries: Dict[str, Dict[str, Any]] = {}
    member_assessments = _load_member_assessments(plots_dir)
    topic_assessments = _load_topic_assessments(plots_dir)
    pattern = re.compile(
        r"(?:(?P<prefix>analysis3)_)?metrics_for_(?P<speaker>.+?)(?:_topic_(?P<topic>.+))?\.png$",
        re.IGNORECASE,
    )

    for path in sorted(
        {
            *plots_dir.glob("metrics_for_*.png"),
            *plots_dir.glob("analysis3_metrics_for_*.png"),
        }
    ):
        match = pattern.match(path.name)
        if not match:
            continue

        speaker_token = match.group("speaker")
        topic_token = (match.group("topic") or "").lower() if match.group("topic") else None

        slug = _slugify_speaker(speaker_token)
        name = speaker_token.replace("_", " ").strip() or speaker_token

        speaker_entry = speaker_entries.setdefault(
            slug,
            {
                "slug": slug,
                "name": name,
                "overall": None,
                "topics": [],
                "assessment": member_assessments.get(slug),
                "topic_assessments": topic_assessments.get(slug, {}),
            },
        )

        speaker_entry.setdefault("assessment", member_assessments.get(slug))
        speaker_entry.setdefault("topic_assessments", topic_assessments.get(slug, {}))
        speaker_entry["name"] = speaker_entry.get("name") or name

        if topic_token:
            topic_assessment = speaker_entry["topic_assessments"].get(topic_token)
            topic_label = topic_assessment.get("topic") if topic_assessment else None
            speaker_entry["topics"].append(
                {
                    "slug": topic_token,
                    "label": (topic_label or topic_token).replace("_", " ").strip()
                    or topic_token,
                    "filename": path.name,
                    "assessment": topic_assessment,
                }
            )
        else:
            speaker_entry["overall"] = path.name

    for entry in speaker_entries.values():
        entry["topics"].sort(key=lambda t: t["label"].lower())

    speakers = sorted(speaker_entries.values(), key=lambda e: e["name"].lower())

    for slug, assessment in member_assessments.items():
        if slug not in speaker_entries:
            speakers.append(
                {
                    "slug": slug,
                    "name": assessment.get("speaker") or slug,
                    "overall": None,
                    "topics": [],
                    "assessment": assessment,
                    "topic_assessments": topic_assessments.get(slug, {}),
                }
            )

    speakers.sort(key=lambda e: e["name"].lower())

    for slug, topics in topic_assessments.items():
        if slug not in {spk["slug"] for spk in speakers}:
            speakers.append(
                {
                    "slug": slug,
                    "name": slug,
                    "overall": None,
                    "topics": [],
                    "assessment": member_assessments.get(slug),
                    "topic_assessments": topics,
                }
            )
        speaker_entry = next((spk for spk in speakers if spk["slug"] == slug), None)
        if not speaker_entry:
            continue
        existing_slugs = {t["slug"] for t in speaker_entry.get("topics", [])}
        for topic_slug, payload in topics.items():
            if topic_slug in existing_slugs:
                continue
            speaker_entry.setdefault("topics", []).append(
                {
                    "slug": topic_slug,
                    "label": (payload.get("topic") or topic_slug).replace("_", " ").strip(),
                    "filename": None,
                    "assessment": payload,
                }
            )
        speaker_entry["topics"].sort(key=lambda t: t["label"].lower())

    speakers.sort(key=lambda e: e["name"].lower())

    return {
        "index_plot": index_plot,
        "plots_dir": str(plots_dir),
        "speakers": speakers,
    }


def _slugify_speaker(value: str) -> str:
    if not value:
        return "unknown"
    token = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return token or "unknown"


def _slugify_topic(value: str) -> str:
    if not value:
        return "unknown"
    token = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return token or "unknown"


def _load_member_assessments(plots_dir: Path) -> Dict[str, Dict[str, Any]]:
    path = plots_dir / "analysis3_board_member_assessments.json"
    if not path.exists():
        return {}

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):  # pragma: no cover - defensive
        return {}

    assessments: Dict[str, Dict[str, Any]] = {}
    for entry in payload.get("board_member_assessments", []) or []:
        if not isinstance(entry, dict):
            continue
        speaker = str(entry.get("speaker") or "").strip() or "Unknown"
        slug = _slugify_speaker(speaker)
        assessments[slug] = {
            "speaker": speaker,
            "response": entry.get("response") or "",
            "metrics": entry.get("metrics") or {},
            "board_averages": entry.get("board_averages") or {},
            "document_assessment": entry.get("document_assessment") or {},
        }

    return assessments


def _load_topic_assessments(plots_dir: Path) -> Dict[str, Dict[str, Dict[str, Any]]]:
    path = plots_dir / "analysis3_board_member_topic_assessments.json"
    if not path.exists():
        return {}

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):  # pragma: no cover - defensive
        return {}

    assessments: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for entry in payload.get("topic_assessments", []) or []:
        if not isinstance(entry, dict):
            continue
        speaker = str(entry.get("speaker") or "").strip() or "Unknown"
        speaker_slug = _slugify_speaker(speaker)
        topic = str(entry.get("topic") or "").strip() or "Unknown"
        topic_slug = entry.get("topic_slug") or _slugify_topic(topic)
        assessment_entry = {
            "speaker": speaker,
            "topic": topic,
            "topic_slug": topic_slug,
            "metrics": entry.get("metrics") or {},
            "board_averages": entry.get("board_averages") or {},
            "passages": entry.get("passages") or [],
            "holistic_response": entry.get("holistic_response") or "",
            "response": entry.get("response") or "",
        }
        speaker_topics = assessments.setdefault(speaker_slug, {})
        speaker_topics[topic_slug] = assessment_entry

    return assessments


def _launch_orchestrate_pipeline(
    minutes: bool = False,
    files: Optional[List[Path]] = None,
    use_api: bool = False,
    started_at: Optional[float] = None,
    *,
    use_logit: bool = False,
    normalize_inference: bool = False,
    minutes_use_default_models: bool = False,
    minutes_use_substantiveness: bool = False,
) -> subprocess.Popen:
    cmd = [sys.executable, str(ORCHESTRATE_PIPELINE_PATH)]
    if minutes:
        cmd.append("--minutes")
    if use_api:
        cmd.append("--api")
    if use_logit:
        cmd.append("--logit")
    if normalize_inference:
        cmd.append("--norm")
    if minutes_use_default_models:
        cmd.append("--minutes-use-default-models")
    if minutes_use_substantiveness:
        cmd.append("--minutes-use-substantiveness")
    if files:
        cmd.extend(["--files", *[str(p) for p in files]])
    env = os.environ.copy()
    if started_at is not None:
        env["LLM_RUN_STARTED_AT"] = str(started_at)
    print(f"[orchestrate] Launching {' '.join(cmd)}")
    return subprocess.Popen(cmd, env=env)


def _count_entries(path: Path) -> int:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):  # pragma: no cover - defensive
        return 0

    if not isinstance(payload, dict):
        return 0

    minutes_entries = payload.get("minutes")
    transcript_entries = payload.get("transcript")

    if isinstance(minutes_entries, list) and minutes_entries:
        return len(minutes_entries)
    if isinstance(transcript_entries, list):
        return len(transcript_entries)
    return 0


def _analysis3_progress_path() -> Path:
    return Path("analysis3_progress.json")


def _estimate_api_total_calls(
    minutes_mode: bool, selected_files: List[Path]
) -> Optional[int]:
    candidates: List[Path]
    if selected_files:
        candidates = selected_files
    else:
        script_dir = Path(__file__).parent
        predicted_dir = script_dir / "generated_transcripts_with_predictions"
        inference_dir = predicted_dir / "inference"
        candidates = sorted(inference_dir.glob("*.with_sims.json"))
        if not candidates:
            candidates = sorted(inference_dir.glob("*.json"))
        if not candidates:
            candidates = sorted(predicted_dir.glob("*.with_sims.json"))
            if not candidates:
                candidates = sorted(predicted_dir.glob("*.json"))

        if not candidates:
            raw_dir = script_dir / "generated_transcripts" / (
                "minutes_transcripts" if minutes_mode else "raw_transcripts"
            )
            candidates = sorted(raw_dir.glob("*.json"))

    if not candidates:
        return None

    per_file = []
    for path in candidates:
        entry_count = _count_entries(path)
        if entry_count <= 0:
            continue
        doc_calls = len(LLM_CONSTRUCTS) + 1
        per_file.append(doc_calls + (entry_count * 3))

    if not per_file:
        return None

    return sum(per_file)


def _render_checkbox_list(files: List[Tuple[Path, int]]) -> str:
    if not files:
        return "<div class=\"helper\">No JSON files found.</div>"

    options = []
    for path, entry_count in files:
        safe_value = html.escape(str(path))
        label = html.escape(path.name)
        options.append(
            f"<label class=\"checkbox-row\"><input type=\"checkbox\" "
            f"name=\"selected_files\" value=\"{safe_value}\" checked "
            f"data-entry-count=\"{entry_count}\"/> "
            f"{label} <span class=\"entry-count\">({entry_count} passages)</span></label>"
        )
    return "".join(options)


def render_analysis_page(
    minutes_files: List[Tuple[Path, int]],
    transcript_files: List[Tuple[Path, int]],
    message: Optional[str] = None,
) -> str:
    status_block = (
        f"<div class=\"helper\" style=\"margin-top:1rem;\">{html.escape(message)}</div>"
        if message
        else ""
    )

    minutes_list = _render_checkbox_list(minutes_files)
    transcript_list = _render_checkbox_list(transcript_files)

    return f"""
    <style>
        body {{
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            padding: 1.5rem;
            background: #f8fafc;
        }}
        .upload-card {{
            max-width: 820px;
            margin: 0 auto 1rem auto;
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 0.75rem;
            padding: 1.5rem;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.05);
        }}
        .primary-btn {{
            background: #2563eb;
            color: white;
            border: none;
            border-radius: 0.5rem;
            padding: 0.65rem 1rem;
            cursor: pointer;
        }}
        .helper {{
            color: #374151;
            margin-top: 0.35rem;
            font-size: 0.95rem;
        }}
        .section-card {{
            flex: 1 1 320px;
            border: 1px solid #e5e7eb;
            border-radius: 0.75rem;
            padding: 1rem;
            background: #f9fafb;
        }}
        .checkbox-row {{
            display: block;
            padding: 0.35rem 0;
            color: #111827;
        }}
        .checkbox-row input {{
            margin-right: 0.5rem;
        }}
        .entry-count {{
            color: #6b7280;
            font-size: 0.9rem;
        }}
        .analysis-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
            gap: 1rem;
            margin-top: 1rem;
        }}
        .button-row {{
            display: flex;
            gap: 0.5rem;
            flex-wrap: wrap;
        }}
        .secondary-btn {{
            background: #0f766e;
            color: white;
            border: none;
            border-radius: 0.5rem;
            padding: 0.65rem 1rem;
            cursor: pointer;
        }}
        .modal-backdrop {{
            position: fixed;
            inset: 0;
            background: rgba(15, 23, 42, 0.45);
            display: flex;
            align-items: center;
            justify-content: center;
            z-index: 1000;
        }}
        .modal-card {{
            background: #ffffff;
            border-radius: 0.75rem;
            padding: 1.25rem 1.5rem;
            box-shadow: 0 20px 45px rgba(0, 0, 0, 0.15);
            width: min(520px, 92vw);
        }}
        .progress-shell {{
            height: 14px;
            background: #e5e7eb;
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.75rem;
        }}
        .progress-bar {{
            height: 100%;
            width: 6%;
            background: linear-gradient(90deg, #2563eb, #4f46e5);
            transition: width 0.4s ease;
        }}
        .hidden {{
            display: none;
        }}
        .sample-block {{
            margin-top: 0.75rem;
            padding: 0.75rem 0.85rem;
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 0.65rem;
        }}
        .sample-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.5rem;
            font-weight: 600;
            color: #111827;
        }}
        .sample-meter {{
            width: 100%;
            height: 12px;
            background: #e5e7eb;
            border-radius: 999px;
            overflow: hidden;
        }}
        .sample-meter-fill {{
            height: 100%;
            width: 0%;
            background: #ef4444;
            transition: width 0.25s ease, background 0.25s ease;
        }}
        .sample-description {{
            margin-top: 0.35rem;
            color: #374151;
            font-size: 0.95rem;
        }}
    </style>
    <div class="upload-card">
        <h1>Ready for analysis</h1>
        <p>Select whether to run orchestrate_inference_pipeline on minutes or raw transcripts. JSON files that will be processed are listed below.</p>
        <a class="primary-btn" href="/" style="text-decoration:none; display:inline-block; margin-top:1rem;">Back to uploads</a>
        <a class="primary-btn" href="/visuals" style="text-decoration:none; display:inline-block; margin-top:0.5rem; background:#0f766e;">View latest plots</a>
        {status_block}
        <div class="analysis-grid">
            <form class="section-card analysis-form" action="/run-analysis" method="post">
                <input type="hidden" name="mode" value="minutes" />
                <input type="hidden" name="pipeline_mode" value="local" />
                <h3 style="margin-top:0;">Minutes JSON files</h3>
                <p class="helper">Select the minutes files to process. All are selected by default.</p>
                <div class="checkbox-list">{minutes_list}</div>
                <div class="sample-block">
                    <div class="sample-header">
                        <span>Sample adequacy</span>
                        <span class="sample-score" aria-live="polite">Calculating...</span>
                    </div>
                    <div class="sample-meter" aria-hidden="true">
                        <div class="sample-meter-fill"></div>
                    </div>
                    <div class="sample-description" aria-live="polite">Select files to see sample sufficiency.</div>
                </div>
                <div class="button-row" style="margin-top:0.5rem;">
                    <button class="primary-btn" type="submit" data-pipeline-mode="local">Run minutes analysis (local)</button>
                    <button class="secondary-btn" type="submit" data-pipeline-mode="api">Run minutes analysis (API)</button>
                </div>
            </form>
            <form class="section-card analysis-form" action="/run-analysis" method="post">
                <input type="hidden" name="mode" value="raw" />
                <input type="hidden" name="pipeline_mode" value="local" />
                <h3 style="margin-top:0;">Raw transcript JSON files</h3>
                <p class="helper">Select the transcript files to process. All are selected by default.</p>
                <div class="checkbox-list">{transcript_list}</div>
                <div class="sample-block">
                    <div class="sample-header">
                        <span>Sample adequacy</span>
                        <span class="sample-score" aria-live="polite">Calculating...</span>
                    </div>
                    <div class="sample-meter" aria-hidden="true">
                        <div class="sample-meter-fill"></div>
                    </div>
                    <div class="sample-description" aria-live="polite">Select files to see sample sufficiency.</div>
                </div>
                <div class="button-row" style="margin-top:0.5rem;">
                    <button class="primary-btn" type="submit" data-pipeline-mode="local">Run raw transcript analysis (local)</button>
                    <button class="secondary-btn" type="submit" data-pipeline-mode="api">Run raw transcript analysis (API)</button>
                </div>
            </form>
        </div>
    </div>
    <div id="analysis-progress" class="modal-backdrop hidden" role="dialog" aria-live="polite" aria-label="Analysis progress">
        <div class="modal-card">
            <h2 style="margin: 0;">Running analysis</h2>
            <div id="analysis-status" class="helper">Preparing orchestrate_inference_pipeline ...</div>
            <div class="progress-shell" aria-hidden="true">
                <div id="analysis-progress-bar" class="progress-bar"></div>
            </div>
            <div class="helper" style="margin-top:0.5rem;">
                Hang tight while we generate plots. You'll be taken to the visuals page when everything finishes.
            </div>
        </div>
    </div>
    <script>
        (() => {{
            const forms = document.querySelectorAll('.analysis-form');
            const modal = document.getElementById('analysis-progress');
            const statusEl = document.getElementById('analysis-status');
            const barEl = document.getElementById('analysis-progress-bar');
            let pollTimer = null;

            function computeSampleScore(total) {{
                const score = Math.min(Math.sqrt(total || 0) / 2, 10);
                return Math.max(0, score);
            }}

            function describeSample(score) {{
                if (score < 4) {{
                    return 'Too few passages for effective analysis';
                }}
                if (score < 8) {{
                    return 'Small sample, results will be noisy';
                }}
                return 'Sufficient sample size';
            }}

            function colorForScore(score) {{
                if (score < 4) {{
                    return '#ef4444';
                }}
                if (score < 8) {{
                    return '#f59e0b';
                }}
                return '#22c55e';
            }}

            function updateSampleForForm(form) {{
                const checkboxes = form.querySelectorAll('input[name="selected_files"]');
                let totalEntries = 0;
                checkboxes.forEach((box) => {{
                    if (box.checked) {{
                        const rawCount = Number.parseInt(box.dataset.entryCount || '0', 10);
                        if (!Number.isNaN(rawCount)) {{
                            totalEntries += rawCount;
                        }}
                    }}
                }});

                const score = computeSampleScore(totalEntries);
                const fill = form.querySelector('.sample-meter-fill');
                const scoreLabel = form.querySelector('.sample-score');
                const descLabel = form.querySelector('.sample-description');
                const width = `${{(score / 10) * 100}}%`;
                if (fill) {{
                    fill.style.width = width;
                    fill.style.background = colorForScore(score);
                }}
                if (scoreLabel) {{
                    scoreLabel.textContent = `${{score.toFixed(1)}} / 10 (${{totalEntries}} passages)`;
                }}
                if (descLabel) {{
                    descLabel.textContent = describeSample(score);
                }}
            }}

            function showModal(message) {{
                statusEl.textContent = message || 'Starting analysis...';
                barEl.style.width = '6%';
                modal.classList.remove('hidden');
            }}

            function updateProgress(progress, message) {{
                const clamped = Math.min(100, Math.max(0, progress || 0));
                barEl.style.width = `${{clamped}}%`;
                if (message) {{
                    statusEl.textContent = message;
                }}
            }}

            async function pollStatus() {{
                try {{
                    const resp = await fetch('/analysis-status');
                    const payload = await resp.json();
                    const progress = typeof payload.progress === 'number' ? payload.progress : null;
                    updateProgress(progress ?? 10, payload.message || 'Running analysis...');

                    if (payload.done) {{
                        updateProgress(100, payload.message || 'Analysis complete. Redirecting to visuals...');
                        if (pollTimer) {{
                            clearTimeout(pollTimer);
                        }}
                        setTimeout(() => {{
                            window.location.href = payload.redirect_url || '/visuals';
                        }}, 700);
                        return;
                    }}

                    pollTimer = setTimeout(pollStatus, 1400);
                }} catch (err) {{
                    statusEl.textContent = 'Unable to read analysis status. Retrying...';
                    pollTimer = setTimeout(pollStatus, 2000);
                }}
            }}

            async function submitAnalysis(form, submitter) {{
                const pipelineMode = submitter?.dataset.pipelineMode || 'local';
                const pipelineInput = form.querySelector('input[name="pipeline_mode"]');
                if (pipelineInput) {{
                    pipelineInput.value = pipelineMode;
                }}

                const data = new FormData(form);
                const modeLabel = pipelineMode === 'api' ? 'Launching API pipeline (analysis3.py) ...' : 'Launching orchestrate_inference_pipeline ...';
                showModal(modeLabel);

                try {{
                    const resp = await fetch('/run-analysis', {{ method: 'POST', body: data }});
                    const payload = await resp.json();
                    if (!resp.ok || payload.error) {{
                        const message = payload.error || 'Unable to start analysis. Check logs for details.';
                        statusEl.textContent = message;
                        barEl.style.width = '0%';
                        return;
                    }}
                    updateProgress(10, payload.message || 'Analysis started...');
                    pollStatus();
                }} catch (err) {{
                    statusEl.textContent = 'Network error starting analysis. Please try again.';
                    barEl.style.width = '0%';
                }}
            }}

            forms.forEach((form) => {{
                const checkboxes = form.querySelectorAll('input[name=\"selected_files\"]');
                checkboxes.forEach((box) => {{
                    box.addEventListener('change', () => updateSampleForForm(form));
                }});
                updateSampleForForm(form);
                form.addEventListener('submit', (event) => {{
                    event.preventDefault();
                    submitAnalysis(form, event.submitter);
                }});
            }});
        }})();
    </script>
    """


def _render_visuals_header(title: str, message: Optional[str]) -> str:
    status_block = (
        f"<div class=\"helper\" style=\"margin-top:0.5rem;\">{html.escape(message)}</div>"
        if message
        else ""
    )
    return f"""
    <style>
        body {{
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            padding: 1.5rem;
            background: #f8fafc;
            color: #0f172a;
        }}
        .visuals-card {{
            max-width: 1024px;
            margin: 0 auto;
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 0.75rem;
            padding: 1.25rem 1.5rem;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.05);
        }}
        .visual-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 1rem;
            margin-top: 1rem;
        }}
        .visual-tile {{
            border: 1px solid #e5e7eb;
            border-radius: 0.75rem;
            padding: 0.75rem 1rem;
            background: #f9fafb;
        }}
        .primary-link {{
            color: #2563eb;
            text-decoration: none;
            font-weight: 600;
        }}
        .primary-link:hover {{
            text-decoration: underline;
        }}
        img.plot-preview {{
            max-width: 100%;
            height: auto;
            border-radius: 0.5rem;
            border: 1px solid #e5e7eb;
            background: #ffffff;
        }}
        .helper {{
            color: #475569;
        }}
        .breadcrumbs {{
            font-size: 0.95rem;
            margin-bottom: 0.25rem;
        }}
    </style>
    <div class="visuals-card">
        <div class="breadcrumbs"><a class="primary-link" href="/analysis">Back to analysis</a> · <a class="primary-link" href="/">Upload</a></div>
        <h1 style="margin: 0 0 0.35rem 0;">{html.escape(title)}</h1>
        {status_block}
    </div>
    """


def render_visuals_home(plot_index: Dict[str, Any], message: Optional[str]) -> str:
    header = _render_visuals_header("Board visuals", message)
    speaker_links = []
    for spk in plot_index.get("speakers", []):
        link = (
            f'<a class="primary-link" href="{url_for("visuals_for_speaker", speaker_slug=spk["slug"])}">'
            f"{html.escape(spk['name'])}</a>"
        )
        available = []
        if spk.get("overall"):
            available.append("overall metrics")
        if spk.get("topics"):
            available.append(f"{len(spk['topics'])} topic charts")
        if spk.get("assessment"):
            available.append("board member summary")
        detail = f"<div class='helper'>{', '.join(available) or 'No plots found'}</div>"
        speaker_links.append(f"<div class='visual-tile'>{link}{detail}</div>")

    speaker_grid = (
        "".join(speaker_links)
        if speaker_links
        else "<div class=\"helper\">No per-speaker plots found. Run the pipeline to generate them.</div>"
    )

    index_plot_name = plot_index.get("index_plot")
    index_section = ""
    if index_plot_name:
        index_src = url_for("serve_plot", filename=index_plot_name)
        index_section = f"""
        <div class=\"visual-tile\">
            <h3 style=\"margin-top:0;\">Composite index per speaker</h3>
            <img class=\"plot-preview\" src=\"{index_src}\" alt=\"Index per speaker plot\" />
        </div>
        """
    else:
        index_section = "<div class='helper'>No index plot found in board_plots.</div>"

    return f"""
    {header}
    <div class=\"visuals-card\" style=\"margin-top:1rem;\">
        <div class=\"visual-grid\">
            {index_section}
            <div class=\"visual-tile\">
                <h3 style=\"margin-top:0;\">Per-speaker metrics</h3>
                {speaker_grid}
            </div>
        </div>
    </div>
    """


def render_visuals_speaker(plot_index: Dict[str, Any], speaker_slug: str, message: Optional[str]) -> str:
    header = _render_visuals_header("Per-speaker visuals", message)
    speakers = {spk["slug"]: spk for spk in plot_index.get("speakers", [])}
    target = speakers.get(speaker_slug)
    if not target:
        return (
            header
            + "<div class='visuals-card' style='margin-top:1rem;'><div class='helper'>Speaker not found. "
            "Return to <a class=\"primary-link\" href=\"/visuals\">visuals</a>.</div></div>"
        )

    overall_section = "<div class='helper'>No overall metrics plot found for this speaker.</div>"
    if target.get("overall"):
        overall_src = url_for("serve_plot", filename=target["overall"])
        overall_section = f"""
        <img class=\"plot-preview\" src=\"{overall_src}\" alt=\"Metrics for {html.escape(target['name'])}\" />
        """

    topic_tiles = []
    for topic in target.get("topics", []):
        topic_url = url_for(
            "visuals_topic",
            speaker_slug=target["slug"],
            topic_slug=topic.get("slug") or "unknown",
        )
        detail_bits = []
        if topic.get("assessment"):
            detail_bits.append("summary available")
        if topic.get("filename"):
            detail_bits.append("plot ready")
        detail = (
            f"<div class='helper'>{', '.join(detail_bits) or 'No summary yet'}</div>"
        )
        topic_tiles.append(
            "<div class='visual-tile'>"
            f"<h4 style='margin-top:0;'>{html.escape(topic.get('label', 'Topic'))}</h4>"
            f"<a class=\"primary-link\" href=\"{topic_url}\">Open topic detail</a>"
            f"{detail}"
            "</div>"
        )

    topics_section = (
        "".join(topic_tiles)
        if topic_tiles
        else "<div class=\"helper\">No topic-level plots found for this speaker.</div>"
    )

    assessment_section = _render_member_assessment(target.get("assessment"))

    return f"""
    {header}
    <div class=\"visuals-card\" style=\"margin-top:1rem;\">
        <div class=\"breadcrumbs\"><a class=\"primary-link\" href=\"/visuals\">Back to visuals home</a></div>
        <h2 style=\"margin-top:0;\">{html.escape(target['name'])}</h2>
        {overall_section}
        <h3>Topics</h3>
        <div class=\"visual-grid\">
            {topics_section}
        </div>
        <h3 style=\"margin-top:1rem;\">Board member assessment</h3>
        {assessment_section}
    </div>
    """


def render_visuals_topic(
    plot_index: Dict[str, Any],
    speaker_slug: str,
    topic_slug: str,
    message: Optional[str],
) -> str:
    header = _render_visuals_header("Topic visuals", message)
    speakers = {spk["slug"]: spk for spk in plot_index.get("speakers", [])}
    target = speakers.get(speaker_slug)
    if not target:
        return (
            header
            + "<div class='visuals-card' style='margin-top:1rem;'><div class='helper'>Speaker not found. "
            "Return to <a class=\"primary-link\" href=\"/visuals\">visuals</a>.</div></div>"
        )

    topic_entry = next(
        (t for t in target.get("topics", []) if t.get("slug") == topic_slug), None
    )
    if not topic_entry:
        return (
            header
            + "<div class='visuals-card' style='margin-top:1rem;'><div class='helper'>Topic not found for this speaker. "
            f"Return to <a class=\"primary-link\" href=\"{url_for('visuals_for_speaker', speaker_slug=speaker_slug)}\">speaker visuals</a>.</div></div>"
        )

    topic_label = topic_entry.get("label") or topic_slug
    plot_block = "<div class='helper'>No plot available for this topic.</div>"
    if topic_entry.get("filename"):
        topic_src = url_for("serve_plot", filename=topic_entry["filename"])
        plot_block = (
            f"<img class=\"plot-preview\" src=\"{topic_src}\" alt=\"{html.escape(topic_label)} plot\" />"
        )

    assessment_section = _render_topic_assessment(topic_entry.get("assessment"))

    return f"""
    {header}
    <div class=\"visuals-card\" style=\"margin-top:1rem;\">
        <div class=\"breadcrumbs\"><a class=\"primary-link\" href=\"/visuals\">Back to visuals home</a> · <a class=\"primary-link\" href=\"{url_for('visuals_for_speaker', speaker_slug=speaker_slug)}\">Back to {html.escape(target['name'])}</a></div>
        <h2 style=\"margin-top:0;\">{html.escape(target['name'])} – {html.escape(topic_label)}</h2>
        <div class=\"visual-grid\">
            <div class=\"visual-tile\">{plot_block}</div>
            {assessment_section}
        </div>
    </div>
    """


def _render_member_assessment(assessment: Optional[Dict[str, Any]]) -> str:
    if not assessment:
        return "<div class='helper'>No board member assessment found. Run the pipeline to generate summaries.</div>"

    response_text = html.escape(assessment.get("response", "").strip())
    response_html = response_text.replace("\n", "<br>")
    narrative_block = (
        f"<div class='helper'>{response_html}</div>"
        if response_text
        else "<div class='helper'>Assessment content missing.</div>"
    )

    constructs = []
    doc_assessment = assessment.get("document_assessment") or {}
    for construct, payload in (doc_assessment.get("constructs") or {}).items():
        text = html.escape(str((payload or {}).get("assessment") or "").strip())
        if not text:
            continue
        constructs.append(
            f"<li><strong>{html.escape(str(construct))}:</strong> {text}</li>"
        )

    constructs_block = ""
    if constructs:
        constructs_block = (
            "<div class=\"helper\" style=\"font-weight:600; color:#111827; margin:0.5rem 0 0.25rem;\">Key document constructs</div>"
            + f"<ul style=\"margin-top:0; color:#334155;\">{''.join(constructs)}</ul>"
        )


    return (
        "<div class=\"visual-tile\" style=\"margin-top:0.5rem;\">"
        + "<div class=\"helper\" style=\"font-weight:700; color:#111827; margin-bottom:0.35rem;\">Final document-level assessment</div>"
        + narrative_block
        + constructs_block
        + "</div>"
    )


def _render_topic_assessment(assessment: Optional[Dict[str, Any]]) -> str:
    if not assessment:
        return "<div class='helper'>No topic assessment found. Run the pipeline to generate summaries.</div>"

    response_text = html.escape((assessment.get("response") or "").strip())
    response_html = response_text.replace("\n", "<br>") if response_text else ""

    narrative_block = (
        f"<div class=\"helper\">{response_html}</div>"
        if response_text
        else "<div class='helper'>Assessment content missing.</div>"
    )

    passage_items = []
    for passage in assessment.get("passages") or []:
        idx = passage.get("index") if isinstance(passage, dict) else None
        text = (
            html.escape(str(passage.get("text")))
            if isinstance(passage, dict)
            else html.escape(str(passage))
        )
        if not text:
            continue
        prefix = f"[{idx}] " if idx is not None else ""
        passage_items.append(f"<li>{prefix}{text}</li>")

    passages_block = (
        f"<div class='helper' style='margin-top:0.5rem;'><strong>Topic-aligned passages:</strong><ul>{''.join(passage_items)}</ul></div>"
        if passage_items
        else ""
    )

    return (
        "<div class=\"visual-tile\" style=\"margin-top:0.5rem;\">"
        + narrative_block
        + passages_block
        + "</div>"
    )

def _fmt_score(value: Any) -> str:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "n/a"
        if isinstance(value, (int, float)):
            return f"{value:.2f}"
    except Exception:  # pragma: no cover - defensive formatting
        return "n/a"
    return html.escape(str(value))


def _set_upload_metadata(paths: List[Path], names: List[str], doc_kind: str) -> None:
    parsed_kind = doc_kind if doc_kind in {"minutes", "transcript"} else "transcript"
    global UPLOAD_METADATA, CURRENT_SPEAKER_NAMES, CURRENT_DOC_KIND
    CURRENT_SPEAKER_NAMES = names
    CURRENT_DOC_KIND = parsed_kind
    for path in paths:
        UPLOAD_METADATA[str(path)] = {"names": names, "kind": parsed_kind}


def _metadata_for_path(path: Path) -> Dict[str, Any]:
    return UPLOAD_METADATA.get(str(path), {"names": list(CURRENT_SPEAKER_NAMES), "kind": CURRENT_DOC_KIND})


def render_upload_page(
    latest_template: Optional[Dict[str, Any]], status: Optional[str] = None
) -> str:
    latest_name = html.escape(latest_template.get("name", "") if latest_template else "")
    active_topics = load_allowed_topics()
    current_topics_value = "\n".join(active_topics)
    default_topics_text = ", ".join(DEFAULT_ALLOWED_TOPICS)
    status_block = (
        f"<div class=\"helper\" style=\"margin:0.5rem 0; color:#065f46;\">{html.escape(status)}</div>"
        if status
        else ""
    )
    return f"""
    <style>
        body {{
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            padding: 1.5rem;
            background: #f8fafc;
        }}
        .upload-card {{
            max-width: 720px;
            margin: 0 auto;
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 0.75rem;
            padding: 1.5rem;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.05);
        }}
        .upload-card h1 {{
            margin-top: 0;
            margin-bottom: 0.5rem;
        }}
        .upload-card p {{
            color: #4b5563;
        }}
        .upload-actions {{
            margin-top: 1rem;
            display: flex;
            gap: 0.5rem;
            align-items: center;
        }}
        .field-group {{
            margin-top: 0.75rem;
            display: flex;
            flex-direction: column;
            gap: 0.35rem;
        }}
        .inline-group {{
            display: flex;
            gap: 0.75rem;
            align-items: center;
            flex-wrap: wrap;
        }}
        .primary-btn {{
            background: #2563eb;
            color: white;
            border: none;
            border-radius: 0.5rem;
            padding: 0.65rem 1rem;
            cursor: pointer;
        }}
        .input-field {{
            padding: 0.5rem 0.75rem;
            border: 1px solid #d1d5db;
            border-radius: 0.5rem;
            flex: 1 1 auto;
            font-family: inherit;
        }}
        .textarea-field {{
            width: 100%;
            min-height: 90px;
            resize: vertical;
            padding: 0.65rem 0.75rem;
            border: 1px solid #d1d5db;
            border-radius: 0.5rem;
            font-family: inherit;
        }}
        .helper {{
            color: #374151;
            margin-top: 0.35rem;
            font-size: 0.95rem;
        }}
        .latest-template {{
            margin-top: 0.75rem;
            font-style: italic;
            color: #111827;
        }}
    </style>
    <div class="upload-card">
        <h1>Upload documents</h1>
        <p>Select PDF or DOCX files to review agendas and minutes. Click "Check annotations" to begin.</p>
        {status_block}
        <form action="/upload" method="post" enctype="multipart/form-data">
            <div class="upload-actions">
                <input class="input-field" type="file" name="files" accept=".pdf,.docx" multiple required />
                <button class="primary-btn" type="submit">Check annotations</button>
            </div>
            <div class="field-group">
                <label for="board-names">Board member names (comma separated)</label>
                <input id="board-names" class="input-field" type="text" name="board_names" placeholder="e.g., Farah Idris, James Tan, Victor Ong" />
            </div>
            <div class="field-group">
                <label>What are you uploading?</label>
                <div class="inline-group">
                    <label class="inline-group"><input type="radio" name="doc_kind" value="transcript" checked /> Transcripts</label>
                    <label class="inline-group"><input type="radio" name="doc_kind" value="minutes" /> Minutes</label>
                </div>
            </div>
            <div class="helper">Files are processed in the order they are uploaded.</div>
            <div class="latest-template">Latest template: {latest_name or 'None saved yet'}.</div>
        </form>
    </div>
    <div class="upload-card">
        <h2>Allowed topics</h2>
        <p>Use the custom list below when running the inference pipelines. Leave the field empty to reset to the default set.</p>
        <form action="/topics" method="post">
            <div class="field-group">
                <label for="allowed-topics">Allowed topics override</label>
                <textarea id="allowed-topics" name="allowed_topics" class="textarea-field" placeholder="One topic per line or comma separated">{html.escape(current_topics_value)}</textarea>
                <div class="helper">Current default: {html.escape(default_topics_text)}</div>
            </div>
            <div class="upload-actions">
                <button class="primary-btn" type="submit">Save allowed topics</button>
            </div>
        </form>
    </div>
    <div class="upload-card">
        <h2>Upload CSV minutes (skip annotations)</h2>
        <p>Upload a CSV with columns <strong>Agenda Item</strong>, <strong>Speaker</strong>, and <strong>Minutes/Text</strong>. We'll convert it directly into a JSON file.</p>
        <form action="/upload-csv" method="post" enctype="multipart/form-data">
            <div class="upload-actions">
                <input class="input-field" type="file" name="csv_files" accept=".csv" multiple required />
                <button class="primary-btn" type="submit">Create JSON and review</button>
            </div>
            <div class="field-group">
                <label for="csv-board-label">Board label (optional)</label>
                <input id="csv-board-label" class="input-field" type="text" name="board_label" placeholder="Defaults to the CSV file name" />
            </div>
            <div class="field-group">
                <label>Target folder</label>
                <div class="inline-group">
                    <label class="inline-group"><input type="radio" name="csv_kind" value="minutes" checked /> Minutes JSON</label>
                    <label class="inline-group"><input type="radio" name="csv_kind" value="transcript" /> Raw transcript JSON</label>
                </div>
            </div>
            <div class="helper">We'll skip the annotation UI and jump straight to the analysis screen after upload.</div>
        </form>
    </div>
    <div class="upload-card">
        <h2>Review JSONs and run analysis</h2>
        <p>Skip ahead to orchestrate_inference_pipeline and see which JSON files are available.</p>
        <a class="primary-btn" href="/analysis" style="text-decoration:none; display:inline-block; margin-top:0.5rem;">Go to analysis screen</a>
    </div>
    """


def build_flask_app(default_doc: Optional[Path], template_debug: bool = False) -> Flask:
    if not HAS_FLASK:
        raise RuntimeError("Flask is not installed; install flask to use the web UI.")

    app = Flask(__name__)

    @app.route("/")
    def index():
        latest_template = _latest_template_entry()
        status = request.args.get("status")
        return render_upload_page(latest_template, status=status)

    @app.route("/topics", methods=["POST"])
    def update_topics():
        raw_topics = request.form.get("allowed_topics", "")
        parsed_topics = parse_topic_list(raw_topics)
        cleaned = save_allowed_topics(parsed_topics)
        message = (
            f"Saved {len(cleaned)} allowed topics." if parsed_topics else "Reset to default allowed topics."
        )
        return redirect(url_for("index", status=message))

    @app.route("/analysis")
    def analysis_home():
        minutes_files, transcript_files = _list_available_jsons()
        return render_analysis_page(minutes_files, transcript_files)

    @app.route("/plots/<path:filename>")
    def serve_plot(filename: str):
        target = BOARD_PLOTS_DIR / filename
        if not target.exists():
            return "Plot not found", 404
        return send_from_directory(BOARD_PLOTS_DIR, filename)

    @app.route("/visuals")
    def visuals_home():
        status = request.args.get("status")
        plot_index = _collect_plot_index()
        return render_visuals_home(plot_index, status)

    @app.route("/visuals/<speaker_slug>")
    def visuals_for_speaker(speaker_slug: str):
        status = request.args.get("status")
        plot_index = _collect_plot_index()
        return render_visuals_speaker(plot_index, speaker_slug, status)

    @app.route("/visuals/<speaker_slug>/topic/<topic_slug>")
    def visuals_topic(speaker_slug: str, topic_slug: str):
        status = request.args.get("status")
        plot_index = _collect_plot_index()
        return render_visuals_topic(plot_index, speaker_slug, topic_slug, status)

    @app.route("/upload", methods=["POST"])
    def handle_upload():
        if "files" not in request.files:
            return "No files uploaded", 400

        files = request.files.getlist("files")
        saved: List[Path] = []
        UPLOAD_DIR.mkdir(exist_ok=True, parents=True)

        names_raw = request.form.get("board_names", "")
        doc_kind = request.form.get("doc_kind", "transcript")
        parsed_names = parse_name_list(names_raw)
        if not parsed_names:
            parsed_names = ["Other Speaker"]

        for file in files:
            filename = Path(file.filename or "").name
            if not filename:
                continue
            ext = Path(filename).suffix.lower()
            if ext not in {".pdf", ".docx"}:
                continue
            target = UPLOAD_DIR / filename
            file.save(target)
            saved.append(target)

        if not saved:
            return "No valid files uploaded (use PDF or DOCX).", 400

        _set_upload_queue(saved)
        _set_upload_metadata(saved, parsed_names, doc_kind)
        return redirect("/annotate")

    @app.route("/upload-csv", methods=["POST"])
    def handle_csv_upload():
        if "csv_files" not in request.files:
            return "No CSV files uploaded", 400

        csv_files = request.files.getlist("csv_files")
        board_label = (request.form.get("board_label") or "").strip() or None
        doc_kind = request.form.get("csv_kind", "minutes")

        saved: List[str] = []
        errors: List[str] = []
        UPLOAD_DIR.mkdir(exist_ok=True, parents=True)
        _ensure_generated_dirs()

        for csv_file in csv_files:
            filename = Path(csv_file.filename or "").name
            if not filename:
                continue

            temp_path = UPLOAD_DIR / filename
            csv_file.save(temp_path)

            try:
                payload = _build_payload_from_csv(temp_path, board_label)
            except ValueError as err:
                errors.append(f"{filename}: {err}")
                continue

            target_dir = MINUTES_TRANSCRIPTS_DIR if doc_kind == "minutes" else RAW_TRANSCRIPTS_DIR
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / f"{Path(filename).stem}.json"
            target_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            saved.append(target_path.name)

        minutes_files, transcript_files = _list_available_jsons()
        status_bits = []
        if saved:
            status_bits.append(f"Created JSON files: {', '.join(saved)}")
        if errors:
            status_bits.append(f"Errors: {', '.join(errors)}")
        message = "; ".join(status_bits) if status_bits else "No CSV files were processed."
        return render_analysis_page(minutes_files, transcript_files, message)

    @app.route("/annotate")
    def annotate():
        path_arg = request.args.get("path")

        doc_path = Path(path_arg) if path_arg else _active_queue_path(default_doc)
        if doc_path is None:
            return "No document available. Upload a file first.", 400

        metadata = _metadata_for_path(doc_path)
        speaker_names = metadata.get("names") or CURRENT_SPEAKER_NAMES or ["Other Speaker"]

        if not doc_path.exists():
            return f"File not found: {doc_path}", 404

        (
            blocks,
            agenda_result,
            agenda_candidates,
            speaker_result,
            speaker_candidates,
            spans,
            membership,
        ) = _parse_document(doc_path, speaker_names)

        if template_debug:
            debug_payload = build_debug_report(
                doc_path,
                blocks,
                agenda_result,
                agenda_candidates,
                speaker_result,
                speaker_candidates,
                spans,
                speaker_names,
            )
            debug_path = doc_path.with_suffix(doc_path.suffix + ".debug.json")
            try:
                debug_path.parent.mkdir(parents=True, exist_ok=True)
                debug_path.write_text(
                    json.dumps(debug_payload, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                print(f"[debug] Wrote template debug report to {debug_path}")
            except OSError as err:  # pragma: no cover - defensive
                print(f"[debug] Unable to write template debug report: {err}")

        global CURRENT_DOC, CURRENT_BLOCKS, CURRENT_AGENDA_RESULT, CURRENT_SPEAKER_RESULT, CURRENT_SPANS
        CURRENT_DOC = doc_path
        CURRENT_BLOCKS = blocks
        CURRENT_AGENDA_RESULT = agenda_result
        CURRENT_SPEAKER_RESULT = speaker_result
        CURRENT_SPANS = spans

        queue_state = {
            "current": CURRENT_QUEUE_INDEX + 1 if UPLOAD_QUEUE else 1,
            "total": len(UPLOAD_QUEUE) if UPLOAD_QUEUE else 1,
            "label": doc_path.name,
        }

        html = render_html_blocks(
            blocks,
            membership,
            spans,
            speaker_names,
            template_entries=_load_template_store(),
            latest_template=_latest_template_entry(),
            queue_state=queue_state,
            template_debug=template_debug,
        )
        return html

    @app.route("/event", methods=["POST"])
    def handle_event():
        data = request.get_json(force=True, silent=True) or {}
        log_ui_event(data)
        return jsonify({"status": "ok"})

    @app.route("/templates", methods=["GET"])
    def list_templates():
        entries = _load_template_store()
        return jsonify({"templates": entries, "latest": _latest_template_entry()})

    @app.route("/templates", methods=["POST"])
    def save_template():
        payload = request.get_json(force=True, silent=True) or {}
        name = str(payload.get("name", "")).strip()
        if not name:
            return jsonify({"error": "Template name required"}), 400
        entries = _load_template_store()
        entry = {
            "name": name,
            "saved_at": datetime.utcnow().isoformat(),
            "agenda": payload.get("agenda", {}),
            "minutes": payload.get("minutes", {}),
        }
        entries.append(entry)
        _write_template_store(entries)
        return jsonify({"status": "saved", "template": entry})

    @app.route("/templates/<name>", methods=["GET"])
    def load_template(name: str):
        entries = _load_template_store()
        for entry in entries:
            if entry.get("name") == name:
                return jsonify({"template": entry})
        return jsonify({"error": "Template not found"}), 404

    @app.route("/next-doc", methods=["POST"])
    def next_doc():
        global CURRENT_QUEUE_INDEX
        if UPLOAD_QUEUE and CURRENT_QUEUE_INDEX + 1 < len(UPLOAD_QUEUE):
            CURRENT_QUEUE_INDEX += 1
            next_path = UPLOAD_QUEUE[CURRENT_QUEUE_INDEX]
            encoded = quote(str(next_path))
            return jsonify({"next": f"/annotate?path={encoded}", "index": CURRENT_QUEUE_INDEX})
        return jsonify({"done": True})

    @app.route("/analysis-status")
    def analysis_status():
        global ANALYSIS_PROCESS, ANALYSIS_LAST_EXIT

        redirect_url = url_for("visuals_home")
        if ANALYSIS_PROCESS is None and ANALYSIS_STARTED_AT is None:
            return jsonify(
                {
                    "running": False,
                    "done": False,
                    "progress": 0,
                    "message": "Waiting to start an analysis run.",
                    "redirect_url": redirect_url,
                }
            )

        if ANALYSIS_PROCESS is not None:
            code = ANALYSIS_PROCESS.poll()
            if code is None:
                llm_progress, llm_message = _llm_inference_progress()
                if llm_progress is not None:
                    progress = llm_progress
                    message = llm_message or "LLM inference running..."
                else:
                    elapsed = time.time() - ANALYSIS_STARTED_AT if ANALYSIS_STARTED_AT else 0
                    ramp = [5, 10, 15, 20, 23, 26, 28, 30, 32, 33, 33]
                    slot = min(len(ramp) - 1, int(elapsed // 3))
                    progress = min(ramp[slot], PROGRESS_PREP_PORTION)
                    message = "orchestrate_inference_pipeline is running..."
                return jsonify(
                    {
                        "running": True,
                        "done": False,
                        "progress": progress,
                        "message": message,
                        "redirect_url": redirect_url,
                    }
                )

            ANALYSIS_LAST_EXIT = code
            ANALYSIS_PROCESS = None
            _clear_llm_run_state()

        exit_summary = "Analysis finished successfully." if ANALYSIS_LAST_EXIT == 0 else f"Analysis completed with exit code {ANALYSIS_LAST_EXIT}."
        return jsonify(
            {
                "running": False,
                "done": True,
                "progress": 100,
                "message": exit_summary,
                "redirect_url": redirect_url,
            }
        )

    @app.route("/run-analysis", methods=["POST"])
    def run_analysis():
        global ANALYSIS_PROCESS, ANALYSIS_STARTED_AT, ANALYSIS_LAST_EXIT

        mode = request.form.get("mode", "raw")
        minutes_mode = mode == "minutes"
        pipeline_mode = request.form.get("pipeline_mode", "local")
        use_api = pipeline_mode == "api"
        selected_raw = request.form.getlist("selected_files")
        selected_files = [Path(p) for p in selected_raw if p]
        use_logit = request.form.get("use_logit") == "1"
        normalize_inference = request.form.get("normalize_inference", "1") == "1"
        minutes_use_default_models = request.form.get("minutes_use_default_models") == "1"
        minutes_use_substantiveness = request.form.get("minutes_use_substantiveness") == "1"
        message = "orchestrate_inference_pipeline.py not found."
        if ORCHESTRATE_PIPELINE_PATH.exists():
            started_at = time.time()
            api_total_calls = _estimate_api_total_calls(minutes_mode, selected_files)
            api_progress_path = _analysis3_progress_path()
            if use_api:
                try:
                    api_progress_path.unlink()
                except FileNotFoundError:
                    pass
            proc = _launch_orchestrate_pipeline(
                minutes=minutes_mode,
                files=selected_files or None,
                use_api=use_api,
                started_at=started_at,
                use_logit=use_logit,
                normalize_inference=normalize_inference,
                minutes_use_default_models=minutes_use_default_models,
                minutes_use_substantiveness=minutes_use_substantiveness,
            )
            ANALYSIS_PROCESS = proc
            ANALYSIS_STARTED_AT = started_at
            ANALYSIS_LAST_EXIT = None
            extra_state: Dict[str, Any] = {}
            if use_api:
                extra_state = {
                    "preferred_source": "api_progress",
                    "api_progress_path": str(api_progress_path),
                }
                if api_total_calls is not None:
                    extra_state["total_calls"] = api_total_calls
                    extra_state["api_total_calls"] = api_total_calls
            else:
                extra_state = _prime_local_llm_progress(minutes_mode, selected_files)
            _seed_llm_run_state_metadata(
                ANALYSIS_STARTED_AT, pid=proc.pid if proc else None, extra=extra_state
            )
            minutes_flag = " --minutes" if minutes_mode else ""
            pipeline_flag = " --api" if use_api else ""
            message = (
                f"Started orchestrate_inference_pipeline{minutes_flag}{pipeline_flag} (pid {proc.pid}). Check logs for progress."
            )

            return jsonify({"started": True, "message": message})

        return jsonify({"error": message}), 400

    return app


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def parse_name_list(name_str: str) -> List[str]:
    return [n.strip() for n in name_str.split(",") if n.strip()]


def parse_topic_list(raw_topics: str) -> List[str]:
    parts = re.split(r"[,\n]", raw_topics or "")
    return [part.strip() for part in parts if part.strip()]


def _run_cli(path: Path, speaker_names: List[str], debug: Optional[str]):
    print(f"Loading blocks from {path} ...")
    blocks = load_blocks(path)
    print(f"Loaded {len(blocks)} blocks.")

    print("Detecting agenda pattern...")
    agenda_result, agenda_candidates = detect_best_agenda(blocks)

    print("Detecting speaker pattern...")
    speaker_result, speaker_candidates = detect_best_speakers(blocks, speaker_names)

    print("Grouping minute spans...")
    spans = group_minutes(blocks, speaker_result.starts, agenda_result.indices)

    print_summary(blocks, agenda_result, speaker_result, spans)

    if debug is not None:
        debug_path = Path(debug) if debug else path.with_suffix(path.suffix + ".debug.json")
        debug_payload = build_debug_report(
            path,
            blocks,
            agenda_result,
            agenda_candidates,
            speaker_result,
            speaker_candidates,
            spans,
            speaker_names,
        )
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        debug_path.write_text(
            json.dumps(debug_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Wrote debug analysis to {debug_path}")


def main():
    parser = argparse.ArgumentParser(description="Heuristic board meeting parser")
    parser.add_argument(
        "input",
        nargs="?",
        type=str,
        help=(
            "Input .txt, .pdf, or .docx file. Required for cli mode; optional for "
            "flask mode."
        ),
    )
    parser.add_argument(
        "--debug",
        nargs="?",
        const="",
        help=(
            "Write JSON file describing parsing decisions in cli mode (optional custom path). "
            "Defaults to <input>.debug.json. When running in flask mode, enables "
            "template application debug logging."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["cli", "flask"],
        default="cli",
        help=(
            "Run the CLI only (cli) or launch a lightweight Flask UI (flask)."
        ),
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host for the Flask server when running in flask mode.",
    )
    parser.add_argument(
        "--port", type=int, default=5000, help="Port for the Flask server in flask mode."
    )

    args = parser.parse_args()

    debug_flag = args.debug is not None

    if args.mode == "cli":
        if not args.input:
            raise SystemExit("The input file is required when running in cli mode.")

        path = Path(args.input)
        if not path.exists():
            raise SystemExit(f"File not found: {path}")

        _run_cli(path, ["Other Speaker"], args.debug)
    else:
        if not HAS_FLASK:
            raise SystemExit("Flask is not installed. Install it to run the web UI.")
        default_doc = Path(args.input) if args.input else None
        app = build_flask_app(default_doc, template_debug=debug_flag)
        app.run(host=args.host, port=args.port, debug=debug_flag)


if __name__ == "__main__":
    main()
