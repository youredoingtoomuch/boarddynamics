#!/usr/bin/env python3
"""
DBpedia multi-domain extractor (v5 + LLM-based parent/sibling pruning + batched graph queries).

Dynamic pipeline that uses:
- Keyword filters (as before).
- GPT-5-nano to prune parent and sibling category names
  *before* we pay for entity sampling and wider expansion.
- Batched SPARQL calls (VALUES) for parents/siblings via helpers in dbextract_static.py.

Static configs and helpers live in dbextract_static.py.
Run:
    python dbextract.py
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List, Tuple, Set
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm
from openai import OpenAI

from dbextract_static import (
    DOMAIN_CONFIG,
    make_sparql,
    run_query,
    get_val,
    has_any_keyword,
    category_label_is_excluded,
    build_class_query,
    build_seed_category_query,
    get_parents_for_many,
    get_siblings_for_many,
    sample_entities_for_category,
    extract_entities_for_category,
)

# --------------------------------------------------------------------
# Output + dynamic knobs / thresholds
# --------------------------------------------------------------------

OUT_PATH = Path("dbpedia_terms_multi_domain_v5_llm_batched.jsonl")

# CLASS-based extraction
MAX_CLASS_PAGES = 5
CLASS_PAGE_SIZE = 400

# CATEGORY-based:
MAX_SEED_CATS = 80          # label-based candidates per domain
SAMPLE_LIMIT = 10           # entities sampled when testing a category
MIN_HITS_FOR_CATEGORY = 1   # keyword hits needed in samples

EXTRACT_LIMIT_PER_CATEGORY = 250  # entities per accepted category

# LLM pruning:
LLM_MODEL_NAME = "gpt-5-nano"
LLM_BATCH_SIZE = 10          # number of names per LLM prompt
LLM_NUM_WORKERS = 10         # parallel LLM calls per domain

client = OpenAI()

# --------------------------------------------------------------------
# LLM helpers
# --------------------------------------------------------------------

def normalize_name_for_match(name: str) -> str:
    """
    Normalise a name for robust matching between DBpedia labels and LLM output:
    - lowercased
    - spaces and underscores treated as equivalent
    - multiple whitespace collapsed
    """
    import re
    s = name.lower()
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_text_from_chat_response(resp) -> str:
    """
    Robustly extract the text content from the OpenAI chat completion response.
    Same pattern as in your reference script.
    """
    if resp is None:
        raise RuntimeError("Chat completion returned None")

    # Object-style (new SDK)
    choices = getattr(resp, "choices", None)
    if choices is not None:
        if not choices:
            raise RuntimeError(f"Chat completion has empty choices: {resp}")
        choice0 = choices[0]
        message = getattr(choice0, "message", None)
        if message is not None:
            content = getattr(message, "content", None)
            if content:
                if isinstance(content, str):
                    return content
                # If content is a list of parts, best-effort concatenation
                try:
                    parts_text = []
                    for part in content:
                        text_part = getattr(part, "text", None)
                        if text_part is None and isinstance(part, dict):
                            text_part = part.get("text")
                        if text_part:
                            parts_text.append(text_part)
                    if parts_text:
                        return "".join(parts_text)
                except Exception:
                    pass

    # Dict-style fallback (older SDK)
    if isinstance(resp, dict):
        choices = resp.get("choices")
        if not choices:
            raise RuntimeError(f"Chat completion dict has empty choices: {resp}")
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if content:
            return content

    raise RuntimeError(f"Unexpected chat completion structure: {repr(resp)}")


def build_llm_prompt_for_categories(
    domain: str,
    seed_label: str,
    stage: str,
    names: List[str],
) -> str:
    """
    Build a user prompt to ask GPT-5-nano which category names are relevant.

    stage: "parent" or "sibling" (for instruction flavour).
    """
    stage_descr = "PARENT categories" if stage == "parent" else "CHILD categories (siblings under a broader category)"

    bullet_lines = "\n".join(f"- {name}" for name in names)

    prompt = f"""
You are helping select DBpedia categories for building a terminology list.

Domain: {domain}
Seed category (starting point): "{seed_label}"

You are given a small list of {stage_descr}:
{bullet_lines}

Task:
- Select ONLY the names that are RELEVANT to domain-specific terminology or entities for the given domain.
- A relevant category should primarily contain concepts, institutions, instruments, regulations, or entities closely tied to the domain.
- Ignore categories that are:
  - About films, TV, music, fiction, geography, biographies, or other clearly off-topic content.
  - Extremely generic or structural (e.g., "Articles containing ...", "Use dmy dates", etc.).

Output format:
- Return ONLY a comma-separated list of the category NAMES you consider relevant.
- Use the names EXACTLY as given above (no extra commentary, no quotes, no numbering).
""".strip()

    return prompt


def llm_filter_category_names_for_batch(
    domain: str,
    seed_label: str,
    stage: str,
    names: List[str],
) -> Set[str]:
    """
    Call GPT-5-nano once for a small batch of names and return the subset
    that are considered relevant, as a set of the *original* names.

    Robust parsing:
    - We normalise both the model's outputs and candidate names.
    - We handle commas, newlines, or other separators.
    """
    if not names:
        return set()

    user_prompt = build_llm_prompt_for_categories(domain, seed_label, stage, names)

    resp = client.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are a careful assistant that selects only the most relevant category names for a given domain. You are looking for categories that relate to or contain information that demonstrates technical expertise in this domain.",
            },
            {"role": "user", "content": user_prompt},
        ],
    )

    text_raw = extract_text_from_chat_response(resp)
    text = text_raw.strip()

    # Split by commas AND newlines to be robust to formatting
    import re
    parts = re.split(r"[,;\n]+", text)
    parts = [p.strip() for p in parts if p.strip()]

    # Normalise candidate names
    name_norm_map = {normalize_name_for_match(n): n for n in names}

    selected: Set[str] = set()
    for p in parts:
        np = normalize_name_for_match(p)
        if np in name_norm_map:
            selected.add(name_norm_map[np])
        else:
            # fallback: substring containment on normalised strings
            for key_norm, orig_name in name_norm_map.items():
                if np and np in key_norm:
                    selected.add(orig_name)

    return selected


def llm_filter_category_dict(
    domain: str,
    seed_label: str,
    stage: str,
    categories: Dict[str, str],
) -> Dict[str, str]:
    """
    Apply GPT-5-nano filtering to a dict of {uri: label} for parents or siblings.

    - Splits labels into batches of up to LLM_BATCH_SIZE.
    - Runs calls in parallel using ThreadPoolExecutor.
    - Returns a filtered dict containing only URIs whose label was selected.
    """
    if not categories:
        return {}

    uris = list(categories.keys())
    labels = [categories[u] for u in uris]

    # Build batches of (uri, label)
    batches: List[List[Tuple[str, str]]] = []
    current: List[Tuple[str, str]] = []
    for u, label in zip(uris, labels):
        current.append((u, label))
        if len(current) >= LLM_BATCH_SIZE:
            batches.append(current)
            current = []
    if current:
        batches.append(current)

    kept_uris: Set[str] = set()

    def process_batch(batch: List[Tuple[str, str]]) -> Set[str]:
        batch_labels = [lbl for (_, lbl) in batch]
        # If LLM fails for any reason, fall back to keeping all in this batch
        try:
            selected_labels = llm_filter_category_names_for_batch(
                domain=domain,
                seed_label=seed_label,
                stage=stage,
                names=batch_labels,
            )
            if not selected_labels:
                return set()
            selected_norm = {normalize_name_for_match(s) for s in selected_labels}
            out_uris: Set[str] = set()
            for uri, lbl in batch:
                if normalize_name_for_match(lbl) in selected_norm:
                    out_uris.add(uri)
            return out_uris
        except Exception as e:
            print(f"[{domain}] LLM filter error in {stage} batch: {e}")
            # fallback: keep all in this batch
            return {u for (u, _) in batch}

    with ThreadPoolExecutor(max_workers=LLM_NUM_WORKERS) as executor:
        futures = [executor.submit(process_batch, batch) for batch in batches]
        for fut in as_completed(futures):
            try:
                res = fut.result()
                kept_uris.update(res)
            except Exception as e:
                print(f"[{domain}] LLM batch error in {stage}: {e}")

    # Build filtered dict
    filtered: Dict[str, str] = {uri: categories[uri] for uri in kept_uris}
    return filtered


# --------------------------------------------------------------------
# CLASS-BASED extraction
# --------------------------------------------------------------------

def extract_by_class_for_domain(domain: str, cfg: Dict, sparql, out_file):
    classes = cfg.get("classes") or []
    if not classes:
        print(f"[{domain}] No classes configured; skipping class-based extraction.")
        return

    print(f"[{domain}] CLASS extraction (with hard keyword filter)…")
    seen: Set[str] = set()
    comment_keywords: List[str] = cfg.get("comment_keywords") or []

    for page in tqdm(range(MAX_CLASS_PAGES), desc=f"{domain} (class pages)"):
        offset = page * CLASS_PAGE_SIZE
        query = build_class_query(classes, limit=CLASS_PAGE_SIZE, offset=offset)
        rows = run_query(sparql, query)
        if not rows:
            break

        for row in rows:
            uri = get_val(row, "entity")
            label = get_val(row, "label") or ""
            comment = get_val(row, "comment") or ""
            class_uri = get_val(row, "class")

            if not uri or uri in seen:
                continue

            text = (label + " " + comment).lower()
            if comment_keywords and not has_any_keyword(text, comment_keywords):
                continue

            seen.add(uri)

            record = {
                "domain": domain,
                "uri": uri,
                "label": label,
                "comment": comment,
                "source": "dbpedia",
                "extraction_mode": "class",
                "class_uri": class_uri,
            }
            out_file.write(json.dumps(record, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------
# CATEGORY-based helpers (dynamic)
# --------------------------------------------------------------------

def category_is_relevant(
    samples: List[Tuple[str, str]],
    comment_keywords: List[str],
    min_hits: int = MIN_HITS_FOR_CATEGORY,
) -> bool:
    """
    Cheap heuristic relevance test for a category, based on sampled entities.
    """
    if not samples:
        return False
    hits = 0
    for label, comment in samples:
        text = (label + " " + comment).lower()
        if has_any_keyword(text, comment_keywords):
            hits += 1
            if hits >= min_hits:
                return True
    return False


def discover_seed_categories(
    domain: str,
    cfg: Dict,
    sparql,
) -> Dict[str, str]:
    """
    Find label-matching categories and validate them via sampling.
    (LLM is used later on parents/siblings rather than here.)
    """
    cat_keywords: List[str] = cfg.get("category_keywords") or []
    if not cat_keywords:
        print(f"[{domain}] No category_keywords configured; skipping seed discovery.")
        return {}

    comment_keywords: List[str] = cfg.get("comment_keywords") or []

    print(f"[{domain}] Discovering SEED categories (label-based)…")
    query = build_seed_category_query(cat_keywords, limit=MAX_SEED_CATS)
    rows = run_query(sparql, query)

    candidate_seeds: Dict[str, str] = {}
    for row in rows:
        uri = get_val(row, "cat")
        label = get_val(row, "catLabel") or ""
        if not uri:
            continue
        if category_label_is_excluded(label):
            continue
        candidate_seeds[uri] = label

    print(f"[{domain}] Candidate seed categories (label-only): {len(candidate_seeds)}")

    print(f"[{domain}] Validating seeds via sampled entities…")
    seeds: Dict[str, str] = {}
    for cat_uri, cat_label in tqdm(candidate_seeds.items(), desc=f"{domain} (seed validation)"):
        samples = sample_entities_for_category(sparql, cat_uri, limit=SAMPLE_LIMIT)
        if category_is_relevant(samples, comment_keywords):
            seeds[cat_uri] = cat_label

    print(f"[{domain}] Final seed categories (after validation): {len(seeds)}")
    return seeds


def extract_by_category_with_siblings_for_domain(
    domain: str,
    cfg: Dict,
    sparql,
    out_file,
):
    """
    Category pipeline with batched graph queries + LLM pruning:

    - Discover & validate seeds.
    - Batch-fetch parents for all seeds.
    - LLM-filter parents per seed.
    - Batch-fetch siblings for all parents.
    - LLM-filter siblings per seed/parent.
    - For each kept sibling, run keyword-based sampling check.
    - Extract entities from:
        * seeds (category_seed)
        * kept siblings (category_sibling)
    """
    cat_keywords: List[str] = cfg.get("category_keywords") or []
    if not cat_keywords:
        print(f"[{domain}] No category_keywords; skipping category-based extraction.")
        return

    comment_keywords: List[str] = cfg.get("comment_keywords") or []

    # --- Discover and validate seeds ---
    seeds = discover_seed_categories(domain, cfg, sparql)
    if not seeds:
        return

    seed_cats: Dict[str, str] = dict(seeds)
    sibling_cats: Dict[str, str] = {}

    # --- Batch-fetch parents for all seeds ---
    seed_uris = list(seed_cats.keys())
    parents_by_seed = get_parents_for_many(sparql, seed_uris)
    print(f"[{domain}] Batch-fetched parents for {len(parents_by_seed)} seeds.")

    # Collect all parent URIs for batch sibling retrieval
    all_parent_uris: Set[str] = set()
    for seed_uri, parents in parents_by_seed.items():
        for p_uri in parents.keys():
            all_parent_uris.add(p_uri)

    # --- Batch-fetch siblings for all parents ---
    siblings_by_parent: Dict[str, Dict[str, str]] = {}
    if all_parent_uris:
        siblings_by_parent = get_siblings_for_many(sparql, list(all_parent_uris))
        print(f"[{domain}] Batch-fetched siblings for {len(siblings_by_parent)} parents.")

    print(f"[{domain}] Expanding via parents & siblings (with LLM pruning)…")

    for seed_uri, seed_label in tqdm(seed_cats.items(), desc=f"{domain} (seed categories)"):
        # --- Parents for this seed (already batch-loaded) ---
        parents_all = parents_by_seed.get(seed_uri, {})
        if not parents_all:
            continue

        # LLM filter parents by name for this seed
        parents = llm_filter_category_dict(
            domain=domain,
            seed_label=seed_label,
            stage="parent",
            categories=parents_all,
        )

        for parent_uri, parent_label in parents.items():
            # --- Siblings for this parent (already batch-loaded) ---
            siblings_all = siblings_by_parent.get(parent_uri, {})
            if not siblings_all:
                continue

            # LLM filter siblings by name
            siblings = llm_filter_category_dict(
                domain=domain,
                seed_label=seed_label,
                stage="sibling",
                categories=siblings_all,
            )
            for sib_uri, sib_label in siblings.items():
                if sib_uri in seed_cats or sib_uri in sibling_cats:
                    continue
                if category_label_is_excluded(sib_label):
                    continue

                # We now trust the LLM + entity-level keyword filter,
                # so we skip the sampling/category_is_relevant step.
                sibling_cats[sib_uri] = sib_label

    print(f"[{domain}] Seed categories: {len(seed_cats)}, kept sibling categories: {len(sibling_cats)}")

    # --- Extract entities from seeds ---
    print(f"[{domain}] Extracting entities from SEED categories…")
    for cat_uri, cat_label in tqdm(seed_cats.items(), desc=f"{domain} (extract seeds)"):
        extract_entities_for_category(
            domain,
            sparql,
            cat_uri,
            cat_label,
            out_file,
            extraction_mode="category_seed",
            comment_keywords=comment_keywords,
            extract_limit=EXTRACT_LIMIT_PER_CATEGORY,
        )

    # --- Extract entities from siblings ---
    print(f"[{domain}] Extracting entities from SIBLING categories…")
    for cat_uri, cat_label in tqdm(sibling_cats.items(), desc=f"{domain} (extract siblings)"):
        extract_entities_for_category(
            domain,
            sparql,
            cat_uri,
            cat_label,
            out_file,
            extraction_mode="category_sibling",
            comment_keywords=comment_keywords,
            extract_limit=EXTRACT_LIMIT_PER_CATEGORY,
        )


# --------------------------------------------------------------------
# Main
# --------------------------------------------------------------------

def load_existing_records(path: Path, exclude_domains: Set[str]) -> List[str]:
    """
    Load JSONL lines from an existing output file, excluding any whose
    domain is slated for regeneration.
    """
    if not path.exists():
        return []

    kept_lines: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                print(f"Skipping malformed JSON line in {path}: {line[:80]}…")
                continue

            domain = obj.get("domain")
            if domain in exclude_domains:
                continue
            kept_lines.append(line.rstrip("\n"))

    return kept_lines


def main():
    parser = argparse.ArgumentParser(description="DBpedia multi-domain extractor")
    parser.add_argument(
        "--add",
        nargs="+",
        help=(
            "Regenerate only the specified domain(s) while retaining all other "
            "domains from the existing output"
        ),
    )
    args = parser.parse_args()

    sparql = make_sparql()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if args.add:
        add_domains = set(args.add)
        unknown_domains = sorted(add_domains - set(DOMAIN_CONFIG))
        if unknown_domains:
            parser.error(
                f"Unknown domain(s): {', '.join(unknown_domains)}. "
                f"Valid options: {', '.join(sorted(DOMAIN_CONFIG))}"
            )

        preserved_lines = load_existing_records(OUT_PATH, exclude_domains=add_domains)
        with OUT_PATH.open("w", encoding="utf-8") as f:
            for line in preserved_lines:
                f.write(line + "\n")

            for domain in add_domains:
                cfg = DOMAIN_CONFIG[domain]
                extract_by_class_for_domain(domain, cfg, sparql, f)
                extract_by_category_with_siblings_for_domain(domain, cfg, sparql, f)
    else:
        with OUT_PATH.open("w", encoding="utf-8") as f:
            for domain, cfg in DOMAIN_CONFIG.items():
                extract_by_class_for_domain(domain, cfg, sparql, f)
                extract_by_category_with_siblings_for_domain(domain, cfg, sparql, f)

    print(f"Done. Wrote results to {OUT_PATH}")


if __name__ == "__main__":
    main()
