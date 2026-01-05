#!/usr/bin/env python3
import json
import re
import pickle
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel
import matplotlib.pyplot as plt

# --------------------------------------------------------
# 1. Config / Paths
# --------------------------------------------------------

ROOT_DIR = Path(".")
TRANSCRIPTS_DIR = Path("generated_transcripts")
DBPEDIA_INDEX_PATH = Path("dbpedia_terms_index.pkl")  # <-- use the index, not raw JSONL

MERGED_EVAL_RE = re.compile(r"merged_eval(\d+)\.json$")
TRANSCRIPT_RE = re.compile(r"transcript(\d+)revised\.with_sims\.json$")

# --------------------------------------------------------
# 2. ORDER_MAP and helpers for expertise
# --------------------------------------------------------

ORDER_MAP: Dict[str, Dict[str, int]] = {
    "redundancy": {
        "topic_novel": 2,
        "perspective_novel": 2,
        "incremental": 1,
        "redundant": 0,
    },
    "focus": {
        "on_topic": 1,
        "sidetracked": 0,
        "tangent": 0,
        "callback": 0,
    },
    "importance": {"ignored": 0, "medium": 1, "high": 2},
    "expertise": {
        "mistake": 0,
        "vague": 0,
        "reasonable": 1,
        "incisive": 2,
        "domain_expert": 2,
    },
    "response_valence_triggered": {
        "popular": 2,
        "mixed_response": 1,
        "neutral": 1,
        "unpopular": 0,
    },
}

EXPERTISE_MAP = ORDER_MAP["expertise"]


def encode_expertise_str(label: str):
    """
    Map expertise string ('mistake','vague','reasonable','incisive','domain_expert')
    to {0,1,2} or None.
    """
    if label is None:
        return None
    label = label.strip().lower()
    return EXPERTISE_MAP.get(label)


# --------------------------------------------------------
# 3. Load finance-domain index and define DBpedia proportion
# --------------------------------------------------------

def load_dbpedia_finance_index(path: Path) -> Tuple[Any, list]:
    """
    Load the precomputed DBpedia index pickle and return:
        (automaton, metadata_list)
    for the 'finance' domain.

    The index is expected to have the structure:
        {
          <domain>: {
            "automaton": ahocorasick.Automaton,
            "metadata": [
                {
                    "label":      <original label>,
                    "uri":        <uri>,
                    "record":     <full original JSONL record>,
                    "norm_label": <normalized label used in automaton>
                },
                ...
            ]
          },
          ...
        }
    """
    if not path.exists():
        raise RuntimeError(f"DBpedia index file not found: {path}")

    with path.open("rb") as f:
        index = pickle.load(f)

    if "finance" not in index:
        raise RuntimeError(
            f"'finance' domain not found in DBpedia index. "
            f"Domains present: {', '.join(sorted(index.keys()))}"
        )

    domain_entry = index["finance"]
    automaton = domain_entry["automaton"]
    metadata = domain_entry["metadata"]

    if not metadata:
        print("Warning: finance-domain index has empty metadata.")

    print(f"Loaded DBpedia finance index from {path} with {len(metadata)} terms.")
    return automaton, metadata


FINANCE_AUTOMATON, FINANCE_METADATA = load_dbpedia_finance_index(DBPEDIA_INDEX_PATH)


def normalize_text_for_index(text: str) -> str:
    """
    Normalize passage text in a way compatible with the index's normalized labels:

    - lowercase
    - replace underscores with spaces
    - collapse multiple whitespace to a single space
    """
    s = text.lower().replace("_", " ")
    s = " ".join(s.split())
    return s


def dbpedia_word_proportion(text: str) -> float:
    """
    Compute the proportion of word tokens in `text` that are covered by any
    finance-domain DBpedia label, using the precomputed Aho–Corasick index.

    Approximate method:
    - Normalize `text` (lowercase, collapse spaces).
    - Use the index's automaton to find matches of normalized labels.
    - For each match, count how many word tokens the label spans (via \w+).
    - Sum, cap at total word count.
    """
    if not text:
        return 0.0

    # Tokenization for denominator uses the original lowercased text
    content_lower = text.lower()
    tokens = re.findall(r"\w+", content_lower)
    if not tokens:
        return 0.0

    total_tokens = len(tokens)

    # For matching, we work in a normalized space consistent with norm_label
    norm_text = normalize_text_for_index(text)

    covered_tokens = 0

    # Iterate over matches from the finance automaton
    # Each value is an index into FINANCE_METADATA
    for end_idx, meta_idx in FINANCE_AUTOMATON.iter(norm_text):
        rec = FINANCE_METADATA[meta_idx]
        norm_label = rec.get("norm_label") or ""
        if not norm_label:
            continue

        # We want word-boundary-like matching, since Aho–Corasick itself
        # just matches substrings. Check boundaries manually.
        label_len = len(norm_label)
        start_idx = end_idx - label_len + 1

        # Character before and after the match (in normalized text)
        char_before = norm_text[start_idx - 1] if start_idx > 0 else " "
        char_after = norm_text[end_idx + 1] if end_idx + 1 < len(norm_text) else " "

        # Treat word chars via \w
        if re.match(r"\w", char_before):
            # not a left word boundary
            continue
        if re.match(r"\w", char_after):
            # not a right word boundary
            continue

        # Count word tokens spanned by this label
        label_tokens = re.findall(r"\w+", norm_label)
        if not label_tokens:
            continue
        covered_tokens += len(label_tokens)

    # Don't let coverage exceed total word count
    covered_tokens = min(covered_tokens, total_tokens)

    return covered_tokens / total_tokens


# --------------------------------------------------------
# 4. Load expertise_pred from all merged_eval<n>.json (by content)
# --------------------------------------------------------

def load_expertise_pred_from_all_merged_evals(root: Path) -> dict:
    """
    Build dict: content_stripped -> expertise_pred_numeric (0,1,2)
    from all merged_eval<n>.json files in root.

    Uses expertise_pred (numeric) or expertise_pred_raw (string label).
    """
    content_to_pred = {}
    files = sorted(
        p for p in root.glob("merged_eval*.json")
        if MERGED_EVAL_RE.fullmatch(p.name)
    )

    if not files:
        raise RuntimeError("No merged_eval<n>.json files found in root directory.")

    total_entries = 0
    for path in files:
        merged = json.loads(path.read_text(encoding="utf-8"))
        file_entries = 0

        for e in merged.get("entries", []):
            content = e.get("content")
            if not content:
                continue

            key = content.strip()

            # Prefer numeric field if present
            pred_numeric = e.get("expertise_pred")
            if pred_numeric is not None:
                try:
                    val = float(pred_numeric)
                    val = int(round(val))
                    val = max(0, min(2, val))
                    content_to_pred[key] = val
                    file_entries += 1
                    continue
                except Exception:
                    pass

            # Fallback: map from *_pred_raw string
            pred_raw = e.get("expertise_pred_raw")
            mapped = encode_expertise_str(pred_raw)
            if mapped is not None:
                content_to_pred[key] = mapped
                file_entries += 1

        print(f"Loaded {file_entries} expertise_pred entries from {path.name}.")
        total_entries += file_entries

    print(
        f"Total unique content keys with expertise_pred: "
        f"{len(content_to_pred)} (from {len(files)} merged_eval files, "
        f"{total_entries} entries processed)."
    )
    return content_to_pred


content_to_pred_expertise = load_expertise_pred_from_all_merged_evals(ROOT_DIR)


# --------------------------------------------------------
# 5. Load rows from all transcript<n>revised.with_sims.json + join model preds
# --------------------------------------------------------

rows = []

transcript_files = sorted(
    p for p in TRANSCRIPTS_DIR.glob("transcript*revised.with_sims.json")
    if TRANSCRIPT_RE.fullmatch(p.name)
)

if not transcript_files:
    raise RuntimeError(
        f"No transcript<n>revised.with_sims.json files found in {TRANSCRIPTS_DIR}."
    )

print("Using transcript files:")
for f in transcript_files:
    print("  -", f)

for f in transcript_files:
    obj = json.loads(f.read_text(encoding="utf-8"))

    for entry in obj.get("transcript", []):
        # Ground-truth expertise
        exp_str = entry.get("expertise")
        exp_gt = encode_expertise_str(exp_str)
        if exp_gt is None:
            continue

        content = entry.get("content")
        if not content:
            continue
        key = content.strip()

        # LLM model prediction from merged_eval
        exp_pred_model = content_to_pred_expertise.get(key)
        if exp_pred_model is None:
            continue

        # DBpedia word proportion feature (using index)
        word_prop = dbpedia_word_proportion(content)

        rows.append({
            "expertise_gt": int(exp_gt),
            "expertise_pred_model": int(exp_pred_model),
            "dbpedia_word_prop": float(word_prop),
        })

df = pd.DataFrame(rows)
print("Loaded rows for regression:", len(df))
print(df.head())

if df.empty:
    raise RuntimeError(
        "No rows available after matching with merged_eval content and DBpedia features."
    )


# --------------------------------------------------------
# 6. MODEL A: LLM-only ordered logit
#    expertise_gt ~ expertise_pred_model
# --------------------------------------------------------

y = df["expertise_gt"]
X_llm = df[["expertise_pred_model"]]  # no constant for OrderedModel

model_llm = OrderedModel(y, X_llm, distr="logit")
res_llm = model_llm.fit(method="bfgs", disp=False)

print("\n=== MODEL A SUMMARY (LLM-only: expertise_pred_model) ===")
print(res_llm.summary())

params_llm = res_llm.params
bse_llm = res_llm.bse
tstats_llm = params_llm / bse_llm

print("\n=== Coefficients & t-stats (MODEL A: LLM-only) ===")
for name in params_llm.index:
    print(f"{name:25s}  coef = {params_llm[name]: .4f}   t = {tstats_llm[name]: .3f}")

# Predictions & kappa
pred_probs_llm = res_llm.predict(X_llm)  # N x K
pred_class_llm = np.argmax(pred_probs_llm.values, axis=1)
df["pred_ologit_llm"] = pred_class_llm

gt = df["expertise_gt"].values
pr_llm = df["pred_ologit_llm"].values

kappa_llm = cohen_kappa_score(gt, pr_llm)

print("\n=== AGREEMENT: MODEL A (LLM-only) PRED vs GT ===")
print(f"Cohen's kappa = {kappa_llm:.4f}")

conf_llm = pd.crosstab(
    df["expertise_gt"],
    df["pred_ologit_llm"],
    rownames=["GT"],
    colnames=["OLOGIT_LLM_PRED"],
)
print("\n=== CONFUSION MATRIX (MODEL A: LLM-only) ===")
print(conf_llm)


# --------------------------------------------------------
# 7. MODEL B: Words-only (no LLM)
#    expertise_gt ~ dbpedia_word_prop
# --------------------------------------------------------

X_words = df[["dbpedia_word_prop"]]

model_words = OrderedModel(y, X_words, distr="logit")
res_words = model_words.fit(method="bfgs", disp=False)

print("\n=== MODEL B SUMMARY (Words-only, NO expertise_pred_model) ===")
print(res_words.summary())

params_words = res_words.params
bse_words = res_words.bse
tstats_words = params_words / bse_words

print("\n=== Coefficients & t-stats (MODEL B: Words-only) ===")
for name in params_words.index:
    print(f"{name:25s}  coef = {params_words[name]: .4f}   t = {tstats_words[name]: .3f}")

# Predictions & kappa
pred_probs_words = res_words.predict(X_words)  # N x K
pred_class_words = np.argmax(pred_probs_words.values, axis=1)
df["pred_ologit_words"] = pred_class_words

pr_words = df["pred_ologit_words"].values

kappa_words = cohen_kappa_score(gt, pr_words)

print("\n=== AGREEMENT: MODEL B (Words-only) PRED vs GT ===")
print(f"Cohen's kappa = {kappa_words:.4f}")

conf_words = pd.crosstab(
    df["expertise_gt"],
    df["pred_ologit_words"],
    rownames=["GT"],
    colnames=["OLOGIT_WORDS_PRED"],
)
print("\n=== CONFUSION MATRIX (MODEL B: Words-only) ===")
print(conf_words)


# --------------------------------------------------------
# 8. MODEL C: Full hybrid
#    expertise_gt ~ expertise_pred_model + dbpedia_word_prop
# --------------------------------------------------------

X_full = df[
    [
        "expertise_pred_model",
        "dbpedia_word_prop",
    ]
]

model_full = OrderedModel(y, X_full, distr="logit")
res_full = model_full.fit(method="bfgs", disp=False)

print("\n=== MODEL C SUMMARY (Full: LLM + words) ===")
print(res_full.summary())

params_full = res_full.params
bse_full = res_full.bse
tstats_full = params_full / bse_full

print("\n=== Coefficients & t-stats (MODEL C: Full hybrid) ===")
for name in params_full.index:
    print(f"{name:25s}  coef = {params_full[name]: .4f}   t = {tstats_full[name]: .3f}")

# Predictions & kappa
pred_probs_full = res_full.predict(X_full)  # N x K
pred_class_full = np.argmax(pred_probs_full.values, axis=1)
df["pred_ologit_full"] = pred_class_full

pr_full = df["pred_ologit_full"].values

kappa_full = cohen_kappa_score(gt, pr_full)

print("\n=== AGREEMENT: MODEL C (Full hybrid) PRED vs GT ===")
print(f"Cohen's kappa = {kappa_full:.4f}")

conf_full = pd.crosstab(
    df["expertise_gt"],
    df["pred_ologit_full"],
    rownames=["GT"],
    colnames=["OLOGIT_FULL_PRED"],
)
print("\n=== CONFUSION MATRIX (MODEL C: Full hybrid) ===")
print(conf_full)


# --------------------------------------------------------
# 9. Raw LLM baseline: expertise_pred_model vs GT (no ologit)
# --------------------------------------------------------

exp_pred_raw = df["expertise_pred_model"].values
kappa_raw = cohen_kappa_score(gt, exp_pred_raw)

print("\n=== AGREEMENT: MERGED_EVAL expertise_pred (raw LLM) vs GT ===")
print(f"Cohen's kappa = {kappa_raw:.4f}")


# --------------------------------------------------------
# 10. Column chart of Cohen's kappa: Words vs LLM vs LLM+Words
# --------------------------------------------------------

labels = ["Words only", "LLM prediction", "LLM + words"]
kappa_vals = [kappa_words, kappa_raw, kappa_full]

fig, ax = plt.subplots()
ax.bar(labels, kappa_vals)
ax.set_ylabel("Cohen's kappa with GT expertise")
ax.set_title("Expertise models: agreement comparison (Cohen's kappa)")

for i, v in enumerate(kappa_vals):
    ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")

plt.tight_layout()
plt.show()
