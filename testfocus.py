#!/usr/bin/env python3
import json
import re
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score  # <-- NEW

# --------------------------------------------------------
# 1. Config / Paths
# --------------------------------------------------------

ROOT_DIR = Path(".")
TRANSCRIPTS_DIR = Path("generated_transcripts")

MERGED_EVAL_RE = re.compile(r"merged_eval(\d+)\.json$")
TRANSCRIPT_RE = re.compile(r"transcript(\d+)revised\.with_sims\.json$")

# --------------------------------------------------------
# 2. ORDER_MAP and helpers (focus string -> 0/1)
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

FOCUS_MAP = ORDER_MAP["focus"]


def encode_focus_str(label: str):
    """
    Map focus string ('on_topic','sidetracked','tangent','callback') to {0,1} or None.
    """
    if label is None:
        return None
    label = label.strip().lower()
    return FOCUS_MAP.get(label)


# --------------------------------------------------------
# 3. Load focus_pred from all merged_eval<n>.json (by content)
# --------------------------------------------------------

def load_focus_pred_from_all_merged_evals(root: Path) -> dict:
    """
    Build dict: content_stripped -> focus_pred_numeric (0/1)
    from all merged_eval<n>.json files in root.

    Uses focus_pred (numeric) or focus_pred_raw (string label).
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
            pred_numeric = e.get("focus_pred")
            if pred_numeric is not None:
                try:
                    val = float(pred_numeric)
                    val = int(round(val))
                    # Focus is 0/1 in this mapping
                    val = max(0, min(1, val))
                    content_to_pred[key] = val
                    file_entries += 1
                    continue
                except Exception:
                    pass

            # Fallback: map from *_pred_raw string
            pred_raw = e.get("focus_pred_raw")
            mapped = encode_focus_str(pred_raw)
            if mapped is not None:
                content_to_pred[key] = mapped
                file_entries += 1

        print(f"Loaded {file_entries} focus_pred entries from {path.name}.")
        total_entries += file_entries

    print(
        f"Total unique content keys with focus_pred: "
        f"{len(content_to_pred)} (from {len(files)} merged_eval files, "
        f"{total_entries} entries processed)."
    )
    return content_to_pred


content_to_pred_focus = load_focus_pred_from_all_merged_evals(ROOT_DIR)


# --------------------------------------------------------
# 4. Load rows from all transcript<n>revised.with_sims.json + join model preds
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
        # Ground-truth focus
        focus_str = entry.get("focus")
        focus_gt = encode_focus_str(focus_str)
        if focus_gt is None:
            continue

        content = entry.get("content")
        if not content:
            continue
        key = content.strip()

        # LLM model prediction from merged_eval
        focus_pred_model = content_to_pred_focus.get(key)
        if focus_pred_model is None:
            continue

        # Features
        focus_score = entry.get("focus_score")
        topic_novelty = entry.get("topic_novelty")
        variety = entry.get("variety")
        uniqueness = entry.get("uniqueness")

        if (
            focus_score is None
            or topic_novelty is None
            or variety is None
            or uniqueness is None
        ):
            continue

        length_chars = len(content)

        rows.append({
            "focus_gt": int(focus_gt),
            "focus_pred_model": int(focus_pred_model),
            "focus_score": float(focus_score),
            "variety": float(variety),
            "uniqueness": float(uniqueness),
            "topic_novelty": float(topic_novelty),
            "length_chars": float(length_chars),
        })

df = pd.DataFrame(rows)
print("Loaded rows for regression:", len(df))
print(df.head())

if df.empty:
    raise RuntimeError(
        "No rows available after matching with merged_eval content and required features."
    )


# --------------------------------------------------------
# 5. MODEL A: LLM-only ordered logit
#    focus_gt ~ focus_pred_model
# --------------------------------------------------------

y = df["focus_gt"]
X_llm = df[["focus_pred_model"]]  # no constant for OrderedModel

model_llm = OrderedModel(y, X_llm, distr="logit")
res_llm = model_llm.fit(method="bfgs", disp=False)

print("\n=== MODEL A SUMMARY (LLM-only: focus_pred_model) ===")
print(res_llm.summary())

params_llm = res_llm.params
bse_llm = res_llm.bse
tstats_llm = params_llm / bse_llm

print("\n=== Coefficients & t-stats (MODEL A: LLM-only) ===")
for name in params_llm.index:
    print(f"{name:25s}  coef = {params_llm[name]: .4f}   t = {tstats_llm[name]: .3f}")

# Predictions & Cohen's kappa
pred_probs_llm = res_llm.predict(X_llm)  # N x K
pred_class_llm = np.argmax(pred_probs_llm.values, axis=1)
df["pred_ologit_llm"] = pred_class_llm

gt = df["focus_gt"].values
pr_llm = df["pred_ologit_llm"].values

kappa_llm = cohen_kappa_score(gt, pr_llm)
print("\n=== AGREEMENT: MODEL A (LLM-only) PRED vs GT ===")
print(f"Cohen's κ = {kappa_llm:.4f}")

conf_llm = pd.crosstab(
    df["focus_gt"],
    df["pred_ologit_llm"],
    rownames=["GT"],
    colnames=["OLOGIT_LLM_PRED"],
)
print("\n=== CONFUSION MATRIX (MODEL A: LLM-only) ===")
print(conf_llm)


# --------------------------------------------------------
# 6. MODEL B: Features-only (no LLM)
#    focus_gt ~ focus_score + variety + uniqueness + topic_novelty + length_chars
# --------------------------------------------------------

X_feats = df[
    [
        "focus_score",
        "variety",
        "uniqueness",
        "topic_novelty",
        "length_chars",
    ]
]

model_feats = OrderedModel(y, X_feats, distr="logit")
res_feats = model_feats.fit(method="bfgs", disp=False)

print("\n=== MODEL B SUMMARY (Features-only, NO focus_pred_model) ===")
print(res_feats.summary())

params_feats = res_feats.params
bse_feats = res_feats.bse
tstats_feats = params_feats / bse_feats

print("\n=== Coefficients & t-stats (MODEL B: Features-only) ===")
for name in params_feats.index:
    print(f"{name:25s}  coef = {params_feats[name]: .4f}   t = {tstats_feats[name]: .3f}")

# Predictions & Cohen's kappa
pred_probs_feats = res_feats.predict(X_feats)  # N x K
pred_class_feats = np.argmax(pred_probs_feats.values, axis=1)
df["pred_ologit_feats"] = pred_class_feats

pr_feats = df["pred_ologit_feats"].values
kappa_feats = cohen_kappa_score(gt, pr_feats)

print("\n=== AGREEMENT: MODEL B (Features-only) PRED vs GT ===")
print(f"Cohen's κ = {kappa_feats:.4f}")

conf_feats = pd.crosstab(
    df["focus_gt"],
    df["pred_ologit_feats"],
    rownames=["GT"],
    colnames=["OLOGIT_FEATS_PRED"],
)
print("\n=== CONFUSION MATRIX (MODEL B: Features-only) ===")
print(conf_feats)


# --------------------------------------------------------
# 7. MODEL C: Full hybrid
#    focus_gt ~ focus_pred_model + focus_score + variety + uniqueness
#               + topic_novelty + length_chars
# --------------------------------------------------------

X_full = df[
    [
        "focus_pred_model",
        "focus_score",
        "variety",
        "uniqueness",
        "topic_novelty",
        "length_chars",
    ]
]

model_full = OrderedModel(y, X_full, distr="logit")
res_full = model_full.fit(method="bfgs", disp=False)

print("\n=== MODEL C SUMMARY (Full: LLM + features) ===")
print(res_full.summary())

params_full = res_full.params
bse_full = res_full.bse
tstats_full = params_full / bse_full

print("\n=== Coefficients & t-stats (MODEL C: Full hybrid) ===")
for name in params_full.index:
    print(f"{name:25s}  coef = {params_full[name]: .4f}   t = {tstats_full[name]: .3f}")

# Predictions & Cohen's kappa
pred_probs_full = res_full.predict(X_full)  # N x K
pred_class_full = np.argmax(pred_probs_full.values, axis=1)
df["pred_ologit_full"] = pred_class_full

pr_full = df["pred_ologit_full"].values
kappa_full = cohen_kappa_score(gt, pr_full)

print("\n=== AGREEMENT: MODEL C (Full hybrid) PRED vs GT ===")
print(f"Cohen's κ = {kappa_full:.4f}")

conf_full = pd.crosstab(
    df["focus_gt"],
    df["pred_ologit_full"],
    rownames=["GT"],
    colnames=["OLOGIT_FULL_PRED"],
)
print("\n=== CONFUSION MATRIX (MODEL C: Full hybrid) ===")
print(conf_full)


# --------------------------------------------------------
# 8. Raw LLM baseline: focus_pred_model vs GT (no ologit)
# --------------------------------------------------------

focus_pred_raw = df["focus_pred_model"].values
kappa_raw = cohen_kappa_score(gt, focus_pred_raw)

print("\n=== AGREEMENT: MERGED_EVAL focus_pred (raw LLM) vs GT ===")
print(f"Cohen's κ = {kappa_raw:.4f}")


# --------------------------------------------------------
# 9. Column chart of Cohen's κ: Base NLP vs LLM vs LLM+NLP
# --------------------------------------------------------

labels = ["Base NLP", "LLM prediction", "LLM + NLP"]
kappa_vals = [kappa_feats, kappa_raw, kappa_full]

fig, ax = plt.subplots()
ax.bar(labels, kappa_vals)
ax.set_ylabel("Cohen's κ with GT focus")
ax.set_title("Focus models: Cohen's κ comparison")

for i, v in enumerate(kappa_vals):
    ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")

plt.tight_layout()
plt.show()
