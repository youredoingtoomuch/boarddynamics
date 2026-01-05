#!/usr/bin/env python3
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel
import matplotlib.pyplot as plt  # <-- added

# --------------------------------------------------------
# 1. Config / Paths
# --------------------------------------------------------

ROOT_DIR = Path(".")
TRANSCRIPTS_DIR = Path("generated_transcripts")

MERGED_EVAL_RE = re.compile(r"merged_eval(\d+)\.json$")
TRANSCRIPT_RE = re.compile(r"transcript(\d+)revised\.with_sims\.json$")

# --------------------------------------------------------
# 2. Label mapping for importance (string -> 0/1/2)
# --------------------------------------------------------

IMPORTANCE_MAP = {
    "ignored": 0,
    "low": 0,          # if 'low' ever appears, treat as 0
    "medium": 1,
    "high": 2,
}


def encode_importance_str(label):
    """Map string label ('ignored','medium','high',...) to {0,1,2} or None."""
    if label is None:
        return None
    label = label.strip().lower()
    return IMPORTANCE_MAP.get(label)


# --------------------------------------------------------
# 3. Load pred importance from all merged_eval<n>.json (by content)
# --------------------------------------------------------

def load_pred_from_all_merged_evals(root: Path) -> dict:
    """
    Build dict: content_stripped -> importance_pred_numeric (0,1,2)
    from all merged_eval<n>.json files in root.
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
            pred_numeric = e.get("importance_pred")
            if pred_numeric is not None:
                try:
                    val = float(pred_numeric)
                    # round and clip just in case
                    val = int(round(val))
                    val = max(0, min(2, val))
                    content_to_pred[key] = val
                    file_entries += 1
                    continue
                except Exception:
                    pass

            # Fallback: map from *_pred_raw string
            pred_raw = e.get("importance_pred_raw")
            mapped = encode_importance_str(pred_raw)
            if mapped is not None:
                content_to_pred[key] = mapped
                file_entries += 1

        print(f"Loaded {file_entries} importance_pred entries from {path.name}.")
        total_entries += file_entries

    print(
        f"Total unique content keys with importance_pred: "
        f"{len(content_to_pred)} (from {len(files)} merged_eval files, "
        f"{total_entries} entries processed)."
    )
    return content_to_pred


content_to_pred_importance = load_pred_from_all_merged_evals(ROOT_DIR)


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
        imp_str = entry.get("importance")
        imp_gt = encode_importance_str(imp_str)
        if imp_gt is None:
            continue

        influence = entry.get("influence")
        if influence is None:
            continue

        future_mentions = entry.get("future_name_mentions", 0)

        content = entry.get("content")
        if not content:
            continue

        key = content.strip()
        imp_pred_model = content_to_pred_importance.get(key)

        # Require we have a model prediction for this content
        if imp_pred_model is None:
            continue

        rows.append({
            "importance_gt": imp_gt,
            "influence": float(influence),
            "future_name_mentions": float(future_mentions) ** 0.3,
            "importance_pred_model": int(imp_pred_model),
        })

df = pd.DataFrame(rows)
print("Loaded rows for regression:", len(df))
print(df.head())

if df.empty:
    raise RuntimeError("No rows available after matching with merged_eval content.")


# --------------------------------------------------------
# 5. Fit Ordered Logistic Regression: FULL MODEL
#    importance_gt ~ influence + future_name_mentions + importance_pred_model
# --------------------------------------------------------

y = df["importance_gt"]
X_full = df[["influence", "future_name_mentions", "importance_pred_model"]]  # no constant for OrderedModel

model_full = OrderedModel(y, X_full, distr="logit")
res_full = model_full.fit(method="bfgs", disp=False)

print("\n=== MODEL SUMMARY (FULL: includes importance_pred_model) ===")
print(res_full.summary())

# Extract t-stats
params_full = res_full.params
bse_full = res_full.bse
tstats_full = params_full / bse_full

print("\n=== Coefficients & t-stats (FULL MODEL) ===")
for name in params_full.index:
    print(f"{name:25s}  coef = {params_full[name]: .4f}   t = {tstats_full[name]: .3f}")


# --------------------------------------------------------
# 6. Predict classes from FULL model & correlate with GT
# --------------------------------------------------------

pred_probs_full = res_full.predict(X_full)  # N x 3 matrix of probabilities
pred_class_full = np.argmax(pred_probs_full.values, axis=1)

df["pred_ologit_full"] = pred_class_full

gt = df["importance_gt"].values
pr_full = df["pred_ologit_full"].values

pearson_r, pearson_p = pearsonr(gt, pr_full)
spearman_r, spearman_p = spearmanr(gt, pr_full)

print("\n=== CORRELATIONS: OLOGIT FULL PRED vs GT ===")
print(f"Pearson r  = {pearson_r:.4f}   (p = {pearson_p:.4g})")
print(f"Spearman ρ = {spearman_r:.4f} (p = {spearman_p:.4g})")

# Confusion matrix (full model)
conf_full = pd.crosstab(
    df["importance_gt"],
    df["pred_ologit_full"],
    rownames=["GT"],
    colnames=["OLOGIT_FULL_PRED"],
)
print("\n=== CONFUSION MATRIX (OLOGIT FULL MODEL) ===")
print(conf_full)


# --------------------------------------------------------
# 7. Fit Ordered Logistic Regression: BASE MODEL (no importance_pred_model)
#    importance_gt ~ influence + future_name_mentions
# --------------------------------------------------------

X_base = df[["influence", "future_name_mentions"]]

model_base = OrderedModel(y, X_base, distr="logit")
res_base = model_base.fit(method="bfgs", disp=False)

print("\n=== MODEL SUMMARY (BASE: influence + future_name_mentions ONLY) ===")
print(res_base.summary())

params_base = res_base.params
bse_base = res_base.bse
tstats_base = params_base / bse_base

print("\n=== Coefficients & t-stats (BASE MODEL) ===")
for name in params_base.index:
    print(f"{name:25s}  coef = {params_base[name]: .4f}   t = {tstats_base[name]: .3f}")


# --------------------------------------------------------
# 8. Predict classes from BASE model & correlate with GT
# --------------------------------------------------------

pred_probs_base = res_base.predict(X_base)  # N x 3
pred_class_base = np.argmax(pred_probs_base.values, axis=1)

df["pred_ologit_nollm"] = pred_class_base

pr_base = df["pred_ologit_nollm"].values

pearson_r_b, pearson_p_b = pearsonr(gt, pr_base)
spearman_r_b, spearman_p_b = spearmanr(gt, pr_base)

print("\n=== CORRELATIONS: OLOGIT BASE (NO LLM) PRED vs GT ===")
print(f"Pearson r  = {pearson_r_b:.4f}   (p = {pearson_p_b:.4g})")
print(f"Spearman ρ = {spearman_r_b:.4f} (p = {spearman_p_b:.4g})")

conf_base = pd.crosstab(
    df["importance_gt"],
    df["pred_ologit_nollm"],
    rownames=["GT"],
    colnames=["OLOGIT_BASE_PRED"],
)
print("\n=== CONFUSION MATRIX (OLOGIT BASE MODEL, NO importance_pred_model) ===")
print(conf_base)


# --------------------------------------------------------
# 9. Also show correlation of merged_eval model preds vs GT (LLM-only baseline)
# --------------------------------------------------------

imp_pred_model = df["importance_pred_model"].values
pearson_r2, pearson_p2 = pearsonr(gt, imp_pred_model)
spearman_r2, spearman_p2 = spearmanr(gt, imp_pred_model)

print("\n=== CORRELATIONS: MERGED_EVAL importance_pred (LLM) vs GT ===")
print(f"Pearson r  = {pearson_r2:.4f}   (p = {pearson_p2:.4g})")
print(f"Spearman ρ = {spearman_r2:.4f} (p = {spearman_p2:.4g})")


# --------------------------------------------------------
# 10. Column chart of Pearson r: Base NLP vs LLM vs LLM+NLP
# --------------------------------------------------------

labels = ["Base NLP", "LLM prediction", "LLM + NLP"]
pearson_vals = [pearson_r_b, pearson_r2, pearson_r]

fig, ax = plt.subplots()
ax.bar(labels, pearson_vals)
ax.set_ylabel("Pearson r with GT importance")
ax.set_title("Importance models: Pearson correlation comparison")

# Optional: annotate bars with r values
for i, v in enumerate(pearson_vals):
    ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")

plt.tight_layout()
plt.show()
