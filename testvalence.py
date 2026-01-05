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
# 2. ORDER_MAP and helpers for response_valence_triggered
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

VALENCE_MAP = ORDER_MAP["response_valence_triggered"]


def encode_valence_str(label: str):
    """
    Map response_valence_triggered string
    ('popular','mixed_response','neutral','unpopular') to {0,1,2} or None.
    """
    if label is None:
        return None
    label = label.strip().lower()
    return VALENCE_MAP.get(label)


# --------------------------------------------------------
# 3. Load response_valence_triggered_pred from all merged_eval<n>.json (by content)
# --------------------------------------------------------

def load_valence_pred_from_all_merged_evals(root: Path) -> dict:
    """
    Build dict: content_stripped -> response_valence_pred_numeric (0,1,2)
    from all merged_eval<n>.json files in root.

    Uses response_valence_triggered_pred (numeric) or
    response_valence_triggered_pred_raw (string label).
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
            pred_numeric = e.get("response_valence_triggered_pred")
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
            pred_raw = e.get("response_valence_triggered_pred_raw")
            mapped = encode_valence_str(pred_raw)
            if mapped is not None:
                content_to_pred[key] = mapped
                file_entries += 1

        print(
            f"Loaded {file_entries} response_valence_triggered_pred entries "
            f"from {path.name}."
        )
        total_entries += file_entries

    print(
        f"Total unique content keys with response_valence_triggered_pred: "
        f"{len(content_to_pred)} (from {len(files)} merged_eval files, "
        f"{total_entries} entries processed)."
    )
    return content_to_pred


content_to_pred_valence = load_valence_pred_from_all_merged_evals(ROOT_DIR)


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
        # Ground-truth response_valence_triggered
        val_str = entry.get("response_valence_triggered")
        val_gt = encode_valence_str(val_str)
        if val_gt is None:
            continue

        content = entry.get("content")
        if not content:
            continue
        key = content.strip()

        # LLM model prediction from merged_eval
        val_pred_model = content_to_pred_valence.get(key)
        if val_pred_model is None:
            continue

        # Weighted future sentiment feature
        weighted_future_sentiment = entry.get("weighted_future_sentiment")
        if weighted_future_sentiment is None:
            continue

        rows.append({
            "valence_gt": int(val_gt),
            "valence_pred_model": int(val_pred_model),
            "weighted_future_sentiment": float(weighted_future_sentiment),
        })

df = pd.DataFrame(rows)
print("Loaded rows for regression:", len(df))
print(df.head())

if df.empty:
    raise RuntimeError(
        "No rows available after matching with merged_eval content and sentiment feature."
    )


# --------------------------------------------------------
# 5. MODEL A: LLM-only ordered logit
#    valence_gt ~ valence_pred_model
# --------------------------------------------------------

y = df["valence_gt"]
X_llm = df[["valence_pred_model"]]  # no constant for OrderedModel

model_llm = OrderedModel(y, X_llm, distr="logit")
res_llm = model_llm.fit(method="bfgs", disp=False)

print("\n=== MODEL A SUMMARY (LLM-only: valence_pred_model) ===")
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

gt = df["valence_gt"].values
pr_llm = df["pred_ologit_llm"].values

kappa_llm = cohen_kappa_score(gt, pr_llm)
print("\n=== AGREEMENT (MODEL A: LLM-only) PRED vs GT ===")
print(f"Cohen's κ = {kappa_llm:.4f}")

conf_llm = pd.crosstab(
    df["valence_gt"],
    df["pred_ologit_llm"],
    rownames=["GT"],
    colnames=["OLOGIT_LLM_PRED"],
)
print("\n=== CONFUSION MATRIX (MODEL A: LLM-only) ===")
print(conf_llm)


# --------------------------------------------------------
# 6. MODEL B: Sentiment-only (Base NLP)
#    valence_gt ~ weighted_future_sentiment
# --------------------------------------------------------

X_sent = df[["weighted_future_sentiment"]]

model_sent = OrderedModel(y, X_sent, distr="logit")
res_sent = model_sent.fit(method="bfgs", disp=False)

print("\n=== MODEL B SUMMARY (Sentiment-only, NO valence_pred_model) ===")
print(res_sent.summary())

params_sent = res_sent.params
bse_sent = res_sent.bse
tstats_sent = params_sent / bse_sent

print("\n=== Coefficients & t-stats (MODEL B: Sentiment-only) ===")
for name in params_sent.index:
    print(f"{name:25s}  coef = {params_sent[name]: .4f}   t = {tstats_sent[name]: .3f}")

# Predictions & Cohen's kappa
pred_probs_sent = res_sent.predict(X_sent)  # N x K
pred_class_sent = np.argmax(pred_probs_sent.values, axis=1)
df["pred_ologit_sent"] = pred_class_sent

pr_sent = df["pred_ologit_sent"].values
kappa_sent = cohen_kappa_score(gt, pr_sent)

print("\n=== AGREEMENT (MODEL B: Sentiment-only) PRED vs GT ===")
print(f"Cohen's κ = {kappa_sent:.4f}")

conf_sent = pd.crosstab(
    df["valence_gt"],
    df["pred_ologit_sent"],
    rownames=["GT"],
    colnames=["OLOGIT_SENT_PRED"],
)
print("\n=== CONFUSION MATRIX (MODEL B: Sentiment-only) ===")
print(conf_sent)


# --------------------------------------------------------
# 7. MODEL C: Full hybrid
#    valence_gt ~ valence_pred_model + weighted_future_sentiment
# --------------------------------------------------------

X_full = df[
    [
        "valence_pred_model",
        "weighted_future_sentiment",
    ]
]

model_full = OrderedModel(y, X_full, distr="logit")
res_full = model_full.fit(method="bfgs", disp=False)

print("\n=== MODEL C SUMMARY (Full: LLM + sentiment) ===")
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

print("\n=== AGREEMENT (MODEL C: Full hybrid) PRED vs GT ===")
print(f"Cohen's κ = {kappa_full:.4f}")

conf_full = pd.crosstab(
    df["valence_gt"],
    df["pred_ologit_full"],
    rownames=["GT"],
    colnames=["OLOGIT_FULL_PRED"],
)
print("\n=== CONFUSION MATRIX (MODEL C: Full hybrid) ===")
print(conf_full)


# --------------------------------------------------------
# 8. Raw LLM baseline: valence_pred_model vs GT (no ologit)
# --------------------------------------------------------

val_pred_raw = df["valence_pred_model"].values
kappa_raw = cohen_kappa_score(gt, val_pred_raw)

print("\n=== AGREEMENT: MERGED_EVAL response_valence_triggered_pred (raw LLM) vs GT ===")
print(f"Cohen's κ = {kappa_raw:.4f}")


# --------------------------------------------------------
# 9. Column chart of Cohen's κ: Sentiment vs LLM vs LLM+Sentiment
# --------------------------------------------------------

labels = ["Future sentiment", "LLM prediction", "LLM + sentiment"]
kappa_vals = [kappa_sent, kappa_raw, kappa_full]

fig, ax = plt.subplots()
ax.bar(labels, kappa_vals)
ax.set_ylabel("Cohen's κ with GT response_valence_triggered")
ax.set_title("Response valence models: Cohen's κ comparison")

for i, v in enumerate(kappa_vals):
    ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")

plt.tight_layout()
plt.show()
