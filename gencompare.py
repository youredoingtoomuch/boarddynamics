#!/usr/bin/env python3
import json, sys
from pathlib import Path
from typing import List, Dict, Any, Tuple
import math

# --- Config / CLI ---
TRANSCRIPT_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("generated_transcripts")
PRED_PATH       = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("analysis_predictions.json")
OUT_PATH        = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("merged_eval.json")

# --- Helpers ---
def latest_json_in_dir(path: Path) -> Path:
    if path.is_file():
        return path
    cands = sorted(path.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No JSON files in {path}")
    return cands[0]

def pearson(x: List[float], y: List[float]) -> float:
    n = len(x)
    if n == 0:
        return float("nan")
    mean_x = sum(x)/n
    mean_y = sum(y)/n
    num = sum((a-mean_x)*(b-mean_y) for a,b in zip(x,y))
    denx = math.sqrt(sum((a-mean_x)**2 for a in x))
    deny = math.sqrt(sum((b-mean_y)**2 for b in y))
    return num/(denx*deny) if denx>0 and deny>0 else float("nan")

# --- Load files ---
transcript_file = latest_json_in_dir(TRANSCRIPT_PATH)
with open(transcript_file, "r", encoding="utf-8") as f:
    tdata = json.load(f)

with open(PRED_PATH, "r", encoding="utf-8") as f:
    pdata = json.load(f)

gt_entries: List[Dict[str, Any]] = tdata["transcript"]
preds: Dict[str, Dict[str, Any]] = pdata["predictions"]

# measures to evaluate (numerical)
NUM_FIELDS = ["redundancy", "focus", "importance", "expertise", "triggered_sentiment"]

# --- Merge per index ---
merged: List[Dict[str, Any]] = []
for idx, row in enumerate(gt_entries):
    m = {
        "idx": idx,
        "speaker": row.get("speaker"),
        "content": row.get("content"),
        # numerical GT vs Pred
        "redundancy_gt": row.get("redundancy"),
        "redundancy_pred": preds.get("redundancy", {}).get(str(idx)) or preds.get("redundancy", {}).get(idx),
        "focus_gt": row.get("focus"),
        "focus_pred": preds.get("focus", {}).get(str(idx)) or preds.get("focus", {}).get(idx),
        "importance_gt": row.get("importance"),
        "importance_pred": preds.get("importance", {}).get(str(idx)) or preds.get("importance", {}).get(idx),
        "expertise_gt": row.get("expertise"),
        "expertise_pred": preds.get("expertise", {}).get(str(idx)) or preds.get("expertise", {}).get(idx),
        "triggered_sentiment_gt": row.get("triggered_sentiment"),
        "triggered_sentiment_pred": preds.get("triggered_sentiment", {}).get(str(idx)) or preds.get("triggered_sentiment", {}).get(idx),
        # categorical GT vs Pred
        "agenda_gt": row.get("agenda"),
        "agenda_pred": preds.get("agenda", {}).get(str(idx)) or preds.get("agenda", {}).get(idx),
        "topics_discussed_gt": row.get("topics_discussed"),
        "topics_discussed_pred": preds.get("topics_discussed", {}).get(str(idx)) or preds.get("topics_discussed", {}).get(idx),
    }
    merged.append(m)

# --- Correlations (numerical only) ---
corrs = {}
for f in NUM_FIELDS:
    xs, ys = [], []
    for r in merged:
        gt = r.get(f + "_gt")
        pr = r.get(f + "_pred")
        if isinstance(gt, (int, float)) and isinstance(pr, (int, float)):
            # NOTE: predictions were produced on 0..5 (or -5..5 for trig_sen) and already rescaled in eval pipeline.
            # Here we assume predictions are in the SAME units as ground truth (0..1 or -1..1). If not, rescale here.
            xs.append(float(gt))
            ys.append(float(pr) / 5.0 if f != "triggered_sentiment" else float(pr) / 5.0)  # adjust if your preds are 0..5/ -5..5
    corrs[f] = pearson(xs, ys)

# --- Write output ---
out = {
    "source_transcript": str(transcript_file),
    "source_predictions": str(PRED_PATH),
    "metrics": {
        "pearson_correlations": corrs
    },
    "entries": merged
}
with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

print(f"Wrote {OUT_PATH}")
print("Pearson correlations:")
for k, v in corrs.items():
    print(f"  {k:22s}: {v:.3f}")
