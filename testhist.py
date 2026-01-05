import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

# -------------------------
# Config
# -------------------------
DATA_DIR = "generated_transcripts_with_predictions"
FIELD_VALENCE = "response_valence_triggered"
FIELD_WFS = "weighted_future_sentiment"

BINS = 30
ALPHA = 0.45

# -------------------------
# Load data
# -------------------------
values_by_valence = defaultdict(list)

for fname in os.listdir(DATA_DIR):
    if not fname.endswith(".json"):
        continue

    path = os.path.join(DATA_DIR, fname)

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Skipping {fname}: could not load ({e})")
        continue

    transcript = data.get("transcript", [])
    if not isinstance(transcript, list):
        continue

    for entry in transcript:
        if not isinstance(entry, dict):
            continue

        valence = entry.get(FIELD_VALENCE)
        wfs = entry.get(FIELD_WFS)

        if valence is None or wfs is None:
            continue

        try:
            wfs = float(wfs)
        except (TypeError, ValueError):
            continue

        values_by_valence[valence].append(wfs)

# -------------------------
# Plot
# -------------------------
plt.figure(figsize=(10, 6))

all_vals = []
for v in values_by_valence.values():
    all_vals.extend(v)

if not all_vals:
    raise RuntimeError("No valid weighted_future_sentiment values found.")

bins = np.linspace(min(all_vals), max(all_vals), BINS)

for valence, vals in sorted(values_by_valence.items()):
    if not vals:
        continue
    plt.hist(
        vals,
        bins=bins,
        alpha=ALPHA,
        density=True,
        label=f"{valence} (n={len(vals)})"
    )

plt.xlabel("Weighted Future Sentiment")
plt.ylabel("Density")
plt.title("Weighted Future Sentiment by Response Valence")
plt.legend()
plt.tight_layout()
plt.show()
