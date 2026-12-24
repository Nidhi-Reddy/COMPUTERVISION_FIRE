"""Figures for the report (docs/figures/*.png) from results/*.csv."""
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R, O = Path("results"), Path("docs/figures"); O.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, RED = "#2a6fb0", "#e0782b", "#9aa3ad", "#c0392b"

# 1 backbone + ensembles + fusion
fc = pd.read_csv(R / "final_comparison.csv") if (R / "final_comparison.csv").exists() else None
bc = pd.read_csv(R / "backbone_comparison.csv"); ec = pd.read_csv(R / "ensemble_comparison.csv")
rows = [(m, v) for m, v in zip(bc.model, bc.mAP)] + [(m, v) for m, v in zip(ec.model, ec.mAP)]
if fc is not None:
    rows += [(m, v) for m, v in zip(fc.model, fc.mAP) if "YOLO" in m]
rows = sorted(rows, key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1))
cols = [ORANGE if ("avg" in m or "concat" in m or "FUSION" in m) else BLUE for m, _ in rows]
ax.barh([m for m, _ in rows], [v for _, v in rows], color=cols)
for i, (_, v) in enumerate(rows): ax.text(v + 0.001, i, f"{v:.3f}", va="center", fontsize=8)
lo = min(v for _, v in rows); ax.set_xlim(lo - 0.02, 1.0); ax.set_xlabel("Test mAP (mean AP over fire and smoke), D-Fire test, n=4,306")
ax.set_title("Single models (blue) vs ensembles / fusion (orange)"); fig.tight_layout(); fig.savefig(O / "model_comparison.png", dpi=150); plt.close()

# 2 weather robustness
if (R / "weather_robustness.csv").exists():
    w = pd.read_csv(R / "weather_robustness.csv"); conds = list(dict.fromkeys(w.condition))
    fig, ax = plt.subplots(figsize=(8, 3.6)); x = np.arange(len(conds))
    for i, (t, c) in enumerate([("baseline", GREY), ("weather-augmented", BLUE)]):
        v = w[w.training == t].set_index("condition").loc[conds, "mAP"].values
        ax.bar(x + (i - 0.5) * 0.38, v, 0.38, label=t, color=c)
        for xi, vi in zip(x, v): ax.text(xi + (i - 0.5) * 0.38, vi + 0.003, f"{vi:.3f}", ha="center", fontsize=7)
    ax.set_xticks(x, conds); ax.set_ylim(w.mAP.min() - 0.05, 1); ax.set_ylabel("Test mAP"); ax.legend(frameon=False)
    ax.set_title("Weather robustness (synthetic corruptions of real test images)"); fig.tight_layout(); fig.savefig(O / "weather_robustness.png", dpi=150); plt.close()

# 3 video temporal
if (R / "video_temporal_comparison.csv").exists():
    v = pd.read_csv(R / "video_temporal_comparison.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, col, t in zip(axs, ["video_detection_rate", "pre_smoke_false_alarm_rate", "frame_F1"],
                          ["Fires detected, share of 52 sequences (higher better)", "False alarms before smoke (lower better)", "Frame-level F1 (higher better)"]):
        ax.barh(v.method, v[col], color=[GREY if "single" in m else BLUE for m in v.method]); ax.set_title(t, fontsize=9)
        for i, x in enumerate(v[col]): ax.text(x, i, f" {x:.3f}", va="center", fontsize=7)
    for ax in axs[1:]: ax.set_yticklabels([])
    fig.suptitle("Temporal alerting on 58 real wildfire camera test sequences, 52 with smoke (PYRONEAR-2025); all methods capped at 10% val false alarms"); fig.tight_layout(); fig.savefig(O / "video_temporal.png", dpi=150); plt.close()
print("figures:", [p.name for p in O.glob("*.png")])
