"""Compare fine-tuned models (scripts/08, GPU) with the deployed frozen-feature concat ensemble on the SAME D-Fire test
split, with a paired bootstrap. Reads results/finetuned_*_test_probs.npy; prints nothing it did not compute."""
import sys, json, glob, pickle
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from firevision.metrics import evaluate, best_thresholds, bootstrap_diff

y = pd.read_csv("data/cache/test.csv")[["fire", "smoke"]].values; yv = pd.read_csv("data/cache/val.csv")[["fire", "smoke"]].values
pk = pickle.load(open("models/probe_concat.pkl", "rb"))["models"]
F = lambda s: np.hstack([np.load(f"data/features/{b}_{s}.npy") for b in ("convnext_tiny", "dinov2_vits14")])
base = {s: np.stack([p.predict_proba(F(s))[:, 1] for p in pk], 1) for s in ("val", "test")}
rows = [dict(model="frozen concat (deployed)", **evaluate(y, base["test"], best_thresholds(yv, base["val"])))]
sig = {}
for f in sorted(glob.glob("results/finetuned_*_test_probs.npy")):
    name = Path(f).name.replace("_test_probs.npy", ""); pt = np.load(f); pv = np.load(f.replace("_test_", "_val_"))
    rows.append(dict(model=name, **evaluate(y, pt, best_thresholds(yv, pv))))
    sig[name] = dict(zip(["mAP_diff", "lo95", "hi95", "p_not_better"], bootstrap_diff(y, pt, base["test"])))
if len(rows) == 1:
    print("No fine-tuned results yet: run scripts/gpu_train_all.sh first.")
df = pd.DataFrame(rows); df.to_csv("results/finetuned_comparison.csv", index=False); print(df.round(4).to_string(index=False))
json.dump(sig, open("results/finetuned_significance.json", "w"), indent=2); print(json.dumps(sig, indent=1))
