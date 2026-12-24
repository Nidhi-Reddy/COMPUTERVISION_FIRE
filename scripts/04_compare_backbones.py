"""E1-E3: compare frozen backbones (logistic-regression probe), then two-model ensembles.

Reads data/features/*.npy from 02_extract_features.py. Thresholds tuned on VAL; metrics on TEST.
Writes results/backbone_comparison.csv, results/ensemble_comparison.csv, results/probe_*.pkl
"""
import warnings; warnings.filterwarnings("ignore")
import sys, json, itertools, pickle
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from firevision.metrics import best_thresholds, evaluate, bootstrap_diff

F, C = Path("data/features"), Path("data/cache")
R = Path("results"); R.mkdir(exist_ok=True)
idx = np.load(F / "train_subset_idx.npy")
Y = {s: pd.read_csv(C / f"{s}.csv")[["fire", "smoke"]].values for s in ["train", "val", "test"]}
Y["train"] = Y["train"][idx]
bbs = [b for b in ["efficientnet_b0", "convnext_tiny", "dinov2_vits14", "resnet50"] if (F / f"{b}_test.npy").exists()]


def fit_probe(Xtr, ytr, Xva, yva):
    best = None
    for Cr in [0.01, 0.05, 0.2, 1.0]:
        ms = [make_pipeline(StandardScaler(), LogisticRegression(C=Cr, max_iter=2000)).fit(Xtr, ytr[:, k]) for k in range(2)]
        pv = np.stack([m.predict_proba(Xva)[:, 1] for m in ms], 1)
        ap = np.mean([average_precision_score(yva[:, k], pv[:, k]) for k in range(2)])
        if best is None or ap > best[0]: best = (ap, Cr, ms)
    return best


rows, P = [], {}
for b in bbs:
    X = {s: np.load(F / f"{b}_{s}.npy") for s in ["train", "val", "test"]}
    apv, Cr, ms = fit_probe(X["train"], Y["train"], X["val"], Y["val"])
    pv = np.stack([m.predict_proba(X["val"])[:, 1] for m in ms], 1)
    pt = np.stack([m.predict_proba(X["test"])[:, 1] for m in ms], 1)
    th = best_thresholds(Y["val"], pv); P[b] = (pv, pt)
    rows.append(dict(model=b, C=Cr, val_mAP=apv, **evaluate(Y["test"], pt, th)))
    pickle.dump(dict(models=ms, th=th), open(R / f"probe_{b}.pkl", "wb"))
    print(b, f"val mAP {apv:.4f}", f"test mAP {rows[-1]['mAP']:.4f}", flush=True)
df = pd.DataFrame(rows).sort_values("val_mAP", ascending=False)
df.to_csv(R / "backbone_comparison.csv", index=False)

# ---- ensembles: late fusion (probability averaging) of every pair + all models; early fusion (feature concat) of top-2
ens = []
for k in [2, len(bbs)]:
    for combo in itertools.combinations(bbs, k):
        pv = np.mean([P[b][0] for b in combo], 0); pt = np.mean([P[b][1] for b in combo], 0)
        th = best_thresholds(Y["val"], pv)
        vm = np.mean([average_precision_score(Y["val"][:, j], pv[:, j]) for j in range(2)])
        ens.append(dict(model="avg(" + "+".join(combo) + ")", val_mAP=vm, **evaluate(Y["test"], pt, th)))
        P["avg(" + "+".join(combo) + ")"] = (pv, pt)
top2 = df.model.tolist()[:2]
X = {s: np.hstack([np.load(F / f"{b}_{s}.npy") for b in top2]) for s in ["train", "val", "test"]}
apv, Cr, ms = fit_probe(X["train"], Y["train"], X["val"], Y["val"])
pv = np.stack([m.predict_proba(X["val"])[:, 1] for m in ms], 1); pt = np.stack([m.predict_proba(X["test"])[:, 1] for m in ms], 1)
ens.append(dict(model="concat(" + "+".join(top2) + ")", val_mAP=apv, **evaluate(Y["test"], pt, best_thresholds(Y["val"], pv))))
P[ens[-1]["model"]] = (pv, pt)
E = pd.DataFrame(ens).sort_values("val_mAP", ascending=False)
best_single, best_ens = df.model.iloc[0], E.model.iloc[0]
d = bootstrap_diff(Y["test"], P[best_ens][1], P[best_single][1])
E.to_csv(R / "ensemble_comparison.csv", index=False)
json.dump(dict(best_single=best_single, best_ensemble=best_ens, test_mAP_diff=d[0], ci95=[d[1], d[2]], p_value=d[3]),
          open(R / "ensemble_vs_single.json", "w"), indent=2)
pd.set_option("display.width", 250)
print(df[["model", "val_mAP", "mAP", "fire_AP", "smoke_AP", "macro_F1", "exact_match_acc", "event_acc", "false_alarm_rate", "miss_rate"]].round(4).to_string(index=False))
print(E[["model", "val_mAP", "mAP", "fire_AP", "smoke_AP", "macro_F1", "exact_match_acc", "event_acc", "false_alarm_rate"]].round(4).to_string(index=False))
print("best ensemble vs best single (test mAP diff, 95% CI, p):", d)
