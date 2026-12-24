"""E11: integrate the best classifier ensemble with the YOLO detector (image-level fusion) and
build models/deploy.json for the app.

Detector image score per class = max box confidence (0 if no box). Fusion = weighted mean of
classifier-ensemble probability and detector score; the weight w is chosen on VAL, reported on TEST.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, json, pickle, shutil
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from firevision.metrics import best_thresholds, evaluate, bootstrap_diff

R, C, F, M = Path("results"), Path("data/cache"), Path("data/features"), Path("models")
Y = {s: pd.read_csv(C / f"{s}.csv")[["fire", "smoke"]].values for s in ["val", "test"]}
bc = pd.read_csv(R / "backbone_comparison.csv"); ens = pd.read_csv(R / "ensemble_comparison.csv")
best_single = bc.model.iloc[0]
best_ens = ens.model.iloc[0]
members = best_ens[best_ens.index("(") + 1:-1].split("+")
mode = "avg" if best_ens.startswith("avg") else "concat"


def probe_probs(b, split):
    ms = pickle.load(open(R / f"probe_{b}.pkl", "rb"))["models"]
    X = np.load(F / f"{b}_{split}.npy")
    return np.stack([m.predict_proba(X)[:, 1] for m in ms], 1)


if mode == "concat":   # early fusion: one logistic-regression head on concatenated features (refit, C chosen on VAL)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    idx = np.load(F / "train_subset_idx.npy"); ytr = pd.read_csv(C / "train.csv")[["fire", "smoke"]].values[idx]
    Xc = {s: np.hstack([np.load(F / f"{b}_{s}.npy") for b in members]) for s in ["train", "val", "test"]}
    best = None
    for Cr in [0.01, 0.05, 0.2, 1.0]:
        ms = [make_pipeline(StandardScaler(), LogisticRegression(C=Cr, max_iter=3000)).fit(Xc["train"], ytr[:, k]) for k in range(2)]
        pv = np.stack([m.predict_proba(Xc["val"])[:, 1] for m in ms], 1)
        ap = np.mean([average_precision_score(Y["val"][:, k], pv[:, k]) for k in range(2)])
        if best is None or ap > best[0]: best = (ap, ms)
    pickle.dump(dict(models=best[1], backbones=members), open(M / "probe_concat.pkl", "wb"))
    P = {s: np.stack([m.predict_proba(Xc[s])[:, 1] for m in best[1]], 1) for s in ["val", "test"]}
else:
    P = {s: np.mean([probe_probs(b, s) for b in members], 0) for s in ["val", "test"]}
Ps = {s: probe_probs(best_single, s) for s in ["val", "test"]}


def det_scores(split):
    from ultralytics import YOLO
    det = YOLO("models/yolo_fire_smoke.pt"); paths = pd.read_csv(C / f"{split}.csv").path.tolist(); out = np.zeros((len(paths), 2))
    for i in range(0, len(paths), 32):
        for j, r in enumerate(det.predict(paths[i:i + 32], imgsz=416, conf=0.01, verbose=False)):
            for c, s in zip(r.boxes.cls.numpy().astype(int), r.boxes.conf.numpy()):
                k = 0 if r.names[c] == "fire" else 1; out[i + j, k] = max(out[i + j, k], s)
    return out


rows = []
def add(name, pv, pt):
    th = best_thresholds(Y["val"], pv); rows.append(dict(model=name, **evaluate(Y["test"], pt, th))); return th

add(f"best single backbone ({best_single}, frozen+LR)", Ps["val"], Ps["test"])
th_ens = add(f"classifier ensemble {best_ens}", P["val"], P["test"])
if mode == "concat":
    deploy = dict(members=[dict(name="+".join(members), type="concat", backbones=members, probe="models/probe_concat.pkl")],
                  thresholds=th_ens.tolist(), ensemble=best_ens)
else:
    deploy = dict(members=[dict(name=b, type="probe", backbone=b, probe=f"models/probe_{b}.pkl") for b in members],
                  thresholds=th_ens.tolist(), ensemble=best_ens)
    for b in members: shutil.copy(R / f"probe_{b}.pkl", M / f"probe_{b}.pkl")
fusion = None
if Path("models/yolo_fire_smoke.pt").exists():
    D = {s: det_scores(s) for s in ["val", "test"]}; np.save(R / "det_scores_test.npy", D["test"])
    add("YOLO11n detector alone (max box conf)", D["val"], D["test"])
    best = None
    for w in np.linspace(0, 1, 11):
        pv = (1 - w) * P["val"] + w * D["val"]
        ap = np.mean([average_precision_score(Y["val"][:, k], pv[:, k]) for k in range(2)])
        if best is None or ap > best[0]: best = (ap, w)
    w = best[1]; pv, pt = (1 - w) * P["val"] + w * D["val"], (1 - w) * P["test"] + w * D["test"]
    th_f = add(f"FUSION: ensemble + YOLO (w_det={w:.1f})", pv, pt)
    d = bootstrap_diff(Y["test"], pt, P["test"])
    fusion = dict(w_det=w, diff_vs_ensemble=d)
    deploy.update(detector="models/yolo_fire_smoke.pt", detector_imgsz=416, fusion_w_det=w)
    if w > 0: deploy["fusion_thresholds"] = th_f.tolist()
d_ens = bootstrap_diff(Y["test"], P["test"], Ps["test"])
df = pd.DataFrame(rows); df.to_csv(R / "final_comparison.csv", index=False)
temporal = {"k": 2, "n": 3}
if (R / "video_temporal_comparison.csv").exists():
    v = pd.read_csv(R / "video_temporal_comparison.csv"); deploy["video_results"] = v.to_dict("records")
deploy["temporal"] = temporal
if (R / "video_temporal_comparison.csv").exists():
    th_gru = float(v.set_index("method").loc["GRU temporal model", "threshold"])
    deploy["video"] = dict(backbones=["convnext_tiny", "dinov2_vits14"], probes=["models/probe_convnext_tiny.pkl", "models/probe_dinov2_vits14.pkl"],
                           gru="models/temporal_gru.pt", gru_threshold=th_gru, note="threshold tuned on VAL videos for <=10% pre-smoke false alarms")
json.dump(deploy, open(M / "deploy.json", "w"), indent=2, default=float)
json.dump(dict(ensemble_vs_single=d_ens, fusion=fusion), open(R / "final_significance.json", "w"), indent=2, default=float)
pd.set_option("display.width", 250)
print(df[["model", "mAP", "fire_AP", "smoke_AP", "macro_F1", "exact_match_acc", "event_acc", "false_alarm_rate", "miss_rate"]].round(4).to_string(index=False))
print("ensemble vs single:", d_ens, "\nfusion:", fusion)
