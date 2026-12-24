"""E4-E5: weather robustness (fog, night, rain, glare, haze) - addresses the reference paper's
reliance on simulated weather by (a) measuring the drop under each condition and (b) testing whether
weather-augmented training reduces it.  All corruptions are SYNTHETIC (src/firevision/weather.py),
seeded per image so every model sees identical test inputs; the clean test set is untouched.

Baseline probe : trained on clean train features
Robust probe   : trained on clean + one weather-augmented copy of each train image
"""
import warnings; warnings.filterwarnings("ignore")
import sys, json, argparse, pickle
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from firevision.models import make_backbone, to_tensor
from firevision.weather import apply, random_weather, CONDITIONS
from firevision.metrics import best_thresholds, evaluate

ap = argparse.ArgumentParser(); ap.add_argument("--backbones", nargs="+", required=True); ap.add_argument("--C", type=float, default=0.05); ap.add_argument("--n_test", type=int, default=2000)
a = ap.parse_args()
F, Cd, R = Path("data/features"), Path("data/cache"), Path("results")
idx = np.load(F / "train_subset_idx.npy")
Y = {s: pd.read_csv(Cd / f"{s}.csv")[["fire", "smoke"]].values for s in ["train", "val", "test"]}; Y["train"] = Y["train"][idx]
tidx = np.sort(np.random.default_rng(3).permutation(len(Y["test"]))[:a.n_test]); Y["test"] = Y["test"][tidx]   # fixed random test subset (CPU budget)
torch.set_num_threads(4)


def feats(m, imgs):
    with torch.inference_mode():
        return np.concatenate([m(to_tensor(imgs[i:i + 64])).numpy() for i in range(0, len(imgs), 64)])


Xtr_img = np.asarray(np.load(Cd / "train_224.npy", mmap_mode="r")[idx])
Xte_img = np.load(Cd / "test_224.npy", mmap_mode="r")
rng = np.random.default_rng(7)
aug_imgs = np.stack([random_weather(im, rng, p=1.0) for im in Xtr_img])
P = {"baseline": {c: [] for c in CONDITIONS}, "weather-augmented": {c: [] for c in CONDITIONS}}
PV = {"baseline": [], "weather-augmented": []}
for b in a.backbones:
    m = make_backbone(b).eval()
    ftr, fva = np.load(F / f"{b}_train.npy"), np.load(F / f"{b}_val.npy")
    faug = feats(m, aug_imgs); print(b, "aug train feats", faug.shape, flush=True)
    fte = {"clean": np.load(F / f"{b}_test.npy")[tidx]}
    for c in CONDITIONS[1:]:
        imgs = np.stack([apply(np.asarray(Xte_img[i]), c, seed=int(i)) for i in tidx])
        fte[c] = feats(m, imgs); print(b, c, flush=True)
        np.save(F / f"{b}_test_{c}.npy", fte[c])
    for name, (Xt, Yt) in {"baseline": (ftr, Y["train"]),
                           "weather-augmented": (np.vstack([ftr, faug]), np.vstack([Y["train"], Y["train"]]))}.items():
        ms = [make_pipeline(StandardScaler(), LogisticRegression(C=a.C, max_iter=3000)).fit(Xt, Yt[:, k]) for k in range(2)]
        PV[name].append(np.stack([mm.predict_proba(fva)[:, 1] for mm in ms], 1))
        for c in CONDITIONS:
            P[name][c].append(np.stack([mm.predict_proba(fte[c])[:, 1] for mm in ms], 1))
        if name == "weather-augmented":
            pickle.dump(dict(models=ms), open(R / f"probe_{b}_weather.pkl", "wb"))
rows = []
for name in P:
    pv = np.mean(PV[name], 0); th = best_thresholds(Y["val"], pv)
    for c in CONDITIONS:
        ev = evaluate(Y["test"], np.mean(P[name][c], 0), th)
        rows.append(dict(training=name, condition=c, **{k: ev[k] for k in ["mAP", "fire_AP", "smoke_AP", "macro_F1", "event_acc", "false_alarm_rate", "miss_rate"]}))
df = pd.DataFrame(rows); df.to_csv(R / "weather_robustness.csv", index=False)
pd.set_option("display.width", 250); print(df.round(4).to_string(index=False))
