"""Upgrade 7a: hard look-alike negative mining (false-alarm reduction), frozen-feature protocol of the report.
1. Pool = D-Fire TRAIN images NOT used to train the probes (the CPU runs used 6,000 of the training images) that have
   no fire and no smoke label.
2. The deployed concat model scores the pool; the highest-scoring negatives are the look-alikes (sun, clouds, fog,
   lights, reflections) -> 'hard negatives'.
3. The concat probe is refit on: (a) the original 6,000 (control), (b) + N RANDOM pool negatives (more data control),
   (c) + N HARD negatives, (d) + N hard negatives with weight 2. C and the variant are chosen on VALIDATION only;
   TEST is reported for all, with a paired bootstrap against (a).
Writes results/hard_negatives.csv/json, results/hard_negatives_train.csv (dataset indices, for the GPU fine-tune), and
saves a contact sheet docs/figures/hard_negatives.jpg.
"""
import sys, json, time, pickle, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch, cv2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from firevision.models import make_backbone, to_tensor
from firevision.metrics import best_thresholds, evaluate, bootstrap_diff

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=600); ap.add_argument("--pool_max", type=int, default=4000)
a = ap.parse_args(); torch.set_num_threads(4); rng = np.random.default_rng(5)
BB = ["convnext_tiny", "dinov2_vits14"]; Fd = Path("data/features")
Xtr_img = np.load("data/cache/train_224.npy", mmap_mode="r"); Ltr = pd.read_csv("data/cache/train.csv")
sub = np.load(Fd / "train_subset_idx.npy"); used = np.zeros(len(Ltr), bool); used[sub] = True
pool = np.where(~used & (Ltr.fire.values == 0) & (Ltr.smoke.values == 0))[0]
pool = np.sort(rng.permutation(pool)[:a.pool_max]); print("negative pool (unused train images):", len(pool), flush=True)
cache = Fd / "concat_train_negpool.npz"
if cache.exists() and np.array_equal(np.load(cache)["idx"], pool):
    Fp = np.load(cache)["F"]
else:
    nets = [make_backbone(b).eval() for b in BB]; out = []; t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(pool), 32):
            x = to_tensor(np.asarray(Xtr_img[pool[i:i + 32]])); out.append(np.hstack([n(x).numpy() for n in nets]))
            if i % 640 == 0: print(f"  features {i}/{len(pool)} {time.time() - t0:.0f}s", flush=True)
    Fp = np.vstack(out); np.savez_compressed(cache, F=Fp, idx=pool)
F = {s: np.hstack([np.load(Fd / f"{b}_{s}.npy") for b in BB]) for s in ("train", "val", "test")}
Y = dict(train=Ltr[["fire", "smoke"]].values[sub], val=pd.read_csv("data/cache/val.csv")[["fire", "smoke"]].values,
         test=pd.read_csv("data/cache/test.csv")[["fire", "smoke"]].values)
dep = pickle.load(open("models/probe_concat.pkl", "rb"))["models"]
score = np.stack([m.predict_proba(Fp)[:, 1] for m in dep], 1).max(1)
hard = np.argsort(-score)[:a.n]; rand = rng.permutation(len(pool))[:a.n]
print(f"pool score: median {np.median(score):.3f}; hard-negative scores {score[hard].min():.3f}-{score[hard].max():.3f}", flush=True)


def fit(Xt, yt, w):
    best = None
    for C in [0.01, 0.05, 0.2]:
        ms = [make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(Xt, yt[:, k], logisticregression__sample_weight=w) for k in range(2)]
        pv = np.stack([m.predict_proba(F["val"])[:, 1] for m in ms], 1)
        v = np.mean([average_precision_score(Y["val"][:, k], pv[:, k]) for k in range(2)])
        if best is None or v > best[0]: best = (v, C, ms, pv)
    return best


variants = {"(a) original 6,000 (control)": (np.zeros(0, int), 1.0), f"(b) + {a.n} random negatives": (rand, 1.0),
            f"(c) + {a.n} hard negatives": (hard, 1.0), f"(d) + {a.n} hard negatives, weight 2": (hard, 2.0)}
rows, P = [], {}
for name, (sel, wt) in variants.items():
    Xt = np.vstack([F["train"], Fp[sel]]); yt = np.vstack([Y["train"], np.zeros((len(sel), 2), int)])
    w = np.r_[np.ones(len(F["train"])), np.full(len(sel), wt)]
    vmap, C, ms, pv = fit(Xt, yt, w); pt = np.stack([m.predict_proba(F["test"])[:, 1] for m in ms], 1); P[name] = (pt, ms, pv)
    th = best_thresholds(Y["val"], pv); ev = evaluate(Y["test"], pt, th); evv = evaluate(Y["val"], pv, th)
    rows.append(dict(variant=name, C=C, val_mAP=vmap, val_false_alarm=evv["false_alarm_rate"], test_mAP=ev["mAP"],
                     test_false_alarm_rate=ev["false_alarm_rate"], test_miss_rate=ev["miss_rate"]))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows); base = list(P)[0]
for r in rows[1:]:
    d = bootstrap_diff(Y["test"], P[r["variant"]][0], P[base][0]); r.update(mAP_diff_vs_control=d[0], ci95=[d[1], d[2]], p_not_better=d[3])
df = pd.DataFrame(rows); df.to_csv("results/hard_negatives.csv", index=False)
chosen = max(rows, key=lambda r: r["val_mAP"])["variant"]
json.dump(dict(pool=len(pool), n=a.n, chosen_on_val=chosen, rows=rows), open("results/hard_negatives.json", "w"), indent=2, default=float)
pd.DataFrame(dict(idx=pool[hard], score=score[hard])).to_csv("results/hard_negatives_train.csv", index=False)
th = [cv2.resize(np.asarray(Xtr_img[pool[i]]), (112, 112)) for i in hard[:48]]
sheet = np.vstack([np.hstack(th[r * 8:(r + 1) * 8]) for r in range(6)])
cv2.imwrite("docs/figures/hard_negatives.jpg", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
print(df.round(4).to_string(index=False)); print("chosen on validation:", chosen)
