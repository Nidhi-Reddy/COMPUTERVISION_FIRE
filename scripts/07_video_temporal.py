"""E6-E8: video / temporal early smoke detection on real wildfire camera sequences
(Pyronear 'wildfires2025' video sequences, Apache-2.0; sources: HPWREN FIgLib, ALERTWildfire, Pyronear).

Per frame: frozen backbone on the full frame + 2x2 tiles (tiles keep small distant smoke visible),
the image-level probe gives fire/smoke probabilities per crop -> 10-d score vector per frame.
Compared methods (thresholds tuned on VAL videos, metrics on TEST videos):
  single-frame, EMA smoothing, k-of-n persistence, and a causal GRU over the per-frame score vectors.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, json, re, argparse, pickle, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from firevision.models import make_backbone, to_tensor
from firevision.temporal import alerts

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help=".../pyronear2025/data")
ap.add_argument("--backbones", nargs="+", default=["efficientnet_b0"])
ap.add_argument("--max_frames", type=int, default=60, help="cap per video (evenly spaced) for CPU budget")
ap.add_argument("--out", default="results")
a = ap.parse_args(); R = Path(a.out)


def crops(path):
    im = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_2)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB); h, w = im.shape[:2]
    cs = [im] + [im[y:y + h // 2, x:x + w // 2] for y in (0, h // 2) for x in (0, w // 2)]
    return np.stack([cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA) for c in cs])


def list_videos(split):
    vids = []
    for d in sorted((Path(a.root) / split).iterdir()):
        if not d.is_dir(): continue
        frames = sorted(d.glob("*.jpg"))
        if len(frames) < 4: continue
        if len(frames) > a.max_frames:
            frames = [frames[i] for i in np.linspace(0, len(frames) - 1, a.max_frames).round().astype(int)]
        lab = [int((d / "labels" / (f.stem + ".txt")).exists() and (d / "labels" / (f.stem + ".txt")).read_text().strip() != "") for f in frames]
        mm = re.match(r"[A-Za-z]+", frames[0].name); src = mm.group(0).lower() if mm else "other"
        vids.append(dict(video=d.name, split=split, source=src, frames=[str(f) for f in frames], y=lab))
    return vids


torch.set_num_threads(4)
cache = R / "video_scores.pkl"
if cache.exists():
    V = pickle.load(open(cache, "rb"))
else:
    V = list_videos("val") + list_videos("test")
    nfr = sum(len(v["frames"]) for v in V); print(len(V), "videos", nfr, "frames", flush=True)
    models = {b: (make_backbone(b).eval(), pickle.load(open(R / f"probe_{b}.pkl", "rb"))["models"]) for b in a.backbones}
    t0, done = time.time(), 0
    with Pool(3) as pool:
        for v in V:
            C = np.stack(pool.map(crops, v["frames"]))            # (T, 5, 224, 224, 3)
            T = len(C); flat = C.reshape(-1, 224, 224, 3); per_bb = []
            for b, (m, probe) in models.items():
                with torch.inference_mode():
                    f = np.concatenate([m(to_tensor(flat[i:i + 50])).numpy() for i in range(0, len(flat), 50)])
                p = np.stack([pr.predict_proba(f)[:, 1] for pr in probe], 1).reshape(T, 5, 2)
                per_bb.append(p)
            v["crop_probs"] = np.mean(per_bb, 0)                 # (T, 5 crops, [fire, smoke]) averaged over backbones
            done += T
            print(f"{done}/{nfr} frames {done / (time.time() - t0):.2f} fr/s", flush=True)
    pickle.dump(V, open(cache, "wb"))

for v in V:
    cp = v["crop_probs"]
    v["score"] = cp.max(1).max(1)          # frame score = max over crops and classes (event probability)
    v["score_full"] = cp[:, 0, :].max(1)   # full frame only (no tiling) for the ablation
    v["y"] = np.array(v["y"])
val = [v for v in V if v["split"] == "val"]; test = [v for v in V if v["split"] == "test"]


def video_metrics(vids, key, method, th, **kw):
    yall, aall, det, delays, pre_fa, pre_n, pos_videos = [], [], 0, [], 0, 0, 0
    for v in vids:
        al = alerts(v[key], method, th, **kw); y = v["y"]
        yall += list(y); aall += list(al)
        if y.any():
            pos_videos += 1; first = int(np.argmax(y)); hit = np.where(al[first:])[0]
            if len(hit): det += 1; delays.append(int(hit[0]))
            pre_fa += int(al[:first].sum()); pre_n += first
        else:
            pre_fa += int(al.sum()); pre_n += len(al)
    yall, aall = np.array(yall), np.array(aall)
    return dict(frame_F1=f1_score(yall, aall, zero_division=0), frame_precision=float(yall[aall].mean()) if aall.any() else 0.0,
                frame_recall=float(aall[yall == 1].mean()), videos_detected=f"{det}/{pos_videos}",
                video_detection_rate=det / max(pos_videos, 1), median_delay_frames=float(np.median(delays)) if delays else np.nan,
                pre_smoke_false_alarm_rate=pre_fa / max(pre_n, 1))


MAX_FA = 0.10   # operating constraint: at most 10% of pre-smoke frames may raise an alarm (tuned on VAL)


def tune(vids, key, method, **kw):
    """Highest frame-F1 threshold whose pre-smoke false-alarm rate on VAL is <= MAX_FA."""
    best = None
    for th in np.linspace(0.05, 0.99, 95):
        m = video_metrics(vids, key, method, th, **kw)
        if m["pre_smoke_false_alarm_rate"] > MAX_FA: continue
        if best is None or m["frame_F1"] > best[1]["frame_F1"]: best = (th, m)
    return best[0] if best else 0.99


# ---- learned temporal model: causal GRU over per-frame crop-score vectors (+ first differences)
def seq_feats(v):
    x = v["crop_probs"].reshape(len(v["y"]), -1)
    return np.hstack([x, np.vstack([np.zeros((1, x.shape[1])), np.diff(x, axis=0)])]).astype(np.float32)


class GRU(nn.Module):
    def __init__(self, d):
        super().__init__(); self.g = nn.GRU(d, 32, batch_first=True); self.o = nn.Linear(32, 1)
    def forward(self, x): return self.o(self.g(x)[0]).squeeze(-1)


def train_gru(train_vids, seed=0, epochs=60):
    torch.manual_seed(seed); m = GRU(20); opt = torch.optim.Adam(m.parameters(), 3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        for i in np.random.default_rng(seed + _).permutation(len(train_vids)):
            v = train_vids[i]; x = torch.from_numpy(seq_feats(v))[None]; y = torch.from_numpy(v["y"].astype(np.float32))[None]
            loss = nn.functional.binary_cross_entropy_with_logits(m(x), y); opt.zero_grad(); loss.backward(); opt.step()
    return m


def gru_scores(m, vids):
    with torch.no_grad():
        for v in vids: v["gru"] = torch.sigmoid(m(torch.from_numpy(seq_feats(v))[None]))[0].numpy()


# GRU is trained on VAL videos; its threshold is chosen by 5-fold cross-validation inside VAL (out-of-fold scores)
folds = np.arange(len(val)) % 5
for f in range(5):
    m = train_gru([v for v, k in zip(val, folds) if k != f], seed=f)
    gru_scores(m, [v for v, k in zip(val, folds) if k == f])
gru_final = train_gru(val, seed=42); gru_scores(gru_final, test)
torch.save(gru_final.state_dict(), Path("models") / "temporal_gru.pt")

rows = []
configs = [("single-frame (full frame only)", "score_full", "single", {}),
           ("single-frame (full + 2x2 tiles)", "score", "single", {}),
           ("EMA smoothing (alpha=0.5)", "score", "ema", {"alpha": 0.5}),
           ("2-of-3 persistence", "score", "kofn", {"k": 2, "n": 3}),
           ("3-of-5 persistence", "score", "kofn", {"k": 3, "n": 5}),
           ("GRU temporal model", "gru", "single", {})]
for name, key, method, kw in configs:
    th = tune(val, key, method, **kw)
    yv = np.concatenate([v["y"] for v in test]); sv = np.concatenate([v[key] for v in test])
    rows.append(dict(method=name, threshold=round(th, 3), frame_AP=average_precision_score(yv, sv), **video_metrics(test, key, method, th, **kw)))
df = pd.DataFrame(rows); df.to_csv(R / "video_temporal_comparison.csv", index=False)
pd.set_option("display.width", 250); print(df.round(4).to_string(index=False))
by = []
for src in sorted(set(v["source"] for v in test)):
    sv = [v for v in test if v["source"] == src]
    by.append(dict(source=src, videos=len(sv), frames=sum(len(v["y"]) for v in sv), smoke_frames=int(sum(v["y"].sum() for v in sv))))
print(pd.DataFrame(by).to_string(index=False))
json.dump(dict(n_val_videos=len(val), n_test_videos=len(test), n_test_frames=int(sum(len(v["y"]) for v in test)), by_source=by),
          open(R / "video_dataset_summary.json", "w"), indent=2)
