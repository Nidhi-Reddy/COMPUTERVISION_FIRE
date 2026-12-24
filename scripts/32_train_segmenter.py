"""Round 4: box-supervised fire/smoke segmentation (see src/firevision/segment.py). Train on D-Fire TRAIN images,
choose class thresholds on VAL, report on TEST against the official boxes:
  pixel precision  share of predicted fire (smoke) pixels inside a fire (smoke) box
  box recall       share of ground-truth boxes that contain predicted pixels of that class
  image accuracy   mask non-empty  <->  image has that class
  area agreement   Spearman correlation of predicted area with the labelled box area (positives)
Baseline for fire: the HSV flame-colour mask used before (cv_features.flame_mask).
  python scripts/32_train_segmenter.py --n_train 2500 --n_eval 600
"""
import sys, json, argparse, pickle, time
from pathlib import Path
import numpy as np, pandas as pd, cv2
from sklearn.linear_model import LogisticRegression
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from firevision.models import make_backbone
from firevision.segment import patch_tokens
from firevision.command.cv_features import flame_mask

ap = argparse.ArgumentParser(); ap.add_argument("--n_train", type=int, default=2500); ap.add_argument("--n_eval", type=int, default=600); a = ap.parse_args()
rng = np.random.default_rng(3); net = make_backbone("dinov2_vits14").eval(); N = 16


def boxes_of(path):
    lab = Path(path).parent.parent / "labels" / (Path(path).stem + ".txt")
    B = [l.split() for l in open(lab) if l.strip()] if lab.exists() else []
    return [(int(b[0]), *map(float, b[1:])) for b in B]               # D-Fire: 0 smoke, 1 fire; cx cy w h (normalised)


def box_grid(B, cls_id, n=N):
    g = np.zeros((n, n), bool); c = (np.arange(n) + 0.5) / n
    for k, cx, cy, w, h in B:
        if k == cls_id: g |= (np.abs(c[None, :] - cx) <= w / 2) & (np.abs(c[:, None] - cy) <= h / 2)
    return g


def load(split, n, balance=True):
    T = pd.read_csv(ROOT / f"data/cache/{split}.csv")
    if balance:
        pos = T[(T.fire == 1) | (T.smoke == 1)].index.values; neg = T[(T.fire == 0) & (T.smoke == 0)].index.values
        idx = np.r_[rng.permutation(pos)[:int(n * 0.75)], rng.permutation(neg)[:n - int(n * 0.75)]]
    else:
        idx = rng.permutation(len(T))[:n]
    X = np.load(ROOT / f"data/cache/{split}_224.npy", mmap_mode="r")
    imgs = np.asarray(X[np.sort(idx)]); paths = T.path.values[np.sort(idx)]
    F = np.concatenate([patch_tokens(net, imgs[i:i + 32]) for i in range(0, len(imgs), 32)])
    return imgs, paths, F


t0 = time.time()
imgs, paths, F = load("train", a.n_train); print(f"train features {F.shape} {time.time() - t0:.0f}s", flush=True)
Xs, ys = [], []
for im, p, f in zip(imgs, paths, F):
    B = boxes_of(p); fire_b, smoke_b = box_grid(B, 1), box_grid(B, 0)
    col = cv2.resize(flame_mask(im).astype(np.float32), (N, N), interpolation=cv2.INTER_AREA) >= 0.05
    lab = np.full((N, N), -1); lab[~(fire_b | smoke_b)] = 0; lab[smoke_b] = 2; lab[fire_b & col] = 1
    m = lab >= 0; Xs.append(f[m]); ys.append(lab[m])
X, y = np.concatenate(Xs), np.concatenate(ys)
keep = np.r_[np.where(y > 0)[0], rng.permutation(np.where(y == 0)[0])[:3 * int((y > 0).sum())]]      # subsample background
clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit(X[keep], y[keep]); print("patches", np.bincount(y[keep]), f"{time.time() - t0:.0f}s", flush=True)


def evaluate(split, n, th_f, th_s, return_probs=False):
    imgs, paths, F = load(split, n, balance=False); rows = []; probs = []
    for im, p, f in zip(imgs, paths, F):
        P = clf.predict_proba(f.reshape(N * N, -1)).reshape(N, N, 3); probs.append(P)
        B = boxes_of(p); fb, sb = box_grid(B, 1), box_grid(B, 0)
        pf, ps = P[..., 1] >= th_f, (P[..., 2] >= th_s) & ~(P[..., 1] >= th_f)
        hsv = cv2.resize(flame_mask(im).astype(np.float32), (N, N), interpolation=cv2.INTER_AREA) >= 0.05
        def recall(cls_id, pred):
            bs = [b for b in B if b[0] == cls_id]
            return [bool(pred[box_grid([b], cls_id)].any()) for b in bs]
        rows.append(dict(has_fire=bool(fb.any()), has_smoke=bool(sb.any()), pf=int(pf.sum()), ps=int(ps.sum()), hsv=int(hsv.sum()),
                         pf_in=int((pf & fb).sum()), ps_in=int((ps & sb).sum()), hsv_in=int((hsv & fb).sum()),
                         rec_f=recall(1, pf), rec_s=recall(0, ps), rec_hsv=recall(1, hsv), area_f=float(fb.mean()), area_s=float(sb.mean())))
    return (pd.DataFrame(rows), probs) if return_probs else pd.DataFrame(rows)


def summary(D):
    flat = lambda c: [v for r in D[c] for v in r]
    pos_f, pos_s = D[D.has_fire], D[D.has_smoke]
    return dict(images=len(D),
                fire=dict(pixel_precision=D.pf_in.sum() / max(D.pf.sum(), 1), box_recall=float(np.mean(flat("rec_f"))),
                          image_acc=float(((D.pf > 0) == D.has_fire).mean()), area_spearman=float(spearmanr(pos_f.pf, pos_f.area_f)[0])),
                fire_hsv_baseline=dict(pixel_precision=D.hsv_in.sum() / max(D.hsv.sum(), 1), box_recall=float(np.mean(flat("rec_hsv"))),
                                       image_acc=float(((D.hsv > 0) == D.has_fire).mean()), area_spearman=float(spearmanr(pos_f.hsv, pos_f.area_f)[0])),
                smoke=dict(pixel_precision=D.ps_in.sum() / max(D.ps.sum(), 1), box_recall=float(np.mean(flat("rec_s"))),
                           image_acc=float(((D.ps > 0) == D.has_smoke).mean()), area_spearman=float(spearmanr(pos_s.ps, pos_s.area_s)[0])))


# choose thresholds on VAL by image-level accuracy (mask non-empty <-> class present), computed from cached probabilities
vimgs, vpaths, vF = load("val", a.n_eval, balance=False)
vP = [clf.predict_proba(f.reshape(N * N, -1)).reshape(N, N, 3) for f in vF]
vB = [boxes_of(p) for p in vpaths]
hf = np.array([box_grid(B, 1).any() for B in vB]); hs = np.array([box_grid(B, 0).any() for B in vB])
cands = np.round(np.arange(0.5, 0.96, 0.05), 2)
th_f = max(cands, key=lambda t: np.mean([(P[..., 1] >= t).any() == h for P, h in zip(vP, hf)]))
th_s = max(cands, key=lambda t: np.mean([((P[..., 2] >= t) & ~(P[..., 1] >= th_f)).any() == h for P, h in zip(vP, hs)]))
print("thresholds chosen on val:", th_f, th_s, flush=True)
D = evaluate("test", a.n_eval, th_f, th_s); S = summary(D); S.update(thresholds=dict(fire=float(th_f), smoke=float(th_s)), train_images=a.n_train,
                                                                     supervision="D-Fire boxes (+ flame colour for fire); no pixel labels")
json.dump(S, open(ROOT / "results/segmentation_eval.json", "w"), indent=2, default=float); print(json.dumps(S, indent=1, default=float))
pickle.dump(dict(model=clf, th_fire=float(th_f), th_smoke=float(th_s), grid=N), open(ROOT / "models/segmenter_dinov2_patch.pkl", "wb"))
