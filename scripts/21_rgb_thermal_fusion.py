"""Upgrade 2: RGB + thermal (IR) fusion on paired frames (e.g. FLAME 2, Clemson/IEEE DataPort, CC BY 4.0).
NOT RUN in the build environment (FLAME 2 host unreachable there). Runs on your machine once the data is downloaded.

Input: a manifest CSV with columns  rgb, ir, fire, smoke, group
  rgb/ir = paths to the paired frames; fire/smoke = 0/1; group = video or flight id (used for a leakage-free split:
  consecutive frames are nearly identical, so frames of one flight never appear in both train and test).
Build one with --make_manifest from a folder of paired frames + a label CSV (frame_id, fire, smoke, group).

Ablation (same split, same epochs): --mode rgb | ir | fusion. Report all three and the paired bootstrap of fusion vs rgb.
  python scripts/21_rgb_thermal_fusion.py --manifest data/flame2/manifest.csv --mode fusion --device cuda --epochs 8
"""
import sys, json, argparse, hashlib
from pathlib import Path
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from firevision.models import RGBThermalNet, to_tensor
from firevision.metrics import evaluate, best_thresholds

ap = argparse.ArgumentParser()
ap.add_argument("--manifest"); ap.add_argument("--mode", default="fusion", choices=["rgb", "ir", "fusion"])
ap.add_argument("--backbone", default="efficientnet_b0"); ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--device", default="cpu")
ap.add_argument("--size", type=int, default=224); ap.add_argument("--dry_run", action="store_true", help="random tensors, checks the model end to end")
ap.add_argument("--make_manifest", nargs=3, metavar=("RGB_DIR", "IR_DIR", "LABELS_CSV"))
a = ap.parse_args(); torch.manual_seed(0)


def split_of(group):  # deterministic 70/15/15 split by flight/video id
    h = int(hashlib.md5(str(group).encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def load_pair(r, i):
    rgb = cv2.cvtColor(cv2.imread(r), cv2.COLOR_BGR2RGB); ir = cv2.imread(i, cv2.IMREAD_GRAYSCALE)
    rgb = cv2.resize(rgb, (a.size, a.size)); ir = cv2.resize(ir, (a.size, a.size))
    x_ir = torch.from_numpy(ir).float().div(255).sub(0.5).div(0.25)[None]
    return rgb, x_ir


if a.make_manifest:
    rd, idr, lab = a.make_manifest; L = pd.read_csv(lab)
    L["rgb"] = [str(next(Path(rd).glob(f"{f}.*"))) for f in L.frame_id]; L["ir"] = [str(next(Path(idr).glob(f"{f}.*"))) for f in L.frame_id]
    out = Path("data/flame2/manifest.csv"); out.parent.mkdir(parents=True, exist_ok=True)
    L[["rgb", "ir", "fire", "smoke", "group"]].to_csv(out, index=False); print("wrote", out, len(L)); sys.exit()

m = RGBThermalNet(a.backbone, a.backbone, pretrained=not a.dry_run, mode=a.mode).to(a.device)
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.05)

if a.dry_run:
    xr, xi = torch.randn(4, 3, a.size, a.size), torch.randn(4, 1, a.size, a.size); y = torch.tensor([[1., 1], [0, 0], [1, 0], [0, 1]])
    for _ in range(2):
        loss = nn.functional.binary_cross_entropy_with_logits(m(xr, xi), y); opt.zero_grad(); loss.backward(); opt.step()
    print(json.dumps(dict(dry_run=True, mode=a.mode, out_shape=list(m(xr, xi).shape), loss=float(loss),
                          gate=(m.last_gate[0].tolist() if a.mode == "fusion" else None)))); sys.exit()

D = pd.read_csv(a.manifest); D["split"] = D.group.map(split_of); print(D.groupby("split")[["fire", "smoke"]].agg(["count", "mean"]))


def batches(df, shuffle):
    idx = np.random.default_rng(0).permutation(len(df)) if shuffle else np.arange(len(df))
    for i in range(0, len(idx), a.bs):
        rows = df.iloc[idx[i:i + a.bs]]; pairs = [load_pair(r, i_) for r, i_ in zip(rows.rgb, rows.ir)]
        yield (to_tensor(np.stack([p[0] for p in pairs])).to(a.device), torch.stack([p[1] for p in pairs]).to(a.device),
               torch.tensor(rows[["fire", "smoke"]].values, dtype=torch.float32).to(a.device))


def predict(df):
    m.eval(); out = []
    with torch.inference_mode():
        for xr, xi, _ in batches(df, False): out.append(torch.sigmoid(m(xr, xi)).cpu().numpy())
    return np.concatenate(out)


tr, va, te = (D[D.split == s] for s in ("train", "val", "test")); best = -1; tag = f"rgbir_{a.mode}_{a.backbone}"
for ep in range(a.epochs):
    m.train()
    for xr, xi, y in batches(tr, True):
        loss = nn.functional.binary_cross_entropy_with_logits(m(xr, xi), y); opt.zero_grad(); loss.backward(); opt.step()
    pv = predict(va); vm = evaluate(va[["fire", "smoke"]].values, pv, best_thresholds(va[["fire", "smoke"]].values, pv))["mAP"]
    print(f"epoch {ep} val mAP {vm:.4f}", flush=True)
    if vm > best: best = vm; torch.save(m.state_dict(), f"models/{tag}.pt")
m.load_state_dict(torch.load(f"models/{tag}.pt")); pv, pt = predict(va), predict(te)
res = dict(mode=a.mode, backbone=a.backbone, n=dict(train=len(tr), val=len(va), test=len(te)),
           test=evaluate(te[["fire", "smoke"]].values, pt, best_thresholds(va[["fire", "smoke"]].values, pv)))
np.save(f"results/{tag}_test_probs.npy", pt); json.dump(res, open(f"results/{tag}.json", "w"), indent=2, default=float); print(json.dumps(res, indent=1, default=float))
