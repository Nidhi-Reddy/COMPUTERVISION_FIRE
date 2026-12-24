"""Frozen-feature extraction for backbone screening (linear-probe comparison)."""
import sys, time, argparse
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from firevision.models import make_backbone, to_tensor

ap = argparse.ArgumentParser(); ap.add_argument("--backbones", nargs="+"); ap.add_argument("--cache", default="data/cache")
ap.add_argument("--out", default="data/features"); ap.add_argument("--max_train", type=int, default=0)
a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
for bb in a.backbones:
    m = make_backbone(bb).eval()
    for split in ["train", "val", "test"]:
        X = np.load(f"{a.cache}/{split}_224.npy", mmap_mode="r")
        idx = np.arange(len(X))
        if split == "train" and a.max_train:   # fixed random subset, same for every backbone
            idx = np.sort(np.random.default_rng(0).permutation(len(X))[:a.max_train])
            np.save(f"{a.out}/train_subset_idx.npy", idx)
        n, feats, t0 = len(idx), [], time.time()
        with torch.inference_mode():
            for i in range(0, n, 64):
                feats.append(m(to_tensor(np.asarray(X[idx[i:i + 64]]))).numpy().astype(np.float32))
        F = np.concatenate(feats); np.save(f"{a.out}/{bb}_{split}.npy", F)
        print(f"{bb} {split} {F.shape} {n / (time.time() - t0):.1f} img/s", flush=True)
