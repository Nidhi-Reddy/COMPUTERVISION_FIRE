"""Build D-Fire manifests and a 224x224 uint8 image cache.

Split: official D-Fire test set (4,306 images) is kept untouched as TEST.
The official train set (17,221) is split into TRAIN / VAL by a stable hash of the
file name (10% val). Usage:  python scripts/01_prepare_dfire.py --root data/dfire
"""
import argparse, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from firevision.data import dfire_manifest, category, stable_bucket

SIZE = 224

def load(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/cache")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr = dfire_manifest(Path(a.root), "train"); te = dfire_manifest(Path(a.root), "test")
    tr["split"] = np.where(tr.name.map(stable_bucket) < 10, "val", "train"); te["split"] = "test"
    for split, df in [("train", tr[tr.split == "train"]), ("val", tr[tr.split == "val"]), ("test", te)]:
        df = df.reset_index(drop=True)
        df["category"] = category(df)
        df.to_csv(out / f"{split}.csv", index=False)
        with Pool(4) as pool:
            arr = np.stack(pool.map(load, df.path.tolist(), chunksize=64))
        np.save(out / f"{split}_224.npy", arr)
        print(split, len(df), df.category.value_counts().to_dict(), arr.shape)
