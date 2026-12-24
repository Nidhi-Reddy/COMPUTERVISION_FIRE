"""Write an Ultralytics data.yaml for D-Fire using the same train/val/test split as the classifiers.
--max_train limits the train list (CPU budget); the full list is used on a GPU machine."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="data/cache"); ap.add_argument("--out", default="data/yolo")
ap.add_argument("--max_train", type=int, default=0); ap.add_argument("--max_val", type=int, default=0)
a = ap.parse_args(); out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
for split, cap in [("train", a.max_train), ("val", a.max_val), ("test", 0)]:
    df = pd.read_csv(f"{a.cache}/{split}.csv")
    if cap and cap < len(df):
        df = df.iloc[np.sort(np.random.default_rng(1).permutation(len(df))[:cap])]
    (out / f"{split}.txt").write_text("\n".join(df.path) + "\n")
    print(split, len(df))
(out / "data.yaml").write_text(f"path: {out}\ntrain: {out}/train.txt\nval: {out}/val.txt\ntest: {out}/test.txt\nnames:\n  0: smoke\n  1: fire\n")
