"""Round 4: is the deployed model looking at the fire/smoke? Pointing game (Zhang et al., 2018) on D-Fire TEST images:
a hit when the maximum of the class explanation map falls inside a ground-truth box of that class (boxes from the
official YOLO labels). Baseline: the centre of the image (a common bias in photos). Seeded random sample of positives.
  python scripts/31_gradcam_pointing.py --n 300
"""
import sys, json, argparse
from pathlib import Path
import numpy as np, pandas as pd, cv2
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from firevision.explain import ConcatExplainer, overlay

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=300); a = ap.parse_args()
T = pd.read_csv(ROOT / "data/cache/test.csv"); E = ConcatExplainer(); rng = np.random.default_rng(21)
CLS = {0: "fire", 1: "smoke"}; DF = {"fire": 1, "smoke": 0}                 # D-Fire label ids: 0 smoke, 1 fire
rows, examples = [], []
for cls, name in CLS.items():
    pos = T[T[name] == 1].index.values; pick = rng.permutation(pos)[:a.n]
    for i in pick:
        p = T.path[i]; img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB); H, W = img.shape[:2]
        lab = Path(p).parent.parent / "labels" / (Path(p).stem + ".txt")
        boxes = [list(map(float, l.split()[1:])) for l in open(lab) if l.strip() and int(l.split()[0]) == DF[name]]
        if not boxes: continue
        r = E.explain(img, cls); y, x = np.unravel_index(np.argmax(r["cam"]), r["cam"].shape)
        inside = lambda yy, xx: any(abs(xx / W - b[0]) <= b[2] / 2 + 0.03 and abs(yy / H - b[1]) <= b[3] / 2 + 0.03 for b in boxes)   # 3% tolerance
        area = float(np.clip(sum(b[2] * b[3] for b in boxes), 0, 1))
        rows.append(dict(cls=name, hit=inside(y, x), hit_center=inside(H / 2, W / 2), box_area=area, prob=r["prob"]))
        if len(examples) < 8 and rows[-1]["hit"] and len([e for e in examples if e[0] == name]) < 4:
            examples.append((name, cv2.resize(overlay(img, r["cam"]), (320, 240))))
    print(name, len([r for r in rows if r["cls"] == name]), flush=True)
D = pd.DataFrame(rows); D.to_csv(ROOT / "results/gradcam_pointing.csv", index=False)
out = {n: dict(n=int((D.cls == n).sum()), pointing_acc=float(D[D.cls == n].hit.mean()), centre_baseline=float(D[D.cls == n].hit_center.mean()),
               mean_box_area_fraction=float(D[D.cls == n].box_area.mean())) for n in CLS.values()}
json.dump(out, open(ROOT / "results/gradcam_pointing.json", "w"), indent=2); print(json.dumps(out, indent=1))
if examples:
    sheet = np.vstack([np.hstack([e[1] for e in examples[k:k + 4]]) for k in range(0, len(examples) - len(examples) % 4 or 4, 4) if len(examples[k:k + 4]) == 4])
    cv2.imwrite(str(ROOT / "docs/figures/gradcam_examples.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
