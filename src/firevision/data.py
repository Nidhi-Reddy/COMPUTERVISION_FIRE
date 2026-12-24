"""Dataset helpers: D-Fire YOLO labels -> image-level multi-label targets (fire, smoke)."""
from __future__ import annotations
import hashlib
from pathlib import Path
import pandas as pd

CLASSES = ["fire", "smoke"]          # multi-label head order
DFIRE_ID = {0: "smoke", 1: "fire"}   # D-Fire YOLO class ids


def read_yolo_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    if path.exists():
        for line in path.read_text().split("\n"):
            p = line.split()
            if len(p) == 5:
                boxes.append((int(p[0]), *map(float, p[1:])))
    return boxes


def dfire_manifest(root: Path, split: str) -> pd.DataFrame:
    """One row per image: path, fire (0/1), smoke (0/1), n_fire, n_smoke, min box area."""
    rows = []
    for img in sorted((root / split / "images").glob("*.jpg")):
        boxes = read_yolo_label(root / split / "labels" / (img.stem + ".txt"))
        nf = sum(b[0] == 1 for b in boxes)
        ns = sum(b[0] == 0 for b in boxes)
        areas = [b[3] * b[4] for b in boxes]
        rows.append(dict(path=str(img), name=img.name, fire=int(nf > 0), smoke=int(ns > 0),
                         n_fire=nf, n_smoke=ns, min_area=min(areas) if areas else 0.0,
                         source=img.stem.rstrip("0123456789_") or "UNK"))
    return pd.DataFrame(rows)


def category(df: pd.DataFrame) -> pd.Series:
    """4-way category used for stratification and the confusion matrix."""
    return (df.fire * 2 + df.smoke).map({0: "none", 1: "smoke", 2: "fire", 3: "fire+smoke"})


def stable_bucket(name: str, mod: int = 100) -> int:
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % mod
