"""Evaluation metrics shared by all experiments."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score, accuracy_score

LABELS = ["fire", "smoke"]


def best_thresholds(y_val: np.ndarray, p_val: np.ndarray) -> np.ndarray:
    """Per-label threshold maximising F1 on the VALIDATION set (never on test)."""
    ths = []
    for k in range(y_val.shape[1]):
        grid = np.linspace(0.05, 0.95, 91)
        f = [f1_score(y_val[:, k], p_val[:, k] >= t, zero_division=0) for t in grid]
        ths.append(grid[int(np.argmax(f))])
    return np.array(ths)


def evaluate(y: np.ndarray, p: np.ndarray, th: np.ndarray) -> dict:
    out = {}
    yhat = (p >= th).astype(int)
    for k, name in enumerate(LABELS):
        out[f"{name}_AP"] = average_precision_score(y[:, k], p[:, k])
        out[f"{name}_AUC"] = roc_auc_score(y[:, k], p[:, k])
        out[f"{name}_P"] = precision_score(y[:, k], yhat[:, k], zero_division=0)
        out[f"{name}_R"] = recall_score(y[:, k], yhat[:, k], zero_division=0)
        out[f"{name}_F1"] = f1_score(y[:, k], yhat[:, k], zero_division=0)
    out["mAP"] = (out["fire_AP"] + out["smoke_AP"]) / 2
    out["macro_F1"] = (out["fire_F1"] + out["smoke_F1"]) / 2
    out["exact_match_acc"] = float((yhat == y).all(1).mean())          # 4-way category accuracy
    ev, evh = y.max(1), yhat.max(1)                                      # "any fire/smoke event"
    out["event_acc"] = accuracy_score(ev, evh)
    neg = ev == 0
    out["false_alarm_rate"] = float(evh[neg].mean()) if neg.any() else float("nan")
    out["miss_rate"] = float(1 - evh[~neg].mean()) if (~neg).any() else float("nan")
    return out


def bootstrap_diff(y, pa, pb, metric=average_precision_score, n=1000, seed=0):
    """Paired bootstrap of mean-over-labels AP(a) - AP(b). Returns (mean, lo95, hi95, p(diff<=0))."""
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(np.mean([metric(y[i, k], pa[i, k]) - metric(y[i, k], pb[i, k]) for k in range(y.shape[1])]))
    d = np.array(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d <= 0).mean())
