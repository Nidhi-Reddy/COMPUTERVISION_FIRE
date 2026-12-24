"""Temporal alert logic for video / camera streams.

frame scores -> smoothed score -> alert decision. Three strategies are compared in the report:
  single : alert when one frame's score >= th
  ema    : exponential moving average of scores >= th
  kofn   : at least k of the last n frames >= th (persistence filter; suppresses one-frame flickers)
A learned GRU over per-frame CNN features is in scripts/07_video_temporal.py.
"""
from __future__ import annotations
import numpy as np


def ema(scores, alpha=0.5):
    out, s = [], None
    for x in scores:
        s = x if s is None else alpha * x + (1 - alpha) * s
        out.append(s)
    return np.array(out)


def kofn(scores, th, k=2, n=3):
    hits = (np.asarray(scores) >= th).astype(int)
    return np.array([hits[max(0, i - n + 1): i + 1].sum() >= k for i in range(len(hits))])


def alerts(scores, method="kofn", th=0.5, k=2, n=3, alpha=0.5):
    scores = np.asarray(scores, float)
    if method == "single":
        return scores >= th
    if method == "ema":
        return ema(scores, alpha) >= th
    return kofn(scores, th, k, n)
