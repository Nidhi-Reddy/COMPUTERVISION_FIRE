"""Live inputs: camera stream monitor (RTSP / HTTP / webcam index / video file) and automatic FIRMS polling."""
from __future__ import annotations
import time
from collections import deque
import numpy as np, cv2, pandas as pd


class StreamMonitor:
    """Grabs the newest frame from a stream every `interval_s`, scores it with the deployed CV models (5 crops) and
    keeps a rolling window for the causal GRU, exactly like the evaluated video pipeline. A video file path works as a
    stand-in for a camera (it is read in real time order)."""

    def __init__(self, source, scorer, window=60, interval_s=1.0):
        self.source = int(source) if str(source).isdigit() else source
        self.vs, self.interval = scorer, interval_s
        self.cp = deque(maxlen=window); self.hist = deque(maxlen=600); self.cap = None; self.frame_i = 0
        self.is_file = isinstance(self.source, str) and not self.source.lower().startswith(("rtsp://", "http://", "https://"))

    def open(self):
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open stream {self.source}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        return self

    def read(self):
        if self.is_file:   # step through a file at `interval_s` of video time
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(self.frame_i * self.interval * self.fps)); self.frame_i += 1
        else:              # live stream: drop buffered frames so we always score the newest one
            for _ in range(3): self.cap.grab()
        ok, fr = self.cap.read()
        return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if ok else None

    def step(self):
        img = self.read()
        if img is None:
            return None
        cp = self.vs.crop_probs(img); self.cp.append(cp)
        g = float(self.vs.gru_scores(np.array(self.cp))[-1])
        rec = dict(ts=time.time(), i=len(self.hist), fire=float(cp[:, 0].max()), smoke=float(cp[:, 1].max()), gru=g, alert=g >= self.vs.th)
        self.hist.append(rec)
        return img, rec

    def close(self):
        if self.cap is not None: self.cap.release()


class FirmsPoller:
    """Polls FIRMS (live or archive replay) and returns only hotspots not seen in earlier polls."""

    def __init__(self, lat, lon, radius_km, days=1, mode="live", replay_date=None):
        self.args = (lat, lon, radius_km, days); self.mode, self.date = mode, replay_date; self.seen = set(); self.log = []

    @staticmethod
    def _key(r):
        return (round(float(r.latitude), 4), round(float(r.longitude), 4), str(r.acq_date), str(r.acq_time))

    def poll(self):
        from . import satellite
        lat, lon, rad, days = self.args
        if self.mode == "live":
            hs = satellite.live(lat, lon, rad, days)
        else:
            hs = satellite.replay(self.date, days)
            hs = hs[[satellite.firms.haversine_km(lat, lon, a, b) <= rad for a, b in zip(hs.latitude, hs.longitude)]]
        hs = hs.reset_index(drop=True)
        new = hs[[self._key(r) not in self.seen for r in hs.itertuples()]].reset_index(drop=True) if len(hs) else hs
        self.seen |= {self._key(r) for r in new.itertuples()}
        self.log.append(dict(ts=time.time(), total=len(hs), new=len(new)))
        return new
