"""Inference pipeline used by the app and the CLI.

Classifier = ensemble of members listed in models/deploy.json; each member is either
  {"type": "finetuned", "backbone": ..., "weights": "models/finetuned_x.pt"}  or
  {"type": "probe", "backbone": ..., "probe": "models/probe_x.pkl"}  (frozen backbone + logistic regression)
Member probabilities are averaged (late fusion). Optional YOLO detector draws boxes.
Large frames are scored on the full frame + 2x2 tiles (max), which keeps small distant smoke visible.
"""
from __future__ import annotations
import json, pickle
from pathlib import Path
import numpy as np, cv2, torch
from .models import FireClassifier, build_classifier, make_backbone, to_tensor

ROOT = Path(__file__).resolve().parents[2]


class _Member:
    def __init__(self, spec):
        self.spec = spec
        if spec["type"] == "finetuned":
            self.net = build_classifier(spec["backbone"], pretrained=False)
            self.net.load_state_dict(torch.load(ROOT / spec["weights"], map_location="cpu")); self.net.eval()
        else:   # "probe": one backbone, "concat": several backbones whose features are concatenated
            names = spec.get("backbones", [spec.get("backbone")])
            self.nets = [make_backbone(b).eval() for b in names]
            self.probe = pickle.load(open(ROOT / spec["probe"], "rb"))["models"]

    @torch.inference_mode()
    def __call__(self, batch):
        x = to_tensor(batch)
        if self.spec["type"] == "finetuned":
            return torch.sigmoid(self.net(x)).numpy()
        f = np.hstack([n(x).numpy() for n in self.nets])
        return np.stack([p.predict_proba(f)[:, 1] for p in self.probe], 1)


class FirePipeline:
    def __init__(self, deploy=None, use_detector=True):
        import os
        deploy = deploy or os.environ.get("FIREVISION_DEPLOY", "models/deploy.json")
        cfg = json.load(open(ROOT / deploy))
        self.cfg = cfg
        self.members = [_Member(s) for s in cfg["members"]]
        self.th = np.array(cfg["thresholds"])            # [fire, smoke], tuned on validation set
        self.detector = None
        if use_detector and cfg.get("detector") and (ROOT / cfg["detector"]).exists():
            from ultralytics import YOLO
            self.detector = YOLO(str(ROOT / cfg["detector"]))

    @staticmethod
    def crops(img_rgb, tiles=True):
        h, w = img_rgb.shape[:2]
        cs = [img_rgb]
        if tiles:
            cs += [img_rgb[y:y + h // 2, x:x + w // 2] for y in (0, h // 2) for x in (0, w // 2)]
        return np.stack([cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA) for c in cs])

    def classify(self, img_rgb, tiles=False):
        """Returns dict(fire=p, smoke=p, per_member=[...]) ; tiles=True takes the max over 5 crops."""
        c = self.crops(img_rgb, tiles)
        per = [m(c) for m in self.members]                # each (n_crops, 2)
        p = np.mean(per, 0).max(0)
        return dict(fire=float(p[0]), smoke=float(p[1]),
                    per_member={m.spec["name"]: [float(v) for v in q.max(0)] for m, q in zip(self.members, per)})

    def decide(self, probs):
        return dict(fire=probs["fire"] >= self.th[0], smoke=probs["smoke"] >= self.th[1])

    def detect(self, img_rgb, conf=0.25):
        if self.detector is None:
            return []
        r = self.detector.predict(img_rgb[..., ::-1], conf=conf, verbose=False, imgsz=self.cfg.get("detector_imgsz", 416))[0]
        names = r.names
        return [dict(cls=names[int(c)], conf=float(s), xyxy=[float(v) for v in b])
                for b, s, c in zip(r.boxes.xyxy.numpy(), r.boxes.conf.numpy(), r.boxes.cls.numpy())]


def draw(img_rgb, dets, probs=None, th=None):
    out = img_rgb.copy()
    col = {"fire": (255, 60, 0), "smoke": (90, 160, 255)}
    lw = max(2, out.shape[1] // 400)
    for d in dets:
        x1, y1, x2, y2 = map(int, d["xyxy"])
        cv2.rectangle(out, (x1, y1), (x2, y2), col.get(d["cls"], (255, 255, 0)), lw)
        cv2.putText(out, f'{d["cls"]} {d["conf"]:.2f}', (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * lw, col.get(d["cls"], (255, 255, 0)), lw)
    if probs is not None:
        txt = f'fire {probs["fire"]:.2f}  smoke {probs["smoke"]:.2f}'
        cv2.putText(out, txt, (10, 30 * lw // 2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * lw, (255, 255, 255), lw + 1)
    return out


class VideoScorer:
    """Exactly the pipeline evaluated in scripts/07_video_temporal.py:
    5 crops (full + 2x2 tiles) -> each backbone + its own probe -> mean over backbones ->
    (T, 5, 2) crop probabilities -> causal GRU -> per-frame alert probability."""

    def __init__(self, deploy="models/deploy.json"):
        import torch.nn as nn
        cfg = json.load(open(ROOT / deploy))["video"]
        self.cfg = cfg
        self.parts = [(make_backbone(b).eval(), pickle.load(open(ROOT / p, "rb"))["models"]) for b, p in zip(cfg["backbones"], cfg["probes"])]

        class GRU(nn.Module):
            def __init__(self, d):
                super().__init__(); self.g = nn.GRU(d, 32, batch_first=True); self.o = nn.Linear(32, 1)
            def forward(self, x): return self.o(self.g(x)[0]).squeeze(-1)
        self.gru = GRU(20); self.gru.load_state_dict(torch.load(ROOT / cfg["gru"], map_location="cpu")); self.gru.eval()
        self.th = cfg["gru_threshold"]

    @torch.inference_mode()
    def crop_probs(self, img_rgb):
        x = to_tensor(FirePipeline.crops(img_rgb, tiles=True))
        per = [np.stack([p.predict_proba(net(x).numpy())[:, 1] for p in probe], 1) for net, probe in self.parts]
        return np.mean(per, 0)                                   # (5, 2)

    @torch.inference_mode()
    def gru_scores(self, crop_probs_seq):
        x = np.asarray(crop_probs_seq, np.float32).reshape(len(crop_probs_seq), -1)
        x = np.hstack([x, np.vstack([np.zeros((1, x.shape[1])), np.diff(x, axis=0)])]).astype(np.float32)
        return torch.sigmoid(self.gru(torch.from_numpy(x)[None]))[0].numpy()
