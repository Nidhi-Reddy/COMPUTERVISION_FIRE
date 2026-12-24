"""Explainability for the deployed concat model (ConvNeXt-T + DINOv2 features -> logistic regression).
The probe is linear in the features, so it is rebuilt as a torch layer and gradients flow back into both backbones:
  * Grad-CAM on the last ConvNeXt stage (7x7)  (Selvaraju et al., 2017)
  * gradient x activation on the DINOv2 patch tokens (16x16)
Each map is normalised to [0,1]; the combined map is their mean. One map per class (fire, smoke)."""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np, cv2, torch
from .models import make_backbone, to_tensor

ROOT = Path(__file__).resolve().parents[2]


class ConcatExplainer:
    def __init__(self, probe="models/probe_concat.pkl", nets=None):
        pk = pickle.load(open(ROOT / probe, "rb"))
        self.names = pk.get("backbones", ["convnext_tiny", "dinov2_vits14"])
        self.nets = nets or [make_backbone(b).eval() for b in self.names]
        W, B = [], []
        for pipe in pk["models"]:                        # StandardScaler + LogisticRegression per class
            sc, lr = pipe.steps[0][1], pipe.steps[-1][1]
            w = lr.coef_[0] / sc.scale_; W.append(w); B.append(lr.intercept_[0] - float(np.dot(w, sc.mean_)))
        self.W = torch.tensor(np.stack(W), dtype=torch.float32); self.b = torch.tensor(B, dtype=torch.float32)

    def explain(self, img_rgb, cls=0):
        """Returns dict(prob, cam_convnext, cam_dinov2, cam) with maps at the input image size."""
        x = to_tensor(cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)[None])
        conv, dino = self.nets
        A = conv.forward_features(x); A.retain_grad()
        T = dino.forward_features(x); T.retain_grad()
        f = torch.cat([conv.forward_head(A, pre_logits=True), dino.forward_head(T, pre_logits=True)], 1)
        logit = f @ self.W.T + self.b
        conv.zero_grad(); dino.zero_grad(); logit[0, cls].backward()
        g = A.grad[0]; cam_c = torch.relu((g.mean((1, 2))[:, None, None] * A[0]).sum(0)).detach().numpy()
        P = T[0, dino.num_prefix_tokens:]; Gp = T.grad[0, dino.num_prefix_tokens:]
        n = int(round(np.sqrt(P.shape[0]))); cam_d = torch.relu((Gp * P).sum(1)).reshape(n, n).detach().numpy()
        H, W = img_rgb.shape[:2]
        norm = lambda m: (m - m.min()) / (m.max() - m.min() + 1e-9)
        cc, cd = norm(cv2.resize(cam_c, (W, H))), norm(cv2.resize(cam_d, (W, H)))
        return dict(prob=float(torch.sigmoid(logit[0, cls].detach())), cam_convnext=cc, cam_dinov2=cd, cam=norm((cc + cd) / 2))


def overlay(img_rgb, cam, alpha=0.45):
    hm = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (img_rgb * (1 - alpha) + hm * alpha).astype(np.uint8)
