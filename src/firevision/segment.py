"""Fire / smoke segmentation (coarse, 16x16 patches on a 224 px view -> upsampled), box-supervised.
A per-patch linear classifier (background / fire / smoke) on frozen DINOv2 ViT-S/14 patch tokens, trained from the
D-Fire YOLO BOXES (no pixel labels exist for D-Fire): fire patches = inside a fire box AND >= 5% flame-coloured
pixels; smoke patches = inside a smoke box; background = outside every box. Trained by scripts/32_train_segmenter.py.
Output masks are used for burning/smoke AREA fractions and the severity index."""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np, cv2, torch
from .models import make_backbone, to_tensor

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "segmenter_dinov2_patch.pkl"


def patch_tokens(net, imgs224):
    with torch.inference_mode():
        T = net.forward_features(to_tensor(imgs224))[:, net.num_prefix_tokens:]
    n = int(round(np.sqrt(T.shape[1]))); return T.numpy().reshape(len(imgs224), n, n, -1)


class Segmenter:
    def __init__(self, net=None, path=MODEL):
        self.clf = pickle.load(open(path, "rb")); self.net = net or make_backbone("dinov2_vits14").eval()

    def predict(self, img_rgb, min_prob=0.5):
        x = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)[None]
        F = patch_tokens(self.net, x)[0]; n = F.shape[0]
        P = self.clf["model"].predict_proba(F.reshape(n * n, -1)).reshape(n, n, -1)      # columns: bg, fire, smoke
        H, W = img_rgb.shape[:2]
        up = lambda m: cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        pf, ps = up(P[..., 1]), up(P[..., 2])
        fire = pf >= max(min_prob, self.clf.get("th_fire", 0.5)); smoke = (ps >= max(min_prob, self.clf.get("th_smoke", 0.5))) & ~fire
        return dict(fire_mask=fire, smoke_mask=smoke, p_fire=pf, p_smoke=ps, fire_frac=float(fire.mean()), smoke_frac=float(smoke.mean()))


def overlay_masks(img_rgb, seg, alpha=0.45):
    out = img_rgb.copy().astype(np.float32)
    out[seg["smoke_mask"]] = out[seg["smoke_mask"]] * (1 - alpha) + np.array([90, 200, 250]) * alpha
    out[seg["fire_mask"]] = out[seg["fire_mask"]] * (1 - alpha) + np.array([255, 40, 20]) * alpha
    return out.astype(np.uint8)
