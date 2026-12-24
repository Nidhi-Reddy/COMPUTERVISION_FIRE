"""Backbone registry and classifier wrappers (timm, ImageNet-style normalisation)."""
from __future__ import annotations
import numpy as np
import torch, torch.nn as nn, timm

# name -> (timm model id, extra kwargs). All weights are downloaded from the Hugging Face hub by timm.
BACKBONES = {
    "resnet50":       ("resnet50.a1_in1k", {}),
    "efficientnet_b0": ("efficientnet_b0.ra_in1k", {}),
    "convnext_tiny":  ("convnext_tiny.fb_in22k_ft_in1k", {}),
    "dinov2_vits14":  ("vit_small_patch14_dinov2.lvd142m", {"img_size": 224}),
}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(batch_uint8: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(batch_uint8)).float().div_(255.0)
    x = (x - torch.from_numpy(MEAN)) / torch.from_numpy(STD)
    return x.permute(0, 3, 1, 2).contiguous()


def make_backbone(name: str, pretrained: bool = True) -> nn.Module:
    mid, kw = BACKBONES[name]
    return timm.create_model(mid, pretrained=pretrained, num_classes=0, **kw)


class FireClassifier(nn.Module):
    """Backbone + 2-logit multi-label head (fire, smoke)."""
    def __init__(self, name: str, pretrained: bool = True, n_out: int = 2):
        super().__init__()
        self.name = name
        self.backbone = make_backbone(name, pretrained)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(self.backbone.num_features, n_out))

    def forward(self, x):
        return self.head(self.backbone(x))


class FusionClassifier(nn.Module):
    """Two (or more) backbones fine-tuned jointly; features concatenated before one head.
    This is the end-to-end version of the deployed 'concat' probe (ConvNeXt-T + DINOv2)."""
    def __init__(self, names, pretrained: bool = True, n_out: int = 2):
        super().__init__()
        self.names = list(names)
        self.backbones = nn.ModuleList([make_backbone(n, pretrained) for n in self.names])
        d = sum(b.num_features for b in self.backbones)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, n_out))

    def forward(self, x):
        return self.head(torch.cat([b(x) for b in self.backbones], 1))


def build_classifier(spec: str, pretrained: bool = True) -> nn.Module:
    """'convnext_tiny' -> FireClassifier; 'convnext_tiny+dinov2_vits14' -> FusionClassifier."""
    names = spec.split("+")
    return FireClassifier(names[0], pretrained) if len(names) == 1 else FusionClassifier(names, pretrained)


class RGBThermalNet(nn.Module):
    """Two-branch RGB + thermal (IR) fire classifier with gated attention fusion (FLAME 2 style paired frames).
    rgb branch: any timm backbone (3 ch); thermal branch: same family with 1-channel input (in_chans=1).
    A learned gate weights the two feature vectors per sample, so the model can lean on IR at night or in smoke
    and on RGB where IR is saturated. mode='rgb'|'ir'|'fusion' gives the three arms of the ablation."""
    def __init__(self, rgb="efficientnet_b0", ir="efficientnet_b0", pretrained=True, n_out=2, mode="fusion"):
        super().__init__()
        self.mode = mode
        mid_r, kw_r = BACKBONES[rgb]; mid_i, kw_i = BACKBONES[ir]
        self.rgb = timm.create_model(mid_r, pretrained=pretrained, num_classes=0, **kw_r)
        self.ir = timm.create_model(mid_i, pretrained=pretrained, num_classes=0, in_chans=1, **kw_i)
        dr, di = self.rgb.num_features, self.ir.num_features
        d = 256
        self.pr, self.pi = nn.Linear(dr, d), nn.Linear(di, d)
        self.gate = nn.Sequential(nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, 2))
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, n_out))

    def forward(self, x_rgb, x_ir):
        if self.mode == "rgb":
            return self.head(self.pr(self.rgb(x_rgb)))
        if self.mode == "ir":
            return self.head(self.pi(self.ir(x_ir)))
        fr, fi = self.pr(self.rgb(x_rgb)), self.pi(self.ir(x_ir))
        w = torch.softmax(self.gate(torch.cat([fr, fi], 1)), 1)
        self.last_gate = w.detach()
        return self.head(w[:, :1] * fr + w[:, 1:] * fi)
