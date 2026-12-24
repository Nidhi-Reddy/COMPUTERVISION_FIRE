"""Real-weather-style image corruptions (fog, night, rain, glare, haze).

Used two ways: (1) as TRAINING augmentation for the weather-robust model and
(2) to build a corrupted copy of the TEST set for robustness evaluation.
The test corruptions use a fixed seed per image so every model sees identical inputs.
These are SYNTHETIC corruptions and are labelled as such in every report.
"""
from __future__ import annotations
import numpy as np
import cv2

CONDITIONS = ["clean", "fog", "night", "rain", "glare", "haze"]


def _rng(seed):
    return np.random.default_rng(seed)


def fog(img: np.ndarray, rng, strength=None) -> np.ndarray:
    h, w = img.shape[:2]
    s = strength if strength is not None else rng.uniform(0.35, 0.65)
    # depth-like gradient (top of frame = further away = more fog) + low-frequency noise
    grad = np.linspace(1.0, 0.45, h)[:, None] * np.ones((1, w))
    noise = cv2.resize(rng.random((max(h // 32, 2), max(w // 32, 2))).astype(np.float32), (w, h))
    t = np.clip(s * (0.7 * grad + 0.3 * noise), 0, 0.9)[..., None]
    airlight = rng.uniform(200, 240)
    return (img * (1 - t) + airlight * t).astype(np.uint8)


def night(img: np.ndarray, rng, strength=None) -> np.ndarray:
    g = strength if strength is not None else rng.uniform(0.15, 0.35)
    out = img.astype(np.float32) / 255.0
    out = np.power(out, 1.6) * g * 255.0           # gamma + exposure drop
    out[..., 2] *= 0.85                            # cooler tint (RGB order: blue last)
    out += rng.normal(0, 6, out.shape)             # sensor noise
    return np.clip(out, 0, 255).astype(np.uint8)


def rain(img: np.ndarray, rng, strength=None) -> np.ndarray:
    h, w = img.shape[:2]
    n = int((strength or rng.uniform(0.6, 1.0)) * h * w / 300)
    layer = np.zeros((h, w), np.float32)
    xs, ys = rng.integers(0, w, n), rng.integers(0, h, n)
    length, angle = rng.integers(8, 18), rng.uniform(-0.3, 0.3)
    for x, y in zip(xs, ys):
        x2, y2 = int(x + length * angle), int(y + length)
        cv2.line(layer, (int(x), int(y)), (x2, y2), 1.0, 1)
    layer = cv2.GaussianBlur(layer, (3, 3), 0)[..., None]
    out = img.astype(np.float32) * 0.85 + 30          # overcast dimming
    out = out * (1 - 0.6 * layer) + 220 * 0.6 * layer
    out = cv2.GaussianBlur(out, (3, 3), 0)            # wet-lens softness
    return np.clip(out, 0, 255).astype(np.uint8)


def glare(img: np.ndarray, rng, strength=None) -> np.ndarray:
    h, w = img.shape[:2]
    cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.0, 0.4) * h
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(h, w)
    s = strength if strength is not None else rng.uniform(0.5, 0.9)
    flare = (s * np.exp(-(r ** 2) / 0.05))[..., None]
    out = img.astype(np.float32) * rng.uniform(1.1, 1.35)   # over-exposure
    out = out * (1 - flare) + np.array([255, 245, 220]) * flare
    return np.clip(out, 0, 255).astype(np.uint8)


def haze(img: np.ndarray, rng, strength=None) -> np.ndarray:
    s = strength if strength is not None else rng.uniform(0.35, 0.55)
    gray = img.mean(axis=2, keepdims=True)
    out = img * (1 - s) + (0.5 * gray + 0.5 * 170) * s        # low contrast, desaturated
    return np.clip(out, 0, 255).astype(np.uint8)


FUNCS = {"fog": fog, "night": night, "rain": rain, "glare": glare, "haze": haze}


def apply(img_rgb: np.ndarray, condition: str, seed: int | None = None) -> np.ndarray:
    if condition == "clean":
        return img_rgb
    return FUNCS[condition](img_rgb, _rng(seed))


def random_weather(img_rgb: np.ndarray, rng: np.random.Generator, p: float = 0.5) -> np.ndarray:
    """Training augmentation: with probability p apply one random condition."""
    if rng.random() > p:
        return img_rgb
    c = rng.choice(list(FUNCS))
    return FUNCS[c](img_rgb, rng)
