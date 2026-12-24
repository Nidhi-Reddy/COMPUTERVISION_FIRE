"""Computer-vision measurements that turn a camera image / video into SIMULATION INPUTS.

Every quantity here is either (a) a model output (classifier probabilities, YOLO boxes) or (b) a transparent
image measurement (pixel fractions, optical flow). Conversions to physical quantities are HEURISTIC and labelled.

Image  -> P(fire), P(smoke), flame-pixel fraction, smoke-pixel fraction, flame brightness, fire boxes,
          horizontal position of the fire in the frame (for bearing), severity class -> initial fire radius.
Video  -> the same per frame, plus: fire/smoke area growth rate (%/min), smoke drift direction from dense
          optical flow (Farneback) inside smoke regions -> wind-direction evidence, temporal GRU alert.
Camera -> fire location: camera lat/lon + camera heading + horizontal field of view + estimated distance.
"""
from __future__ import annotations
import math
import numpy as np, cv2

FLAME_HSV = ((0, 80, 180), (40, 255, 255))     # hue 0-40 (red-yellow), saturated, bright


def flame_mask(img_rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, FLAME_HSV[0], FLAME_HSV[1]) > 0
    r, g, b = [img_rgb[..., i].astype(int) for i in range(3)]
    return m & (r > g) & (g >= b)                      # classic fire-colour rule (R > G > B)


def smoke_mask(img_rgb: np.ndarray, boxes) -> np.ndarray:
    """Grey, low-saturation, mid/high brightness pixels INSIDE detected smoke boxes (or whole frame if none)."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    grey = (hsv[..., 1] < 60) & (hsv[..., 2] > 90)
    roi = np.zeros(grey.shape, bool)
    sb = [b for b in boxes if b["cls"] == "smoke"]
    for b in sb:
        x1, y1, x2, y2 = map(int, b["xyxy"]); roi[y1:y2, x1:x2] = True
    return grey & roi if sb else np.zeros_like(grey)


def measure_image(img_rgb, probs: dict, boxes: list) -> dict:
    fm = flame_mask(img_rgb)
    # only count flame-coloured pixels when the classifier agrees there is fire (avoids sunsets/lamps)
    flame_frac = float(fm.mean()) if probs["fire"] >= 0.5 else 0.0
    sm = smoke_mask(img_rgb, boxes)
    smoke_frac = float(sm.mean())
    v = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)[..., 2]
    bright = float(v[fm].mean() / 255) if fm.any() and flame_frac > 0 else 0.0
    fire_boxes = [b for b in boxes if b["cls"] == "fire"] or [b for b in boxes if b["cls"] == "smoke"]
    H, W = img_rgb.shape[:2]
    if fire_boxes:
        b = max(fire_boxes, key=lambda b: b["conf"]); xc = (b["xyxy"][0] + b["xyxy"][2]) / 2 / W
    elif fm.any():
        xc = float(np.mean(np.where(fm)[1]) / W)
    else:
        xc = 0.5
    # severity index (0-1, heuristic): flames dominate, smoke adds, probability weights it
    sev = float(np.clip(probs["fire"] * (6 * flame_frac + 0.5 * bright) + 0.5 * probs["smoke"] * min(1, 4 * smoke_frac), 0, 1))
    cls = "none" if max(probs["fire"], probs["smoke"]) < 0.5 else ("small / early" if sev < 0.25 else ("established" if sev < 0.6 else "large / intense"))
    radius = {"none": 0, "small / early": 1, "established": 2, "large / intense": 3}[cls]
    return dict(p_fire=probs["fire"], p_smoke=probs["smoke"], flame_pixel_frac=flame_frac, smoke_pixel_frac=smoke_frac,
                flame_brightness=bright, n_fire_boxes=sum(b["cls"] == "fire" for b in boxes), n_smoke_boxes=sum(b["cls"] == "smoke" for b in boxes),
                fire_x_in_frame=float(xc), severity_index=sev, severity_class=cls, init_radius_cells=radius)


def area_from_nadir(flame_frac: float, ground_width_m: float, aspect_hw: float) -> float:
    """Drone / top-down image with a known ground footprint: burning-front area (ha) ~ flame pixels x footprint."""
    return flame_frac * ground_width_m * ground_width_m * aspect_hw / 1e4


def smoke_drift(prev_rgb, cur_rgb, mask=None):
    """Median dense optical flow (pixels/frame) inside the smoke/fire region; returns (dx, dy, n_pixels)."""
    a = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY); b = cv2.cvtColor(cur_rgb, cv2.COLOR_RGB2GRAY)
    s = 480 / max(a.shape); a = cv2.resize(a, None, fx=s, fy=s); b = cv2.resize(b, None, fx=s, fy=s)
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    if mask is not None and mask.any():
        m = cv2.resize(mask.astype(np.uint8), (a.shape[1], a.shape[0])) > 0
    else:
        m = np.linalg.norm(flow, axis=2) > 0.5
    if m.sum() < 30:
        return 0.0, 0.0, int(m.sum())
    return float(np.median(flow[..., 0][m]) / s), float(np.median(flow[..., 1][m]) / s), int(m.sum())


def drift_to_wind(dx_sum: float, heading_deg: float):
    """Horizontal smoke drift in the image -> wind direction EVIDENCE. A side-looking camera sees only the
    left/right component: drift to the right means smoke moves toward bearing heading+90, i.e. wind blows FROM
    heading-90 (and vice versa). Returns (wind_from_deg or None, text)."""
    if abs(dx_sum) < 3:
        return None, "no consistent horizontal smoke drift"
    to = (heading_deg + (90 if dx_sum > 0 else -90)) % 360
    frm = (to + 180) % 360
    return frm, f"smoke drifts toward {to:.0f}° (camera-{'right' if dx_sum > 0 else 'left'}) -> wind from ~{frm:.0f}° (lateral component only)"


def locate_from_camera(cam_lat, cam_lon, heading_deg, hfov_deg, x_in_frame, distance_km):
    """Fire position from camera pose: bearing = heading + (x - 0.5) * HFOV; point at `distance_km` along it."""
    brg = (heading_deg + (x_in_frame - 0.5) * hfov_deg) % 360
    d = distance_km / 6371.0; p1, l1, t = map(math.radians, (cam_lat, cam_lon, brg))
    p2 = math.asin(math.sin(p1) * math.cos(d) + math.cos(p1) * math.sin(d) * math.cos(t))
    l2 = l1 + math.atan2(math.sin(t) * math.sin(d) * math.cos(p1), math.cos(d) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), (math.degrees(l2) + 540) % 360 - 180, brg


def growth_rate(times_s, areas):
    """Relative growth of a measured area (fraction of frame) in %/min from a log-linear fit (needs >=3 nonzero)."""
    t = np.asarray(times_s, float); a = np.asarray(areas, float); ok = a > 1e-4
    if ok.sum() < 3 or np.ptp(t[ok]) <= 0:
        return None
    k = np.polyfit(t[ok] / 60.0, np.log(a[ok]), 1)[0]
    return float((math.exp(k) - 1) * 100)
