"""Camera and drone geometry: plume distance/height from one camera (terrain ray-casting on Copernicus DEM),
multi-camera triangulation with an uncertainty ellipse, and drone pixel -> ground projection.
Conventions: bearings/azimuths in degrees clockwise from north; image x to the right, y down; pinhole camera."""
from __future__ import annotations
import math
import numpy as np

R_EARTH = 6371000.0
K_REFR = 0.13                                     # standard atmospheric refraction coefficient


def destination(lat, lon, bearing_deg, dist_m):
    d = dist_m / R_EARTH; p1, l1, t = map(math.radians, (lat, lon, bearing_deg))
    p2 = math.asin(math.sin(p1) * math.cos(d) + math.cos(p1) * math.sin(d) * math.cos(t))
    l2 = l1 + math.atan2(math.sin(t) * math.sin(d) * math.cos(p1), math.cos(d) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), (math.degrees(l2) + 540) % 360 - 180


def pixel_angles(x, y, w, h, hfov_deg, vfov_deg=None):
    """Horizontal and vertical angle (deg) of pixel (x, y) from the optical axis (right +, up +)."""
    vfov_deg = vfov_deg or math.degrees(2 * math.atan(math.tan(math.radians(hfov_deg) / 2) * h / w))
    fx = (w / 2) / math.tan(math.radians(hfov_deg) / 2); fy = (h / 2) / math.tan(math.radians(vfov_deg) / 2)
    return math.degrees(math.atan((x - w / 2) / fx)), math.degrees(math.atan((h / 2 - y) / fy))


def pixel_ray(x, y, w, h, yaw_deg, pitch_deg, hfov_deg, vfov_deg=None, roll_deg=0.0):
    """Unit viewing ray (east, north, up) of pixel (x, y) for a pinhole camera pointing at yaw (deg from north) and
    pitch (deg above horizon; -90 = straight down), with optional roll. Full 3-D rotation, valid at any pitch."""
    vfov_deg = vfov_deg or math.degrees(2 * math.atan(math.tan(math.radians(hfov_deg) / 2) * h / w))
    xn = (x - w / 2) / ((w / 2) / math.tan(math.radians(hfov_deg) / 2)); yn = (y - h / 2) / ((h / 2) / math.tan(math.radians(vfov_deg) / 2))
    ps, th = math.radians(yaw_deg), math.radians(pitch_deg)
    f = np.array([math.sin(ps) * math.cos(th), math.cos(ps) * math.cos(th), math.sin(th)])
    r = np.array([math.cos(ps), -math.sin(ps), 0.0]); u = np.cross(r, f)
    if roll_deg:
        a = math.radians(roll_deg); r, u = r * math.cos(a) + u * math.sin(a), u * math.cos(a) - r * math.sin(a)
    v = f + xn * r - yn * u; return v / np.linalg.norm(v)


def ray_az_el(v):
    return math.degrees(math.atan2(v[0], v[1])) % 360, math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))


class DEMSampler:
    """Copernicus DEM GLO-30 elevations at arbitrary points (windowed HTTP reads, tiles cached in memory)."""
    def __init__(self):
        self._tiles = {}

    def __call__(self, lats, lons):
        import rasterio
        from .aoi import _dem_tiles
        out = np.full(len(lats), np.nan)
        keys = [(math.floor(a), math.floor(o)) for a, o in zip(lats, lons)]
        for key in set(keys):
            if key not in self._tiles:
                url = _dem_tiles([key[1] + 0.5], [key[0] + 0.5])[0]
                try:
                    src = rasterio.open(url); self._tiles[key] = (src, src.read(1, out_shape=(src.height, src.width)))
                except Exception:
                    self._tiles[key] = None
            t = self._tiles[key]
            if t is None: continue
            src, arr = t; idx = [i for i, k in enumerate(keys) if k == key]
            for i in idx:
                r, c = src.index(lons[i], lats[i]); r = min(max(r, 0), arr.shape[0] - 1); c = min(max(c, 0), arr.shape[1] - 1)
                out[i] = arr[r, c]
        return out


def plume_from_camera(cam_lat, cam_lon, cam_ground_m, mast_m, heading_deg, tilt_deg, hfov_deg, img_w, img_h,
                      x_base, y_base, y_top=None, vfov_deg=None, dem=None, max_km=40.0, step_m=30.0):
    """Distance to the smoke base by intersecting the viewing ray with the terrain, and plume height above the ground
    at that point. The base pixel must be where the plume meets the ground/ridge. dem: callable(lats, lons) -> m;
    None = flat ground at the camera's ground elevation. Returns dict or None when the ray never hits the ground."""
    az, el = ray_az_el(pixel_ray(x_base, y_base, img_w, img_h, heading_deg, tilt_deg, hfov_deg, vfov_deg)); el = math.radians(el)
    z0 = cam_ground_m + mast_m
    d = np.arange(step_m, max_km * 1000, step_m)
    ray = z0 + d * math.tan(el) - (1 - K_REFR) * d ** 2 / (2 * R_EARTH)
    pts = [destination(cam_lat, cam_lon, az, x) for x in d]
    ground = dem(np.array([p[0] for p in pts]), np.array([p[1] for p in pts])) if dem else np.full(len(d), cam_ground_m)
    hit = np.where(np.nan_to_num(ray - ground, nan=1e9) <= 0)[0]
    if not len(hit): return None
    i = hit[0]; dist = float(d[i]); lat, lon = pts[i]
    out = dict(lat=lat, lon=lon, distance_km=dist / 1000, bearing_deg=az, ground_elev_m=float(ground[i]),
               method="terrain ray-cast (Copernicus DEM)" if dem else "flat ground")
    if y_top is not None:
        _, elt = ray_az_el(pixel_ray(x_base, y_top, img_w, img_h, heading_deg, tilt_deg, hfov_deg, vfov_deg))
        z_top = z0 + dist * math.tan(math.radians(elt)) - (1 - K_REFR) * dist ** 2 / (2 * R_EARTH)
        out["plume_top_agl_m"] = float(z_top - ground[i])
    return out


def triangulate(obs, default_sigma_deg=2.0):
    """obs: list of dict(lat, lon, bearing_deg[, sigma_deg]) from >= 2 cameras looking at the same smoke.
    Weighted least squares on a local tangent plane (east, north): each bearing is a line; residual = perpendicular
    distance, weight 1/(sigma * range)^2, iterated. Returns lat, lon, covariance-based 95% ellipse and ranges."""
    lat0 = np.mean([o["lat"] for o in obs]); lon0 = np.mean([o["lon"] for o in obs]); kx = math.cos(math.radians(lat0)) * R_EARTH * math.pi / 180
    ky = R_EARTH * math.pi / 180
    P = np.array([[(o["lon"] - lon0) * kx, (o["lat"] - lat0) * ky] for o in obs])
    U = np.array([[math.sin(math.radians(o["bearing_deg"])), math.cos(math.radians(o["bearing_deg"]))] for o in obs])
    Nn = np.stack([U[:, 1], -U[:, 0]], 1)                      # unit normals of the bearing lines
    sig = np.radians([o.get("sigma_deg", default_sigma_deg) for o in obs]); rng_ = np.full(len(obs), 10000.0)
    for _ in range(5):
        w = 1 / (sig * rng_) ** 2
        A = (Nn * w[:, None]).T @ Nn; b = (Nn * w[:, None]).T @ np.einsum("ij,ij->i", Nn, P)
        if np.linalg.cond(A) > 1e10: return None                # parallel bearings
        X = np.linalg.solve(A, b); rng_ = np.maximum(np.linalg.norm(X - P, axis=1), 50.0)
    ahead = np.einsum("ij,ij->i", X - P, U) > 0
    C = np.linalg.inv(A); ev, V = np.linalg.eigh(C); s = math.sqrt(5.991)          # chi2(2) 95%
    ang = math.degrees(math.atan2(V[0, 1], V[1, 1])) % 180
    return dict(lat=float(lat0 + X[1] / ky), lon=float(lon0 + X[0] / kx), ellipse_major_m=float(s * math.sqrt(ev[1])), ellipse_minor_m=float(s * math.sqrt(ev[0])),
                ellipse_orientation_deg=ang, ranges_km=(rng_ / 1000).round(2).tolist(), all_in_front=bool(ahead.all()),
                rms_miss_m=float(np.sqrt(np.mean((np.einsum("ij,ij->i", Nn, X - P)) ** 2))))


def drone_pixel_to_ground(lat, lon, alt_agl_m, yaw_deg, pitch_deg, hfov_deg, img_w, img_h, x, y, vfov_deg=None, roll_deg=0.0):
    """Project an image pixel to the ground (flat, at take-off level). pitch: gimbal pitch, -90 = straight down,
    0 = horizon. Returns (lat, lon, slant_m) or None if the pixel ray does not reach the ground."""
    v = pixel_ray(x, y, img_w, img_h, yaw_deg, pitch_deg, hfov_deg, vfov_deg, roll_deg)
    if v[2] >= -0.01: return None
    t = alt_agl_m / -v[2]; e, n = t * v[0], t * v[1]
    return lat + n / 110574.0, lon + e / (111320.0 * math.cos(math.radians(lat))), float(t)


def drone_gsd_m(alt_agl_m, hfov_deg, img_w, pitch_deg=-90.0):
    """Ground sampling distance (m/pixel) at the image centre."""
    dep = max(-pitch_deg, 1.0); slant = alt_agl_m / math.sin(math.radians(dep))
    return 2 * slant * math.tan(math.radians(hfov_deg) / 2) / img_w


def parse_srt(text):
    """DJI flight-log subtitles (.SRT) -> list of dict(t_s, lat, lon, rel_alt, abs_alt[, yaw, pitch]).
    Handles both '[latitude: ..] [longitude: ..] [rel_alt: .. abs_alt: ..]' and 'GPS(lon,lat,alt)' formats."""
    import re
    out = []
    for blk in re.split(r"\n\s*\n", text.strip()):
        tm = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->", blk)
        t = int(tm[1]) * 3600 + int(tm[2]) * 60 + int(tm[3]) + int(tm[4]) / 1000 if tm else len(out)
        g = lambda k: (re.search(rf"{k}\s*:\s*(-?[\d.]+)", blk) or [None, None])[1]
        la, lo = g("latitude"), g("longitude")
        if la is None:
            m = re.search(r"GPS\s*\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)", blk)
            if m: lo, la = m[1], m[2]; rel = m[3]
            else: continue
        else:
            rel = g("rel_alt")
        rec = dict(t_s=t, lat=float(la), lon=float(lo), rel_alt=float(rel) if rel else None, abs_alt=float(g("abs_alt")) if g("abs_alt") else None)
        for k in ("gb_yaw", "gb_pitch", "gb_roll", "flight_yaw"):
            if g(k) is not None: rec[k] = float(g(k))
        out.append(rec)
    return out


def exif_telemetry(jpeg_bytes):
    """GPS position/altitude and DJI gimbal angles (XMP) from a drone photo, when present."""
    import io, re
    from PIL import Image, ExifTags
    im = Image.open(io.BytesIO(jpeg_bytes)); ex = im.getexif(); gps = ex.get_ifd(0x8825) if ex else {}
    out = {}
    if gps:
        def deg(v, ref):
            d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600; return -d if ref in ("S", "W") else d
        T = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps.items()}
        if "GPSLatitude" in T: out["lat"] = deg(T["GPSLatitude"], T.get("GPSLatitudeRef", "N")); out["lon"] = deg(T["GPSLongitude"], T.get("GPSLongitudeRef", "E"))
        if "GPSAltitude" in T: out["abs_alt"] = float(T["GPSAltitude"])
    xmp = jpeg_bytes[:200000].decode("latin1", "ignore")
    for k in ("RelativeAltitude", "GimbalYawDegree", "GimbalPitchDegree", "GimbalRollDegree", "FlightYawDegree"):
        m = re.search(rf'drone-dji:{k}="([-+\d.]+)"', xmp)
        if m: out[k] = float(m[1])
    return out


def plume_pixels(seg=None, boxes=(), shape=None):
    """Image points for ranging: base = lowest point of the fire/smoke region (where it meets the ground),
    top = highest smoke pixel above it. Uses segmentation masks when available, else detector boxes.
    Returns (x_base, y_base, y_top) in pixels or None."""
    if seg is not None:
        m = seg["fire_mask"] | seg["smoke_mask"]
        if m.sum() >= 20:
            ys, xs = np.where(m); yb = int(np.percentile(ys, 99)); sel = ys >= yb - max(3, m.shape[0] // 50)
            xb = float(np.median(xs[sel])); band = np.abs(xs - xb) < m.shape[1] * 0.15
            return xb, float(yb), float(np.percentile(ys[band], 1))
    if boxes:
        b = max(boxes, key=lambda b: (b["xyxy"][2] - b["xyxy"][0]) * (b["xyxy"][3] - b["xyxy"][1]))
        sm = [x for x in boxes if x["cls"] == "smoke"]; top = min(x["xyxy"][1] for x in (sm or [b]))
        return (b["xyxy"][0] + b["xyxy"][2]) / 2, float(max(x["xyxy"][3] for x in boxes)), float(top)
    return None


def bearing_line(lat, lon, bearing_deg, length_km=15.0, n=30):
    pts = [destination(lat, lon, bearing_deg, length_km * 1000 * i / (n - 1)) for i in range(n)]
    return [p[0] for p in pts], [p[1] for p in pts]


def ellipse_points(t, n=60):
    """Lat/lon polygon of a triangulate() 95% ellipse."""
    a, b, th = t["ellipse_major_m"], t["ellipse_minor_m"], math.radians(t["ellipse_orientation_deg"])
    out = []
    for k in range(n + 1):
        u = 2 * math.pi * k / n; x, y = a * math.cos(u), b * math.sin(u)        # along major / minor
        e, nn = x * math.sin(th) + y * math.cos(th), x * math.cos(th) - y * math.sin(th)   # major axis at bearing th
        out.append((t["lat"] + nn / 111320.0, t["lon"] + e / (111320.0 * math.cos(math.radians(t["lat"])))))
    return [p[0] for p in out], [p[1] for p in out]


def drone_mask_footprint(mask, lat, lon, alt_agl_m, yaw_deg, pitch_deg, hfov_deg, vfov_deg=None, grid=32):
    """Ground area (ha) and centroid of a binary image mask seen from a drone (flat ground at take-off level).
    The image is divided into grid x grid cells; each cell's corners are projected and its ground area is
    weighted by the fraction of mask pixels in it (handles oblique views, unlike a single GSD)."""
    H, W = mask.shape; kx = math.cos(math.radians(lat)) * 111320.0; ky = 110574.0
    xs = np.linspace(0, W, grid + 1); ys = np.linspace(0, H, grid + 1)
    C = np.full((grid + 1, grid + 1, 2), np.nan)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            r = drone_pixel_to_ground(lat, lon, alt_agl_m, yaw_deg, pitch_deg, hfov_deg, W, H, x, y, vfov_deg)
            if r and r[2] < 20 * alt_agl_m: C[i, j] = ((r[1] - lon) * kx, (r[0] - lat) * ky)
    area = 0.0; cx = cy = wsum = 0.0; skipped = 0.0
    for i in range(grid):
        for j in range(grid):
            f = mask[int(ys[i]):int(ys[i + 1]), int(xs[j]):int(xs[j + 1])].mean()
            if f <= 0: continue
            q = np.array([C[i, j], C[i, j + 1], C[i + 1, j + 1], C[i + 1, j]])
            if np.isnan(q).any(): skipped += f; continue
            a = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1))) * f
            area += a; cx += a * q[:, 0].mean(); cy += a * q[:, 1].mean(); wsum += a
    if wsum == 0: return dict(area_ha=0.0, lat=None, lon=None, beyond_horizon_frac=float(skipped))
    return dict(area_ha=area / 1e4, lat=lat + cy / wsum / ky, lon=lon + cx / wsum / kx, beyond_horizon_frac=float(skipped / max(mask.mean() * grid * grid, 1e-9)))
