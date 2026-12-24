"""NASA FIRMS satellite hotspot cross-check (optional; needs a free MAP_KEY).

Camera alerts are corroborated with VIIRS/MODIS active-fire detections near the camera.
The key is read from the FIRMS_MAP_KEY environment variable (or passed in); it is never stored.
API docs: https://firms.modaps.eosdis.nasa.gov/api/area/
"""
from __future__ import annotations
import io, math, os
import pandas as pd
import requests

SOURCES = ["VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT", "MODIS_NRT"]
URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{src}/{w},{s},{e},{n}/{days}"


def bbox(lat: float, lon: float, radius_km: float):
    dlat = radius_km / 111.0
    dlon = radius_km / (111.0 * max(math.cos(math.radians(lat)), 0.01))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(a))


def hotspots(lat: float, lon: float, radius_km: float = 25, days: int = 2,
             sources=("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT"), key: str | None = None, timeout=30) -> pd.DataFrame:
    key = key or os.environ.get("FIRMS_MAP_KEY", "")
    if not key:
        raise RuntimeError("Set FIRMS_MAP_KEY (free key: https://firms.modaps.eosdis.nasa.gov/api/map_key/)")
    w, s, e, n = bbox(lat, lon, radius_km)
    frames = []
    for src in sources:
        r = requests.get(URL.format(key=key, src=src, w=f"{w:.4f}", s=f"{s:.4f}", e=f"{e:.4f}", n=f"{n:.4f}", days=int(days)), timeout=timeout)
        r.raise_for_status()
        if r.text.strip().lower().startswith("invalid"):
            raise RuntimeError(f"FIRMS: {r.text.strip()[:120]}")
        df = pd.read_csv(io.StringIO(r.text))
        if len(df):
            df["source"] = src; frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp", "source", "dist_km"])
    df = pd.concat(frames, ignore_index=True)
    df["dist_km"] = [haversine_km(lat, lon, a, b) for a, b in zip(df.latitude, df.longitude)]
    return df[df.dist_km <= radius_km].sort_values("dist_km").reset_index(drop=True)


def corroborate(camera_alert: bool, hs: pd.DataFrame) -> str:
    """Plain-language fusion of camera evidence and satellite evidence."""
    sat = len(hs) > 0
    if camera_alert and sat:
        return f"CONFIRMED: camera alert and {len(hs)} satellite hotspot(s) within {hs.dist_km.max():.1f} km"
    if camera_alert:
        return "CAMERA ONLY: no satellite hotspot yet (small/early fires are often below satellite detection or between overpasses)"
    if sat:
        return f"SATELLITE ONLY: {len(hs)} hotspot(s) nearby but nothing visible to this camera; check other cameras/field team"
    return "NO EVIDENCE of fire from camera or satellite"
