"""Satellite detection: NASA FIRMS active-fire hotspots -> fire incidents.

LIVE mode: VIIRS NRT (S-NPP, NOAA-20, NOAA-21) via the FIRMS area API and your MAP_KEY (last 1-5 days).
REPLAY mode (offline, for demos and teaching): the bundled real FIRMS VIIRS S-NPP archive for the Nilgiris box
76-77E, 11-12N (2013-01 to 2026-09), e.g. the April 2026 Nilgiris fires. Same code path after loading.
Hotspots closer than `link_km` are linked into one incident (single-linkage clustering).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
from firevision import firms

ARCHIVE = Path(__file__).resolve().parents[3] / "data" / "firms_archive"


def archive_days() -> pd.DataFrame:
    f = sorted(ARCHIVE.glob("*.csv"))
    if not f:
        return pd.DataFrame()
    d = pd.read_csv(f[0])
    return d


def replay(date: str, days: int = 1) -> pd.DataFrame:
    d = archive_days()
    if d.empty:
        return d
    t = pd.to_datetime(d.acq_date)
    end = pd.to_datetime(date)
    d = d[(t <= end) & (t > end - pd.Timedelta(days=days))].copy()
    d["source"] = "VIIRS_SNPP_SP (archive)"
    return d.reset_index(drop=True)


def live(lat, lon, radius_km, days, key=None) -> pd.DataFrame:
    return firms.hotspots(lat, lon, radius_km, days, sources=("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"), key=key)


def incidents(hs: pd.DataFrame, link_km: float = 2.0) -> pd.DataFrame:
    """Cluster hotspots into incidents. Columns: incident, n_hotspots, lat, lon, frp_total_mw, frp_max_mw,
    high_conf, first_seen, last_seen, extent_km."""
    if hs is None or len(hs) == 0:
        return pd.DataFrame(columns=["incident", "n_hotspots", "lat", "lon", "frp_total_mw", "frp_max_mw", "high_conf", "first_seen", "last_seen", "extent_km"])
    n = len(hs); lab = -np.ones(n, int); k = 0
    la, lo = hs.latitude.values, hs.longitude.values
    for i in range(n):
        if lab[i] >= 0:
            continue
        stack = [i]; lab[i] = k
        while stack:
            j = stack.pop()
            d = np.array([firms.haversine_km(la[j], lo[j], la[m], lo[m]) for m in range(n)])
            for m in np.where((d <= link_km) & (lab < 0))[0]:
                lab[m] = k; stack.append(m)
        k += 1
    hs = hs.assign(incident=lab)
    rows = []
    for g, x in hs.groupby("incident"):
        when = pd.to_datetime(x.acq_date.astype(str) + " " + x.acq_time.astype(int).astype(str).str.zfill(4), format="%Y-%m-%d %H%M", errors="coerce")
        ext = max([firms.haversine_km(a, b, c, d) for a, b in zip(x.latitude, x.longitude) for c, d in zip(x.latitude, x.longitude)] or [0])
        conf = x.confidence.astype(str).str.lower() if "confidence" in x else pd.Series([], dtype=str)
        rows.append(dict(incident=int(g), n_hotspots=len(x), lat=float(x.latitude.mean()), lon=float(x.longitude.mean()),
                         frp_total_mw=float(x.frp.sum()) if "frp" in x else np.nan, frp_max_mw=float(x.frp.max()) if "frp" in x else np.nan,
                         high_conf=int(conf.isin(["h", "high"]).sum()), first_seen=str(when.min()), last_seen=str(when.max()), extent_km=round(ext, 2)))
    return pd.DataFrame(rows).sort_values(["n_hotspots", "frp_total_mw"], ascending=False).reset_index(drop=True)
