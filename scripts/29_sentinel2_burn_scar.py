"""Upgrade 5b: burn-scar validation with Sentinel-2 (dNBR). For a fire, finds the clearest Sentinel-2 L2A scenes before
and after the fire (Earth Search STAC, AWS open data, Copernicus licence), computes NBR = (B08 - B12) / (B08 + B12)
on a window around the fire, dNBR = NBR_pre - NBR_post, and a burn mask dNBR > 0.27 (moderate-high severity,
Key & Benson 2006). With --sim_npz it compares the mask with a simulated burnt area (IoU, precision, recall) on the
same 100 m grid.  NOT RUN in the build sandbox (earth-search.aws.element84.com not reachable there).
  python scripts/29_sentinel2_burn_scar.py --lat 11.48 --lon 76.60 --fire_date 2026-04-19 --out results/burnscar_2026-04-19.npz
"""
import argparse, json
import numpy as np, requests, rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from rasterio.enums import Resampling

ap = argparse.ArgumentParser(); ap.add_argument("--lat", type=float, required=True); ap.add_argument("--lon", type=float, required=True)
ap.add_argument("--fire_date", required=True); ap.add_argument("--days", type=int, default=30); ap.add_argument("--half_km", type=float, default=3.2)
ap.add_argument("--max_cloud", type=float, default=20); ap.add_argument("--out", default="results/burnscar.npz"); ap.add_argument("--sim_npz")
ap.add_argument("--stac", default="https://earth-search.aws.element84.com/v1/search"); a = ap.parse_args()
import datetime as dt
d0 = dt.date.fromisoformat(a.fire_date); dl = a.half_km / 111.0; dlo = dl / np.cos(np.radians(a.lat))
bbox = [a.lon - dlo, a.lat - dl, a.lon + dlo, a.lat + dl]


def best(start, end):
    q = dict(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{start}T00:00:00Z/{end}T23:59:59Z", limit=50,
             query={"eo:cloud_cover": {"lt": a.max_cloud}})
    items = requests.post(a.stac, json=q, timeout=60).json()["features"]
    if not items: raise SystemExit(f"no clear Sentinel-2 scene {start}..{end}")
    return min(items, key=lambda i: i["properties"]["eo:cloud_cover"])


def nbr(item, size=64):
    out = []
    for band in ("nir", "swir22"):
        with rasterio.open(item["assets"][band]["href"]) as src:
            b = transform_bounds("EPSG:4326", src.crs, *bbox)
            out.append(src.read(1, window=from_bounds(*b, src.transform), out_shape=(size, size), resampling=Resampling.average).astype(float))
    n, s = out; return (n - s) / np.maximum(n + s, 1e-6)


pre = best(d0 - dt.timedelta(days=a.days), d0 - dt.timedelta(days=1)); post = best(d0 + dt.timedelta(days=1), d0 + dt.timedelta(days=a.days))
dnbr = nbr(pre) - nbr(post); mask = dnbr > 0.27
res = dict(pre=pre["id"], post=post["id"], burnt_ha=int(mask.sum()), threshold=0.27)
if a.sim_npz:
    sim = np.load(a.sim_npz)["burnt"].astype(bool)
    inter = (sim & mask).sum(); res.update(iou=float(inter / max((sim | mask).sum(), 1)), precision=float(inter / max(sim.sum(), 1)), recall=float(inter / max(mask.sum(), 1)))
np.savez_compressed(a.out, dnbr=dnbr, mask=mask, bbox=bbox); print(json.dumps(res, indent=1))
