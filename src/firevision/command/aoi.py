"""Build the 64 x 64 x 100 m simulation grid AT ANY detected fire location, on demand.

Observed inputs, read over HTTP with windowed COG reads (only the few hundred KB around the fire are fetched):
  - Copernicus DEM GLO-30 (AWS open data, s3://copernicus-dem-30m)  -> elevation, slope, aspect, hillshade
  - ESA WorldCover 2021 v200 10 m (AWS open data, CC BY 4.0)       -> land cover -> fuel classes (lookup = ESTIMATED)
Results are cached per location in data/aoi/. If the internet is unavailable, the bundled Nilgiris grid is used.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "aoi"
DEM_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
           "Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif")
WC_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{ns}{lat:02d}{ew}{lon:03d}_Map.tif"


def _dem_tiles(lons, lats):
    out = set()
    for lo in lons:
        for la in lats:
            a, o = math.floor(la), math.floor(lo)
            out.add(DEM_URL.format(ns="N" if a >= 0 else "S", lat=abs(a), ew="E" if o >= 0 else "W", lon=abs(o)))
    return sorted(out)


def _wc_tiles(lons, lats):
    out = set()
    for lo in lons:
        for la in lats:
            a, o = 3 * math.floor(la / 3), 3 * math.floor(lo / 3)
            out.add(WC_URL.format(ns="N" if a >= 0 else "S", lat=abs(a), ew="E" if o >= 0 else "W", lon=abs(o)))
    return sorted(out)


def _read(urls, grid, categorical):
    import rasterio
    from rasterio.merge import merge
    from rasterio.warp import reproject, Resampling, transform_bounds
    env = rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                       GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_TIMEOUT="60")
    with env:
        srcs = []
        for u in urls:
            try:
                srcs.append(rasterio.open("/vsicurl/" + u))
            except Exception:
                pass                     # e.g. ocean tile that does not exist
        if not srcs:
            raise RuntimeError("no raster tile available for this location")
        b = transform_bounds(grid.crs, srcs[0].crs, *grid.bounds(), densify_pts=21)
        pad = 5 * abs(srcs[0].res[0])
        arr, tr = merge(srcs, bounds=(b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad))
        src = arr[0].astype("float64")
        if srcs[0].nodata is not None:
            src[src == srcs[0].nodata] = np.nan
        dst = np.full(grid.shape, np.nan)
        reproject(src, dst, src_transform=tr, src_crs=srcs[0].crs, dst_transform=grid.transform, dst_crs=grid.crs,
                  resampling=Resampling.mode if categorical else Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
        for s in srcs:
            s.close()
    return dst


def _fill(a, default):
    if np.isnan(a).all():
        return np.full_like(a, default)
    from scipy import ndimage
    m = np.isnan(a)
    if m.any():
        idx = ndimage.distance_transform_edt(m, return_distances=False, return_indices=True)
        a = a[tuple(idx)]
    return a


def build_aoi(lon: float, lat: float, cfg: dict, name: str = "") -> tuple:
    """Return (GridSpec, layers, info) for a 6.4 x 6.4 km grid centred on lon/lat."""
    from fireline.grid import GridSpec
    from fireline import features
    CACHE.mkdir(parents=True, exist_ok=True)
    key = CACHE / f"aoi_{lat:.4f}_{lon:.4f}.npz"
    grid = GridSpec.from_config(cfg, lon, lat)
    if key.exists():
        z = np.load(key, allow_pickle=False)
        L = {k: z[k] for k in z.files if k not in ("grid", "info")}
        L["burnable"] = L["burnable"].astype(bool)
        return grid, L, json.loads(str(z["info"]))
    (w, s), (e, n) = grid.bounds_lonlat()[:2], grid.bounds_lonlat()[2:]
    elev = _fill(_read(_dem_tiles([w, e], [s, n]), grid, False), 0.0)
    lc = _fill(_read(_wc_tiles([w, e], [s, n]), grid, True), 10.0)
    slope, aspect = features.slope_aspect(elev, grid.cell_m)
    fuel = features.fuel_layers(lc, cfg["fuels"])
    built, exposure = features.exposure_layer(lc)
    hs = features.hillshade(elev, grid.cell_m)
    L = dict(elevation=elev, slope=slope, aspect=aspect, landcover=lc, hillshade=hs, built=built, exposure=exposure, **fuel)
    cls, cnt = np.unique(np.rint(lc).astype(int), return_counts=True)
    info = dict(name=name or f"{lat:.4f}N {lon:.4f}E", center=[lon, lat], epsg=grid.epsg, source="live: Copernicus DEM + ESA WorldCover",
                elevation_range_m=[float(elev.min()), float(elev.max())], slope_mean_deg=float(slope.mean()),
                landcover_cells={int(k): int(v) for k, v in zip(cls, cnt)}, burnable_fraction=float(fuel["burnable"].mean()),
                built_up_cells=int(built.sum()))
    np.savez_compressed(key, grid=json.dumps(grid.to_dict()), info=json.dumps(info), **L)
    return grid, L, info


def bundled_aoi(cfg):
    from fireline.data.build import load_grid
    grid, L = load_grid()
    lc = np.rint(L["landcover"]).astype(int); cls, cnt = np.unique(lc, return_counts=True)
    info = dict(name=cfg["aoi"]["name"] + " (bundled offline grid)", center=[cfg["aoi"]["center_lon"], cfg["aoi"]["center_lat"]],
                epsg=grid.epsg, source="bundled: Copernicus DEM + ESA WorldCover (pre-processed)",
                elevation_range_m=[float(L["elevation"].min()), float(L["elevation"].max())], slope_mean_deg=float(L["slope"].mean()),
                landcover_cells={int(k): int(v) for k, v in zip(cls, cnt)}, burnable_fraction=float(L["burnable"].mean()),
                built_up_cells=int(L["built"].sum()))
    return grid, L, info
