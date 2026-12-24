"""Real response resources: fire stations / depots, water points, helipads and roads.
Input: CSV (name, type, lat, lon[, capacity]) or GeoJSON (Points for facilities, LineStrings for roads; property 'type').
types: fire_station | depot | water_point | helipad | road.  Source: your forest department records, or OpenStreetMap via
scripts/28_fetch_osm_resources.py (ODbL, "© OpenStreetMap contributors").
They become grid layers used by the simulator: 'base' (units start and return there), 'water_point' (engines refill at
the nearest one) and 'road' (engines drive at road speed)."""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np, pandas as pd

TYPES = ("fire_station", "depot", "water_point", "helipad", "road")


def load(path_or_bytes, name="resources.csv") -> dict:
    """Returns dict(points=DataFrame[name,type,lat,lon,capacity], roads=list of [(lat, lon), ...])."""
    if isinstance(path_or_bytes, (str, Path)):
        name = str(path_or_bytes); raw = Path(path_or_bytes).read_bytes()
    else:
        raw = path_or_bytes
    if name.lower().endswith((".geojson", ".json")):
        gj = json.loads(raw); pts, roads = [], []
        for f in gj["features"]:
            t = (f.get("properties") or {}).get("type", ""); g = f["geometry"]
            if g["type"] == "Point":
                pts.append(dict(name=(f.get("properties") or {}).get("name", t), type=t, lat=g["coordinates"][1], lon=g["coordinates"][0],
                                capacity=(f.get("properties") or {}).get("capacity")))
            elif g["type"] in ("LineString", "MultiLineString"):
                lines = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
                roads += [[(y, x) for x, y in ln] for ln in lines]
        P = pd.DataFrame(pts, columns=["name", "type", "lat", "lon", "capacity"])
    else:
        import io
        P = pd.read_csv(io.BytesIO(raw)); P.columns = [c.strip().lower() for c in P.columns]
        if "capacity" not in P: P["capacity"] = None
        roads = []
    bad = set(P.type) - set(TYPES)
    if bad: raise ValueError(f"unknown resource types {bad}; use {TYPES}")
    return dict(points=P.reset_index(drop=True), roads=roads)


def to_layers(grid, L, res) -> dict:
    """Adds base / water_point / road layers (same shape as the grid). Points outside the 6.4 km grid are ignored for the
    simulation but are still listed with their distance."""
    H, W = L["burnable"].shape
    out = {k: np.zeros((H, W), np.uint8) for k in ("base", "water_point", "road")}
    for r_ in res["points"].itertuples():
        r, c = grid.cell_of_lonlat(r_.lon, r_.lat)
        if 0 <= r < H and 0 <= c < W:
            out["base" if r_.type in ("fire_station", "depot", "helipad") else "water_point"][r, c] = 1
    for line in res["roads"]:
        cells = [grid.cell_of_lonlat(x, y) for y, x in line]
        for (r1, c1), (r2, c2) in zip(cells[:-1], cells[1:]):
            n = int(max(abs(r2 - r1), abs(c2 - c1), 1))
            for t in np.linspace(0, 1, n + 1):
                r, c = int(round(r1 + t * (r2 - r1))), int(round(c1 + t * (c2 - c1)))
                if 0 <= r < H and 0 <= c < W: out["road"][r, c] = 1
    return {k: v for k, v in out.items() if v.any()}


def eta_table(res, fire_lat, fire_lon, cfg) -> pd.DataFrame:
    """Straight-line distance and an ESTIMATED response time from each facility to the fire
    (road distance ~ 1.4 x straight line; speeds from config). Replace with a routing engine for operations."""
    from firevision.firms import haversine_km
    rows = []
    for r in res["points"].itertuples():
        d = haversine_km(fire_lat, fire_lon, r.lat, r.lon)
        if r.type == "helipad":
            eta = d / cfg["agents"]["helicopter"]["speed_kmh"] * 60
        elif r.type == "water_point":
            eta = None
        else:
            eta = 1.4 * d / cfg["agents"]["engine"].get("road_speed_kmh", 40.0) * 60
        rows.append(dict(name=r.name, type=r.type, distance_km=round(d, 2), est_response_min=None if eta is None else round(eta + cfg["agents"]["dispatch_delay_min"], 0),
                         capacity=r.capacity))
    return pd.DataFrame(rows).sort_values("distance_km")
