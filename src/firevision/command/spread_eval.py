"""Shared code for validating / calibrating the spread simulator against REAL later satellite detections
(VIIRS archive overpass pairs 10-14 h apart, ERA5 weather). Used by scripts/27 and scripts/30."""
from __future__ import annotations
import glob, json, math, time, copy
from pathlib import Path
import numpy as np, pandas as pd, requests
from firevision.command import aoi as aoi_mod, incident as inc_mod, satellite
from firevision.firms import haversine_km

ROOT = Path(__file__).resolve().parents[3]
WX_CACHE = ROOT / "data" / "cache_era5"


def find_events(min_hs=3):
    D = pd.read_csv(glob.glob(str(ROOT / "data/firms_archive/*.csv"))[0])
    D["t"] = pd.to_datetime(D.acq_date + " " + D.acq_time.astype(str).str.zfill(4), format="%Y-%m-%d %H%M"); D["ov"] = D.t.dt.floor("h")
    ovs = sorted(D.ov.unique()); ev = []
    for i, o0 in enumerate(ovs):
        h0 = D[D.ov == o0].reset_index(drop=True)
        if len(h0) < min_hs: continue
        for o1 in ovs[i + 1:i + 4]:
            dt_h = (o1 - o0) / np.timedelta64(1, "h")
            if not 10 <= dt_h <= 14: continue
            h1 = D[D.ov == o1].reset_index(drop=True)
            for c in satellite.incidents(h0).itertuples():
                if c.n_hotspots < min_hs: continue
                m0 = [haversine_km(c.lat, c.lon, y, x) < 3 for y, x in zip(h0.latitude, h0.longitude)]
                m1 = [haversine_km(c.lat, c.lon, y, x) < 5 for y, x in zip(h1.latitude, h1.longitude)]
                if sum(m1) >= min_hs:
                    ev.append(dict(t0=pd.Timestamp(o0), t1=pd.Timestamp(o1), dt_h=float(dt_h), lat=float(c.lat), lon=float(c.lon), h0=h0[m0], h1=h1[m1]))
    return ev


def nasa_power(lat, lon, t0, hours):
    """Fallback hourly weather: NASA POWER (MERRA-2 based, public domain), UTC. Same column names as ERA5 output."""
    a = (t0 - pd.Timedelta(hours=1)).strftime("%Y%m%d"); b = (t0 + pd.Timedelta(hours=hours + 2)).strftime("%Y%m%d")
    r = requests.get("https://power.larc.nasa.gov/api/temporal/hourly/point", timeout=60, params=dict(
        parameters="WS10M,WD10M,T2M,RH2M", community="RE", latitude=lat, longitude=lon, start=a, end=b, format="JSON", **{"time-standard": "UTC"})).json()
    P = r["properties"]["parameter"]; keys = sorted(P["WS10M"])
    return dict(time=[f"{k[:4]}-{k[4:6]}-{k[6:8]}T{k[8:10]}:00" for k in keys], wind_speed_10m=[P["WS10M"][k] for k in keys],
                wind_direction_10m=[P["WD10M"][k] for k in keys], temperature_2m=[P["T2M"][k] for k in keys],
                relative_humidity_2m=[P["RH2M"][k] for k in keys], source="NASA POWER")


def era5(lat, lon, t0, hours):
    WX_CACHE.mkdir(parents=True, exist_ok=True)
    f = WX_CACHE / f"{lat:.2f}_{lon:.2f}_{t0:%Y%m%d%H}.json"
    if f.exists():
        w = pd.DataFrame(json.load(open(f)))
    elif f.with_suffix(".power.json").exists():
        w = pd.DataFrame(json.load(open(f.with_suffix(".power.json"))))
    else:
        for attempt in range(6):
            try:
                r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=15, params=dict(
                    latitude=lat, longitude=lon, start_date=(t0 - pd.Timedelta(hours=1)).strftime("%Y-%m-%d"),
                    end_date=(t0 + pd.Timedelta(hours=hours + 2)).strftime("%Y-%m-%d"),
                    hourly="wind_speed_10m,wind_direction_10m,temperature_2m,relative_humidity_2m", wind_speed_unit="ms", timezone="GMT")).json()
                if "hourly" not in r: raise RuntimeError(str(r)[:150])
                json.dump(r["hourly"], open(f, "w")); w = pd.DataFrame(r["hourly"]); break
            except Exception as ex:
                print("  weather retry", attempt, str(ex)[:100], flush=True)
                try:   # fall back to NASA POWER at once (archive quota exhausted, timeouts)
                    h = nasa_power(lat, lon, t0, hours); h.pop("source")
                    json.dump(h, open(f.with_suffix(".power.json"), "w")); w = pd.DataFrame(h); break
                except Exception as ex2:
                    print("  NASA POWER fallback failed", str(ex2)[:100], flush=True)
                time.sleep(20 * (attempt + 1))
        else:
            raise RuntimeError("Open-Meteo archive and NASA POWER unavailable")
    w["time"] = pd.to_datetime(w.time); return w.set_index("time")


def prepare(e, cfg, horizon_factor=1.5):
    """Grid, ignition cells, weather steps (to horizon_factor x dt), observed new-hotspot cells. None if unusable."""
    g, L, info = aoi_mod.build_aoi(round(e["lon"], 3), round(e["lat"], 3), cfg)
    ign = inc_mod.hotspot_cells(g, L, e["h0"]); ign = inc_mod.ignition_cells(L, ign, 1) if ign else []
    if not ign: return None
    n = int(round(e["dt_h"] * 6 * horizon_factor)); W = era5(e["lat"], e["lon"], e["t0"], e["dt_h"] * horizon_factor)
    steps = []
    for s in range(n):
        r = W.iloc[W.index.get_indexer([e["t0"] + pd.Timedelta(minutes=10 * s)], method="nearest")[0]]
        steps.append(dict(wind_ms=float(r.wind_speed_10m), wind_from_deg=float(r.wind_direction_10m), temp_c=float(r.temperature_2m), rh_pct=float(r.relative_humidity_2m)))
    H, Wd = L["burnable"].shape
    c0 = [g.cell_of_lonlat(x, y) for y, x in zip(e["h0"].latitude, e["h0"].longitude)]
    new = [(y, x) for y, x in zip(e["h1"].latitude, e["h1"].longitude)
           if min(haversine_km(y, x, y0, x0) for y0, x0 in zip(e["h0"].latitude, e["h0"].longitude)) > 0.5]
    c1 = [g.cell_of_lonlat(x, y) for y, x in new]; c1 = [(r, c) for r, c in c1 if 0 <= r < H and 0 <= c < Wd]
    if not c1: return None
    return dict(g=g, L=L, ign=ign, steps=steps, c0=c0, c1=c1, dt_min=e["dt_h"] * 60, n=n)


def calibrated_cfg(cfg, r0_mult=1.0, wind_mult=1.0):
    """Config with the wind coefficient scaled, plus the base-rate multiplier carried under '_r0_mult'.
    The base spread rate lives in the fuel LAYERS (built once per grid), so it is applied by scale_layers()."""
    c = copy.deepcopy(cfg)
    c["physics"]["wind_coeff"] = c["physics"]["wind_coeff"] * wind_mult
    c["_r0_mult"] = float(r0_mult)
    return c


def scale_layers(L, r0_mult=1.0):
    """Copy of the grid layers with the base spread rate of every fuel multiplied by r0_mult."""
    if r0_mult == 1.0: return L
    L2 = dict(L); L2["r0"] = L["r0"] * r0_mult; return L2


def simulate(P, cfg, reverse_wind=False):
    cfg = dict(cfg); r0m = cfg.pop("_r0_mult", 1.0)
    st = [dict(s, wind_from_deg=(s["wind_from_deg"] + 180) % 360) for s in P["steps"]] if reverse_wind else P["steps"]
    S = inc_mod.make_session(P["g"], scale_layers(P["L"], r0m), cfg, P["ign"], st, {"crew": 0, "engine": 0, "helicopter": 0}, "no_suppression")
    S.step(P["n"]); a = S.sim.state.arrival_min
    return np.where(np.isfinite(a), a, np.inf)


def scores(P, arr):
    """timing: median |log(arrival / dt)| at the new hotspots (arrival capped at 2 x dt; 0 = front exactly there at t1).
    reached: share of new hotspots reached by t1 (1-cell tolerance). skill: P(arrival earlier than at the same offset
    rotated by 90/180/270 deg). """
    from scipy.ndimage import minimum_filter
    H, W = arr.shape; dt = P["dt_min"]; a1 = minimum_filter(arr, size=3)      # 1-cell tolerance (VIIRS 375 m)
    t = np.array([min(a1[r, c], 2 * dt) for r, c in P["c1"]]); t = np.maximum(t, 10.0)
    timing = float(np.median(np.abs(np.log(t / dt)))); reached = float(np.mean(t <= dt))
    r0 = np.mean([p[0] for p in P["c0"]]); c0 = np.mean([p[1] for p in P["c0"]]); wins = []
    for r, c in P["c1"]:
        dy, dx = r - r0, c - c0; tt = arr[r, c]
        for k in (1, 2, 3):
            th = math.radians(90 * k); ry, rx = int(round(r0 + dy * math.cos(th) - dx * math.sin(th))), int(round(c0 + dy * math.sin(th) + dx * math.cos(th)))
            if 0 <= ry < H and 0 <= rx < W:
                tc = arr[ry, rx]; wins.append(0.5 if tt == tc else float(tt < tc))
    return dict(timing=timing, reached=reached, skill=float(np.mean(wins)) if wins else np.nan,
                area_at_t1_ha=int((arr <= dt).sum()))
