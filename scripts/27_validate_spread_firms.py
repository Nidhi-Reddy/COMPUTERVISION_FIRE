"""Upgrade 5: does the spread simulator point the fire the right way? Validation against LATER satellite detections.

Events: real VIIRS S-NPP fires in the bundled archive (76-77E, 11-12N, 2013-2026). For each fire cluster seen at an
overpass t0 (>= MIN_HS hotspots) that is seen again 10-14 h later (t1) within 5 km, the simulator starts from the t0
hotspots on a terrain+fuel grid built for that place (Copernicus DEM + ESA WorldCover) and runs to t1 with the REAL
hourly weather of that day (ERA5 via Open-Meteo archive), with NO suppression (we do not know what crews did).
Scored on the NEW t1 hotspots (> 500 m from every t0 hotspot = observed growth):
  directional skill  P(simulated arrival time at a new hotspot < arrival at the same offset rotated by 90/180/270 deg
                     around the t0 centroid). 0.5 = no directional skill (what an isotropic/circular model scores).
  direction error    angle between observed growth (t0 centroid -> new hotspots) and the simulated EARLY growth
                     direction (cells ignited in the first half of the burnt set).
  over-prediction    simulated burnt area at t1 (the run uses no suppression and is uncalibrated).
Comparison: the same simulation with the wind direction turned 180 deg (does the wind direction carry the skill?). Known limits: VIIRS sees only 2 overpasses a day and misses cool/smouldering fire; hotspots are not
perimeters; the 100 m grid is 6.4 km wide (fires leaving it are clipped).
  python scripts/27_validate_spread_firms.py --max_events 60
"""
import sys, json, glob, argparse, time, math
from pathlib import Path
import numpy as np, pandas as pd, requests
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from fireline.config import load_config
from fireline.sim.engine import BURNING
from firevision.command import aoi as aoi_mod, incident as inc_mod, satellite
from firevision.firms import haversine_km

ap = argparse.ArgumentParser(); ap.add_argument("--max_events", type=int, default=60); ap.add_argument("--min_hs", type=int, default=3)
a = ap.parse_args(); cfg = load_config(ROOT / "config" / "default.yaml")
D = pd.read_csv(glob.glob(str(ROOT / "data/firms_archive/*.csv"))[0])
D["t"] = pd.to_datetime(D.acq_date + " " + D.acq_time.astype(str).str.zfill(4), format="%Y-%m-%d %H%M")
D["ov"] = D.t.dt.floor("h")
ovs = sorted(D.ov.unique())
events = []
for i, o0 in enumerate(ovs):
    h0 = D[D.ov == o0].reset_index(drop=True)
    if len(h0) < a.min_hs: continue
    for o1 in ovs[i + 1:i + 4]:
        dt_h = (o1 - o0) / np.timedelta64(1, "h")
        if not 10 <= dt_h <= 14: continue
        h1 = D[D.ov == o1].reset_index(drop=True)
        for c in satellite.incidents(h0).itertuples():
            if c.n_hotspots < a.min_hs: continue
            m0 = [haversine_km(c.lat, c.lon, y, x) < 3 for y, x in zip(h0.latitude, h0.longitude)]
            m1 = [haversine_km(c.lat, c.lon, y, x) < 5 for y, x in zip(h1.latitude, h1.longitude)]
            if sum(m1) >= a.min_hs:
                events.append(dict(t0=o0, t1=o1, dt_h=dt_h, lat=c.lat, lon=c.lon, h0=h0[m0], h1=h1[m1]))
print("candidate events:", len(events), flush=True)
events = events[:a.max_events]


_WX = {}


def era5(lat, lon, t0, hours):
    key = (round(lat, 2), round(lon, 2), str(t0))
    if key in _WX: return _WX[key]
    for attempt in range(6):
        try:
            return _WX.setdefault(key, _era5(lat, lon, t0, hours))
        except Exception as ex:
            print("  weather retry", attempt, str(ex)[:120], flush=True); time.sleep(20 * (attempt + 1))
    raise RuntimeError("Open-Meteo archive unavailable")


def _era5(lat, lon, t0, hours):
    d0, d1 = (t0 - pd.Timedelta(hours=1)).strftime("%Y-%m-%d"), (t0 + pd.Timedelta(hours=hours + 2)).strftime("%Y-%m-%d")
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=30, params=dict(latitude=lat, longitude=lon, start_date=d0, end_date=d1,
                     hourly="wind_speed_10m,wind_direction_10m,temperature_2m,relative_humidity_2m", wind_speed_unit="ms", timezone="GMT")).json()
    if "hourly" not in r: raise RuntimeError(str(r)[:200])
    r = r["hourly"]
    w = pd.DataFrame(r); w["time"] = pd.to_datetime(w.time); return w.set_index("time")


def angle(dy, dx):  # bearing (deg from north) of a (north, east) vector
    return math.degrees(math.atan2(dx, dy)) % 360


def ang_diff(a_, b_):
    return abs((a_ - b_ + 180) % 360 - 180)


rows = []
for k, e in enumerate(events):
    t_start = time.time()
    try:
        g, L, info = aoi_mod.build_aoi(round(e["lon"], 3), round(e["lat"], 3), cfg)
    except Exception as ex:
        print("AOI failed", ex); continue
    ign = inc_mod.hotspot_cells(g, L, e["h0"]); ign = inc_mod.ignition_cells(L, ign, 1) if ign else []
    if not ign: continue
    n = int(round(e["dt_h"] * 6))
    W = era5(e["lat"], e["lon"], e["t0"], e["dt_h"])
    steps = []
    for s in range(n):
        r = W.iloc[W.index.get_indexer([e["t0"] + pd.Timedelta(minutes=10 * s)], method="nearest")[0]]
        steps.append(dict(wind_ms=float(r.wind_speed_10m), wind_from_deg=float(r.wind_direction_10m), temp_c=float(r.temperature_2m), rh_pct=float(r.relative_humidity_2m)))
    res = {}
    for tag, st_ in (("sim", steps), ("sim_wind_reversed", [dict(s, wind_from_deg=(s["wind_from_deg"] + 180) % 360) for s in steps])):
        S = inc_mod.make_session(g, L, cfg, ign, st_, {"crew": 0, "engine": 0, "helicopter": 0}, "no_suppression")
        S.step(n); res[tag] = np.where(np.isfinite(S.sim.state.arrival_min), S.sim.state.arrival_min, np.inf)
    H, Wd = L["burnable"].shape
    c0 = [g.cell_of_lonlat(x, y) for y, x in zip(e["h0"].latitude, e["h0"].longitude)]
    new = [(y, x) for y, x in zip(e["h1"].latitude, e["h1"].longitude) if min(haversine_km(y, x, y0, x0) for y0, x0 in zip(e["h0"].latitude, e["h0"].longitude)) > 0.5]
    c1 = [g.cell_of_lonlat(x, y) for y, x in new]; c1 = [(r, c) for r, c in c1 if 0 <= r < H and 0 <= c < Wd]
    if not c1: continue
    r0, cc0 = np.mean([p[0] for p in c0]), np.mean([p[1] for p in c0])

    def skill(arr):
        wins = []
        for r, c in c1:
            dy, dx = r - r0, c - cc0; t_true = arr[r, c]
            for k_ in (1, 2, 3):
                th = math.radians(90 * k_); ry, rx = int(round(r0 + dy * math.cos(th) - dx * math.sin(th))), int(round(cc0 + dy * math.sin(th) + dx * math.cos(th)))
                if 0 <= ry < H and 0 <= rx < Wd:
                    t_c = arr[ry, rx]; wins.append(0.5 if t_true == t_c else float(t_true < t_c))
        return float(np.mean(wins)) if wins else None

    yy, xx = np.mgrid[:H, :Wd]
    obs_dir = angle(-(np.mean([p[0] for p in c1]) - r0), np.mean([p[1] for p in c1]) - cc0)   # row index grows southward

    def sim_dir(arr):
        burnt = np.isfinite(arr) & (arr > 0)
        if not burnt.any(): return None
        early = burnt & (arr <= np.median(arr[burnt]))
        return angle(-(yy[early].mean() - r0), xx[early].mean() - cc0)
    sd, sdr = sim_dir(res["sim"]), sim_dir(res["sim_wind_reversed"])
    rows.append(dict(t0=str(e["t0"]), dt_h=e["dt_h"], lat=e["lat"], lon=e["lon"], hs_t0=len(e["h0"]), new_hs_t1=len(c1),
                     sim_area_ha=int(np.isfinite(res["sim"]).sum()), grid_ha=H * Wd,
                     wind_ms_mean=float(np.mean([s["wind_ms"] for s in steps])), rh_mean=float(np.mean([s["rh_pct"] for s in steps])),
                     skill_sim=skill(res["sim"]), skill_wind_reversed=skill(res["sim_wind_reversed"]),
                     dir_err_sim=ang_diff(sd, obs_dir) if sd is not None else None, dir_err_wind_reversed=ang_diff(sdr, obs_dir) if sdr is not None else None))
    print(k, {x: (round(v, 2) if isinstance(v, float) else v) for x, v in rows[-1].items() if x.startswith(("skill", "dir", "sim_area", "new", "wind"))}, f"{time.time() - t_start:.0f}s", flush=True)

df = pd.DataFrame(rows); df.to_csv(ROOT / "results/spread_validation_firms.csv", index=False)
rng = np.random.default_rng(0)
def boot(x, y):
    d = np.array(x) - np.array(y); bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
ok = df.dropna(subset=["skill_sim", "skill_wind_reversed", "dir_err_sim", "dir_err_wind_reversed"])
summ = dict(events=len(ok), new_hotspots=int(ok.new_hs_t1.sum()),
            directional_skill=dict(sim=ok.skill_sim.mean(), sim_wind_reversed=ok.skill_wind_reversed.mean(), no_skill=0.5),
            skill_sim_minus_half=boot(ok.skill_sim, np.full(len(ok), 0.5)), skill_sim_minus_reversed=boot(ok.skill_sim, ok.skill_wind_reversed),
            median_direction_error_deg=dict(sim=float(ok.dir_err_sim.median()), sim_wind_reversed=float(ok.dir_err_wind_reversed.median()), random_expectation=90.0),
            share_of_events_with_whole_grid_burnt=float((ok.sim_area_ha >= 0.95 * ok.grid_ha).mean()), median_sim_area_ha=float(ok.sim_area_ha.median()),
            weather="ERA5 hourly via Open-Meteo archive API", suppression="none simulated (unknown)")
json.dump(summ, open(ROOT / "results/spread_validation_firms.json", "w"), indent=2, default=float); print(json.dumps(summ, indent=1, default=float))
