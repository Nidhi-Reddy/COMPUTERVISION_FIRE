"""Round 4: CALIBRATE the spread simulator on real fires, with a held-out test.
Events: all VIIRS overpass pairs (10-14 h apart) in the bundled archive (see spread_eval.find_events).
Split by TIME: events before 2021-01-01 = calibration set, 2021 onward = held-out test (never used for choosing).
Parameters searched (multipliers on config/default.yaml values): base spread rate R0 of every fuel x {0.25,0.5,1,2,4},
wind coefficient x {0.5,1,2}. Objective on the calibration set: MEAN over fires of the per-fire median timing error
|log(arrival/dt)| at the new hotspots (0 = simulated front reaches the observed new hotspots exactly at the second
overpass; arrival capped at 2 dt, floored at 10 min, so both too slow and too fast are penalised), ties -> skill.
Writes results/spread_calibration.json/.csv and config/calibrated_spread.json (used by the app when present).
"""
import sys, json, time, itertools
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from fireline.config import load_config
from firevision.command import spread_eval as se

cfg = load_config(ROOT / "config" / "default.yaml")
ev = se.find_events(); print("events:", len(ev), flush=True)
P = []
for i, e in enumerate(ev):
    try:
        p = se.prepare(e, cfg)
    except Exception as ex:
        print("skip", i, str(ex)[:80]); continue
    if p: p["t0"] = e["t0"]; P.append(p)
    if i % 20 == 0: print(f"  prepared {i}/{len(ev)} usable {len(P)}", flush=True)
cal = [p for p in P if p["t0"] < pd.Timestamp("2021-01-01")]; test = [p for p in P if p["t0"] >= pd.Timestamp("2021-01-01")]
print(f"usable {len(P)}: calibration {len(cal)} (2013-2020), held-out test {len(test)} (2021-2026)", flush=True)
grid = list(itertools.product([0.25, 0.5, 1.0, 2.0, 4.0], [0.5, 1.0, 2.0]))
rows = []
for r0m, wm in grid:
    c = se.calibrated_cfg(cfg, r0m, wm); t0 = time.time()
    sc = [se.scores(p, se.simulate(p, c)) for p in cal]
    rows.append(dict(r0_mult=r0m, wind_mult=wm, timing_err=float(np.mean([s["timing"] for s in sc])), timing_err_median=float(np.median([s["timing"] for s in sc])), reached=float(np.mean([s["reached"] for s in sc])),
                     skill=float(np.nanmean([s["skill"] for s in sc])), median_area_t1_ha=float(np.median([s["area_at_t1_ha"] for s in sc]))))
    print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
G = pd.DataFrame(rows).sort_values(["timing_err", "skill"], ascending=[True, False]); G.to_csv(ROOT / "results/spread_calibration_grid.csv", index=False)
best = G.iloc[0]; print("chosen on calibration set:", dict(best), flush=True)


def evaluate(ps, c, rev=False):
    s = [se.scores(p, se.simulate(p, c, rev)) for p in ps]
    return dict(n=len(s), timing_err=float(np.mean([x["timing"] for x in s])), timing_err_median=float(np.median([x["timing"] for x in s])), reached=float(np.mean([x["reached"] for x in s])),
                skill=float(np.nanmean([x["skill"] for x in s])), median_area_t1_ha=float(np.median([x["area_at_t1_ha"] for x in s]))), s


c_def = cfg; c_cal = se.calibrated_cfg(cfg, best.r0_mult, best.wind_mult)
out = {}
for name, c in (("default", c_def), ("calibrated", c_cal)):
    out[name], s = evaluate(test, c)
    out[name + "_per_event"] = s
out["calibrated_wind_reversed"], _ = evaluate(test, c_cal, True)
d = np.array([a["timing"] - b["timing"] for a, b in zip(out["calibrated_per_event"], out["default_per_event"])])
rng = np.random.default_rng(0); bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
sk = np.array([a["skill"] - 0.5 for a in out["calibrated_per_event"] if not np.isnan(a["skill"])]); bs2 = [rng.choice(sk, len(sk)).mean() for _ in range(2000)]
res = dict(calibration_events=len(cal), test_events=len(test), chosen=dict(r0_mult=float(best.r0_mult), wind_mult=float(best.wind_mult)),
           test_default=out["default"], test_calibrated=out["calibrated"], test_calibrated_wind_reversed=out["calibrated_wind_reversed"],
           timing_err_change_mean=float(d.mean()), timing_err_change_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           skill_minus_half_ci95=[float(np.percentile(bs2, 2.5)), float(np.percentile(bs2, 97.5))],
           note="split by time; parameters chosen on 2013-2020 only; weather ERA5 (Open-Meteo archive), NASA POWER where the archive failed; no suppression simulated",
           weather_sources=dict(era5=int(sum(1 for f in (ROOT / "data/cache_era5").glob("*.json") if not f.name.endswith(".power.json"))), nasa_power=int(len(list((ROOT / "data/cache_era5").glob("*.power.json"))))))
json.dump(res, open(ROOT / "results/spread_calibration.json", "w"), indent=2, default=float)
json.dump(dict(r0_mult=float(best.r0_mult), wind_mult=float(best.wind_mult), source="scripts/30_calibrate_spread.py",
               test_timing_err_default=out["default"]["timing_err"], test_timing_err_calibrated=out["calibrated"]["timing_err"]),
          open(ROOT / "config/calibrated_spread.json", "w"), indent=2)
print(json.dumps({k: v for k, v in res.items()}, indent=1, default=float))
