"""Tests for the FireVision Command layer (detection -> incident -> simulation). Offline, no keys needed."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from firevision.command import cv_features as cvf, satellite, incident, weather_live
from firevision.command.aoi import bundled_aoi
from fireline.config import load_config


def test_flame_mask_and_measure():
    img = np.zeros((100, 100, 3), np.uint8); img[40:60, 40:60] = (255, 120, 0)   # orange square
    assert 0.02 < cvf.flame_mask(img).mean() < 0.06
    m = cvf.measure_image(img, dict(fire=0.9, smoke=0.1), [])
    assert m["severity_class"] != "none" and m["init_radius_cells"] >= 1 and 0.3 < m["fire_x_in_frame"] < 0.7


def test_camera_geolocation_and_drift():
    lat, lon, brg = cvf.locate_from_camera(11.4, 76.7, 90, 60, 0.5, 2.0)          # due east, 2 km
    assert abs(lat - 11.4) < 0.001 and 0.017 < lon - 76.7 < 0.020 and brg == 90
    assert cvf.drift_to_wind(0.5, 90)[0] is None                                    # no drift -> no evidence
    assert cvf.drift_to_wind(20, 90)[0] == 0                                        # drift right while facing E -> from N
    assert cvf.growth_rate([0, 60, 120], [0.01, 0.02, 0.04]) > 90                   # doubling per minute ~ +100 %/min


def test_satellite_replay_clusters():
    hs = satellite.replay("2026-04-19", 1)
    assert len(hs) > 10                                                             # real archive rows
    inc = satellite.incidents(hs)
    assert inc.n_hotspots.sum() == len(hs) and inc.n_hotspots.iloc[0] == inc.n_hotspots.max()


def test_incident_session_runs_and_responds():
    cfg = load_config(ROOT / "config" / "default.yaml")
    grid, L, info = bundled_aoi(cfg)
    r, c = incident.snap_burnable(L, 32, 32)
    ign = incident.ignition_cells(L, [(r, c)], 1)
    wx = [dict(wind_ms=6.0, wind_from_deg=250.0, temp_c=30.0, rh_pct=25.0)] * 18
    m = incident.compare_strategies(grid, L, cfg, ign, wx, {"crew": 2, "engine": 2, "helicopter": 1}, ["no_suppression", "dynamic"])
    assert m["dynamic"]["affected_ha"] <= m["no_suppression"]["affected_ha"]


def test_weather_steps_hourly_expansion():
    cur = dict(wind_ms=5, wind_from_deg=200, temp_c=28, rh_pct=30)
    nxt = dict(wind_ms=9, wind_from_deg=270, temp_c=31, rh_pct=22)
    st = weather_live.to_steps(dict(current=cur, hourly=[cur, nxt]), 12, 10)
    assert len(st) == 12 and st[0]["wind_ms"] == 5 and st[6]["wind_from_deg"] == 270


def test_resources_layers_change_bases_and_refill(tmp_path):
    """TEST-ONLY synthetic facility positions (not real places): checks the plumbing, not any location."""
    from firevision.command import resources as res_mod
    from fireline.agents import AgentManager
    cfg = load_config(ROOT / "config" / "default.yaml")
    grid, L, info = bundled_aoi(cfg)
    lon, lat = grid.lonlat_of_cell(10, 10) if hasattr(grid, "lonlat_of_cell") else (None, None)
    if lon is None:
        import pytest; pytest.skip("grid has no lonlat_of_cell")
    lon2, lat2 = grid.lonlat_of_cell(50, 50); lon3, lat3 = grid.lonlat_of_cell(10, 50)
    f = tmp_path / "r.geojson"
    f.write_text('{"type":"FeatureCollection","features":['
                 f'{{"type":"Feature","properties":{{"type":"fire_station","name":"S1"}},"geometry":{{"type":"Point","coordinates":[{lon},{lat}]}}}},'
                 f'{{"type":"Feature","properties":{{"type":"water_point","name":"W1"}},"geometry":{{"type":"Point","coordinates":[{lon2},{lat2}]}}}},'
                 f'{{"type":"Feature","properties":{{"type":"road"}},"geometry":{{"type":"LineString","coordinates":[[{lon},{lat}],[{lon3},{lat3}]]}}}}]}}')
    R = res_mod.load(f)
    lay = res_mod.to_layers(grid, L, R)
    assert set(lay) == {"base", "water_point", "road"} and lay["road"].sum() >= 30
    m = AgentManager(grid, {**L, **lay}, cfg, {"crew": 1, "engine": 1, "helicopter": 0})
    assert all(a.base == (10, 10) for a in m.agents)
    assert res_mod.eta_table(R, lat2, lon2, cfg).iloc[0]["name"] == "W1"
