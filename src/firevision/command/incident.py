"""Turn a detection (camera or satellite) into a live, simulated incident on the Fireline engine."""
from __future__ import annotations
import numpy as np
from fireline.scenario import Scenario
from fireline.live import IncidentSession
from fireline.runner import run_scenario


def snap_burnable(L, r, c, max_r=10):
    H, W = L["burnable"].shape
    r, c = int(np.clip(r, 0, H - 1)), int(np.clip(c, 0, W - 1))
    if L["burnable"][r, c]:
        return r, c
    ys, xs = np.where(L["burnable"])
    if not len(ys):
        return None
    d = (ys - r) ** 2 + (xs - c) ** 2; i = int(np.argmin(d))
    return (int(ys[i]), int(xs[i])) if d[i] <= max_r ** 2 else None


def ignition_cells(L, centers, radius):
    """Burnable cells within `radius` cells of each centre (radius 0 = the single cell)."""
    H, W = L["burnable"].shape; out = set()
    for (r, c) in centers:
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W and dr * dr + dc * dc <= radius * radius + radius and L["burnable"][rr, cc]:
                    out.add((rr, cc))
    return [list(x) for x in sorted(out)]


def hotspot_cells(grid, L, hs):
    """FIRMS hotspots inside the grid -> cells (VIIRS pixel ~375 m ~ 4 cells: each hotspot marks a radius-1 disc)."""
    cells = []
    for la, lo in zip(hs.latitude, hs.longitude):
        r, c = grid.cell_of_lonlat(lo, la)
        if grid.inside(r, c):
            s = snap_burnable(L, r, c, 3)
            if s: cells.append(s)
    return cells


def make_session(grid, L, cfg, ignitions, weather_steps, fleet, strategy="dynamic", sid="incident"):
    sc = Scenario(sid, 1, ignitions, weather_steps, fleet, len(weather_steps), "built from detection")
    return IncidentSession(grid, L, cfg, sc, strategy)


def compare_strategies(grid, L, cfg, ignitions, weather_steps, fleet, strategies):
    sc = Scenario("cmp", 1, ignitions, weather_steps, fleet, len(weather_steps), "strategy comparison")
    out = {}
    for s in strategies:
        r = run_scenario(grid, L, cfg, sc, s, record=False)
        out[s] = r.metrics
    return out
