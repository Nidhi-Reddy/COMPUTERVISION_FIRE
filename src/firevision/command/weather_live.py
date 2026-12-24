"""Live weather at the fire location from Open-Meteo (free, no key; https://open-meteo.com, CC BY 4.0).

Returns the 10 m wind speed/direction, temperature and relative humidity for the next hours, expanded to the
simulator's 10-minute steps (hourly values held for 6 steps). If the API cannot be reached, returns None and the
app falls back to the operator's manual values (clearly labelled as manual).
"""
from __future__ import annotations
import requests

URL = ("https://api.open-meteo.com/v1/forecast?latitude={lat:.4f}&longitude={lon:.4f}"
       "&current=temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,wind_gusts_10m"
       "&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,wind_gusts_10m"
       "&wind_speed_unit=ms&forecast_hours=12&timezone=auto")


def fetch(lat: float, lon: float, timeout=15) -> dict | None:
    try:
        r = requests.get(URL.format(lat=lat, lon=lon), timeout=timeout)
        r.raise_for_status()
        j = r.json()
    except Exception as e:  # network blocked, offline, API change
        return {"error": str(e)[:200]}
    cur, hr = j.get("current", {}), j.get("hourly", {})
    hours = [dict(time=t, wind_ms=float(ws), wind_from_deg=float(wd), temp_c=float(tc), rh_pct=float(rh), gust_ms=float(g))
             for t, ws, wd, tc, rh, g in zip(hr.get("time", []), hr.get("wind_speed_10m", []), hr.get("wind_direction_10m", []),
                                             hr.get("temperature_2m", []), hr.get("relative_humidity_2m", []), hr.get("wind_gusts_10m", []))]
    return dict(source="Open-Meteo (observed/forecast)", timezone=j.get("timezone"),
                current=dict(time=cur.get("time"), wind_ms=cur.get("wind_speed_10m"), wind_from_deg=cur.get("wind_direction_10m"),
                             temp_c=cur.get("temperature_2m"), rh_pct=cur.get("relative_humidity_2m"), gust_ms=cur.get("wind_gusts_10m")),
                hourly=hours)


def to_steps(wx: dict, n_steps: int, step_min: float = 10) -> list[dict]:
    """Hourly forecast -> one Weather dict per simulator step (first hour = current observation)."""
    per_h = int(round(60 / step_min))
    hrs = wx["hourly"] or [wx["current"]]
    first = {k: float(wx["current"][k]) for k in ("wind_ms", "wind_from_deg", "temp_c", "rh_pct")}
    out = []
    for i in range(n_steps):
        h = i // per_h
        src = first if h == 0 else hrs[min(h, len(hrs) - 1)]
        out.append({k: float(src[k]) for k in ("wind_ms", "wind_from_deg", "temp_c", "rh_pct")})
    return out


def fetch_historical(lat: float, lon: float, start_utc: str, hours: int = 12, timeout=30) -> dict:
    """Observed-reanalysis weather (ERA5 via the Open-Meteo archive API) for a PAST fire, from start_utc
    ('YYYY-MM-DDTHH:MM') onward; same format as fetch(). Used when a fire is replayed from the FIRMS archive."""
    import pandas as pd
    t0 = pd.Timestamp(start_utc)
    try:
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=timeout, params=dict(
            latitude=lat, longitude=lon, start_date=t0.strftime("%Y-%m-%d"), end_date=(t0 + pd.Timedelta(hours=hours + 1)).strftime("%Y-%m-%d"),
            hourly="temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,wind_gusts_10m", wind_speed_unit="ms", timezone="GMT"))
        r.raise_for_status(); hr = r.json()["hourly"]
    except Exception as e:
        return {"error": str(e)[:200]}
    hours_ = [dict(time=t, wind_ms=float(ws), wind_from_deg=float(wd), temp_c=float(tc), rh_pct=float(rh), gust_ms=float(g or 0))
              for t, ws, wd, tc, rh, g in zip(hr["time"], hr["wind_speed_10m"], hr["wind_direction_10m"], hr["temperature_2m"],
                                              hr["relative_humidity_2m"], hr["wind_gusts_10m"]) if pd.Timestamp(t) >= t0.floor("h")][:hours + 1]
    if not hours_:
        return {"error": "no archive data for that time"}
    return dict(source=f"ERA5 reanalysis via Open-Meteo archive ({t0:%Y-%m-%d %H:%M} UTC)", timezone="GMT", current=dict(hours_[0]), hourly=hours_)
