"""FireVision Command: computer-vision wildfire detection + satellite confirmation + spread, resources, live command, alerts.

Run:  streamlit run app/command_app.py
"""
import sys, os, json, tempfile, time, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd, cv2
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "app"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from fireline.config import load_config
from fireline.sim.engine import Weather, BURNING
from fireline.disruption import Disruption
from fireline import recommend, alerts as alerts_mod
from fireline.briefing import incident_facts, template_briefing
from fireline.accounting import protected_mask
from fireline.features import emc_simard
from firevision.inference import FirePipeline, VideoScorer, draw
from firevision.segment import overlay_masks
from firevision import weather as wxsim
from firevision.command import aoi as aoi_mod, weather_live, satellite, cv_features as cvf, incident as inc_mod
from firevision.command import live_feed, resources as res_mod, geometry as geo
from firevision.service import db as svc_db, notify
import ui

st.set_page_config(page_title="FireVision Command", page_icon="🔥", layout="wide", initial_sidebar_state="expanded")
SS = st.session_state


class SampleFile:
    """Mimics an UploadedFile for the bundled demo files."""
    def __init__(self, path):
        self.path = Path(path); self.name = self.path.name
    def getvalue(self):
        return self.path.read_bytes()


def goto(i):
    """Switch page on the next run."""
    SS._goto = i; bump_wx()
    st.rerun()


def bump_wx():
    """Weather of the incident changed outside the sidebar: re-sync the sidebar sliders on the next run."""
    SS.wxv = SS.get("wxv", 0) + 1
STEP_MIN = 10
PAGES = ["overview", "detect", "incident", "forecast", "resources", "live", "alerts", "evidence", "monitor"]
NAV_LABEL = ["Overview & guide", "Detect fire", "Incident & conditions", "Spread forecast", "Resources & strategy",
             "Live command", "Alerts & briefing", "Model evidence", "Live feeds & operator"]


# ------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner="Loading the computer-vision models (first run downloads backbone weights)...")
def load_cv():
    return FirePipeline(), VideoScorer()


@st.cache_resource(show_spinner="Loading the segmentation model...")
def load_seg():
    from firevision.segment import Segmenter
    return Segmenter()


@st.cache_resource(show_spinner="Loading the explainability model (Grad-CAM)...")
def load_explainer():
    from firevision.explain import ConcatExplainer
    return ConcatExplainer()


@st.cache_resource
def dem_sampler():
    return geo.DEMSampler()


def geo_dist_m(a, b):
    return float(np.hypot((a["lat"] - b["lat"]) * 110574, (a["lon"] - b["lon"]) * 111320 * np.cos(np.radians(a["lat"]))))


def range_fire(pose, img_shape, seg=None, boxes=()):
    """Distance/position of the fire from camera geometry (terrain ray-cast, flat ground) or the manual distance.
    Returns (lat, lon, bearing, info dict)."""
    H, W = img_shape[:2]; px = geo.plume_pixels(seg, boxes, img_shape)
    info = dict(range_method="manual distance", distance_km=pose["dist"])
    if px and not pose["meth"].startswith("Manual"):
        use_dem = "terrain" in pose["meth"]; dem = dem_sampler() if use_dem else None
        try:
            g0 = pose["ground"] if pose["ground"] > 0 else (float(dem([pose["lat"]], [pose["lon"]])[0]) if dem else 0.0)
            r = geo.plume_from_camera(pose["lat"], pose["lon"], g0, pose["mast"], pose["hd"], pose["tilt"], pose["fov"], W, H,
                                      px[0], px[1], px[2], vfov_deg=pose["vfov"] or None, dem=dem)
        except Exception as e:
            r = None; info["range_error"] = str(e)[:120]
        if r:
            info = dict(range_method=r["method"], distance_km=round(r["distance_km"], 3), plume_top_agl_m=round(r.get("plume_top_agl_m", float("nan")), 1),
                        ground_elev_m=round(r["ground_elev_m"], 1), camera_ground_m=round(g0, 1), base_pixel=(round(px[0]), round(px[1])))
            return r["lat"], r["lon"], r["bearing_deg"], info
        info["range_method"] = "manual distance (ray did not reach the ground: check tilt / camera height)"
    if not px and not pose["meth"].startswith("Manual"):
        info["range_method"] = "manual distance (no fire/smoke region found for ranging)"
    x_frac = (px[0] / W) if px else 0.5
    flat, flon, brg = cvf.locate_from_camera(pose["lat"], pose["lon"], pose["hd"], pose["fov"], x_frac, pose["dist"])
    return flat, flon, brg, info


@st.cache_resource
def get_db():
    return svc_db.connect()


@st.cache_resource
def load_cfg():
    """Default config, with the FIRMS-calibrated spread parameters applied only if they beat the default on the
    held-out 2021-2026 fires (config/calibrated_spread.json, written by scripts/30_calibrate_spread.py)."""
    cfg = load_config(); f = ROOT / "config" / "calibrated_spread.json"
    if f.exists():
        j = json.load(open(f))
        if j["test_timing_err_calibrated"] < j["test_timing_err_default"] and not os.environ.get("FIREVISION_NO_CALIBRATION"):
            from firevision.command.spread_eval import calibrated_cfg
            cfg = calibrated_cfg(cfg, j["r0_mult"], j["wind_mult"]); cfg.pop("_r0_mult", None)   # base rate: see calib_r0()
    return cfg


def calib_r0():
    """Base-spread-rate multiplier from the FIRMS calibration (1.0 unless it improved the held-out fires)."""
    f = ROOT / "config" / "calibrated_spread.json"
    if f.exists() and not os.environ.get("FIREVISION_NO_CALIBRATION"):
        j = json.load(open(f))
        if j["test_timing_err_calibrated"] < j["test_timing_err_default"]:
            return float(j["r0_mult"])
    return 1.0


def calibration_note():
    f = ROOT / "config" / "calibrated_spread.json"
    if not f.exists():
        return "Spread parameters: default (no calibration file)."
    j = json.load(open(f))
    if j["test_timing_err_calibrated"] < j["test_timing_err_default"] and not os.environ.get("FIREVISION_NO_CALIBRATION"):
        return (f"Spread parameters: calibrated on real FIRMS fires (base rate × {j['r0_mult']}, wind × {j['wind_mult']}); "
                f"held-out 2021–26 timing error {j['test_timing_err_default']:.2f} → {j['test_timing_err_calibrated']:.2f}.")
    return "Spread parameters: default (the FIRMS calibration did not improve the held-out fires, so it is not applied)."


@st.cache_data(show_spinner="Building terrain + fuel grid at the fire location (Copernicus DEM + ESA WorldCover)...")
def get_aoi(lat, lon):
    cfg = load_cfg()
    try:
        g, L, info = aoi_mod.build_aoi(lon, lat, cfg)
        return g, L, info, None
    except Exception as e:
        g, L, info = aoi_mod.bundled_aoi(cfg)
        return g, L, info, f"Live terrain download failed ({str(e)[:120]}); using the bundled Nilgiris grid."


@st.cache_data(show_spinner="Fetching the weather of the fire day (ERA5 reanalysis)...")
def get_hist_weather(lat, lon, t):
    return weather_live.fetch_historical(lat, lon, t, hours=13)


@st.cache_data(ttl=900, show_spinner="Fetching live weather at the fire (Open-Meteo)...")
def get_weather(lat, lon):
    return weather_live.fetch(lat, lon)


cfg = load_cfg()


def fmt_ll(lat, lon):
    return f"{abs(lat):.4f}°{'N' if lat >= 0 else 'S'}, {abs(lon):.4f}°{'E' if lon >= 0 else 'W'}"


# ------------------------------------------------------------------ incident construction
def build_incident(lat, lon, source, centers_ll=None, hotspots=None, radius=1, cv=None, wind_evidence=None, note=""):
    g, L, info, warn = get_aoi(round(lat, 4), round(lon, 4))
    from firevision.command.spread_eval import scale_layers
    L = scale_layers(L, calib_r0())
    hist_t = None
    if hotspots is not None and len(hotspots) and "archive" in source.lower():   # replayed past fire: use that day's weather
        h0 = hotspots.iloc[0]; hist_t = f"{h0.acq_date}T{str(int(h0.acq_time)).zfill(4)[:2]}:00"
    wx = get_hist_weather(round(lat, 3), round(lon, 3), hist_t) if hist_t else get_weather(round(lat, 3), round(lon, 3))
    live_ok = wx is not None and "error" not in wx and wx.get("current", {}).get("wind_ms") is not None
    n = SS.get("duration_steps", 48)
    if live_ok:
        steps = weather_live.to_steps(wx, n, STEP_MIN)
        wmode = f"HISTORICAL: {wx['source']}" if hist_t else "LIVE (Open-Meteo)"
    else:
        m = SS.get("manual_wx", dict(wind_ms=6.0, wind_from_deg=250.0, temp_c=30.0, rh_pct=25.0))
        steps = [dict(m) for _ in range(n)]; wmode = "MANUAL (live weather unavailable)"
    if wind_evidence is not None and SS.get("use_smoke_wind"):
        for s in steps:
            s["wind_from_deg"] = float(wind_evidence)
        wmode += " + wind direction from smoke drift (CV)"
    cells = []
    if hotspots is not None and len(hotspots):
        cells = inc_mod.hotspot_cells(g, L, hotspots)
    if centers_ll:
        for la, lo in centers_ll:
            r, c = g.cell_of_lonlat(lo, la)
            s = inc_mod.snap_burnable(L, r, c)
            if s: cells.append(s)
    if not cells:
        s = inc_mod.snap_burnable(L, g.shape[0] // 2, g.shape[1] // 2)
        cells = [s] if s else []
    ign = inc_mod.ignition_cells(L, cells, int(radius))
    SS.inc = dict(lat=lat, lon=lon, source=source, grid=g, L=L, info=info, warn=warn, wx=wx, live_wx=live_ok, weather_mode=wmode,
                  weather_steps=steps, ignitions=ign, ign_centers=cells, radius=radius, cv=cv, wind_evidence=wind_evidence, note=note,
                  created=dt.datetime.now().strftime("%Y-%m-%d %H:%M"))
    start_session()


def start_session():
    I = SS.inc
    fleet = SS.get("fleet", dict(crew=3, engine=2, helicopter=1))
    L_use = I["L"]
    if SS.get("resources"):
        extra = res_mod.to_layers(I["grid"], I["L"], SS.resources); L_use = {**I["L"], **extra}; I["res_layers"] = list(extra)
    SS.S = inc_mod.make_session(I["grid"], L_use, cfg, I["ignitions"], [dict(w) for w in I["weather_steps"]], fleet,
                                SS.get("strategy", "dynamic"))
    SS.playing = False; SS.sweep = None; SS.req = None; SS.cmp = None; SS.briefing = None


def has_incident():
    return "S" in SS and SS.get("inc") is not None


# ------------------------------------------------------------------ fire-weather factors
def fire_factors(w_ms, w_from, t_c, rh):
    """Derived fire-weather factors shown everywhere (all computed, not observed)."""
    emc = float(emc_simard(t_c, rh)); m = 100 * emc
    mph = w_ms * 2.23694; mm = min(m / 30.0, 1.0)
    eta = 1 - 2 * mm + 1.5 * mm ** 2 - 0.5 * mm ** 3
    ffwi = eta * np.sqrt(1 + mph ** 2) / 0.3002          # Fosberg (1978) fire weather index, 0-100 scale
    return dict(emc_pct=m, ffwi=float(min(ffwi, 100.0)), heads_to=(w_from + 180) % 360, midflame_ms=w_ms * cfg["physics"]["midflame_wind_factor"])


def flame_length_m(i_kw_m):
    return 0.0775 * max(i_kw_m, 0.0) ** 0.46               # Byram (1959)


def on_nav(i):
    SS.page = PAGES[i]


# ------------------------------------------------------------------ SIDEBAR
NAV = [("Overview", [(0, ":material/dashboard:")]),
       ("Detect", [(1, ":material/photo_camera:"), (8, ":material/sensors:")]),
       ("Analyse", [(2, ":material/terrain:"), (3, ":material/trending_up:")]),
       ("Respond", [(5, ":material/emergency:"), (4, ":material/local_shipping:"), (6, ":material/campaign:")]),
       ("Evidence", [(7, ":material/analytics:")])]
if "page" not in SS:
    SS.page = PAGES[0]
if SS.get("_goto") is not None:
    SS.page = PAGES[SS._goto]; SS._goto = None
page = SS.page

with st.sidebar:
    live_badge = (f"<span class='pill red'>● INCIDENT</span>" if has_incident() else "<span class='pill green'>● STANDBY</span>")
    st.markdown(f"<div class='brand'><div class='logo'>{ui.FLAME_SVG}</div><div><div class='bt'>FireVision</div>"
                f"<div class='bs'>Wildfire Command Centre</div></div></div>{live_badge}", unsafe_allow_html=True)
    for grp, items in NAV:
        st.markdown(f"<div class='navh'>{grp}</div>", unsafe_allow_html=True)
        for i, ic in items:
            st.button(NAV_LABEL[i], key=f"nav{i}", icon=ic, on_click=on_nav, args=(i,), width="stretch",
                      type="primary" if page == PAGES[i] else "tertiary")

    st.markdown("<div class='navh'>Incident conditions</div>", unsafe_allow_html=True)
    if has_incident():
        w = SS.S.current_weather(); d = dict(wind_ms=w.wind_ms, wind_from_deg=w.wind_from_deg, temp_c=w.temp_c, rh_pct=w.rh_pct)
        st.caption(f"📍 {SS.inc['source'].split(' (')[0]} · {fmt_ll(SS.inc['lat'], SS.inc['lon'])}")
    else:
        d = SS.get("manual_wx", dict(wind_ms=6.0, wind_from_deg=250.0, temp_c=30.0, rh_pct=25.0))
    with st.form("conditions", border=False):
        sw = st.slider("🌬 Wind speed at 10 m (m/s)", 0.0, 20.0, float(round(d["wind_ms"], 1)), 0.1, key=f"sw{SS.get('wxv', 0)}")
        sd = st.slider("🧭 Wind FROM (° from north)", 0, 359, int(d["wind_from_deg"]) % 360, key=f"sd{SS.get('wxv', 0)}")
        stc = st.slider("🌡 Air temperature (°C)", 0.0, 45.0, float(round(d["temp_c"], 1)), 0.1, key=f"st{SS.get('wxv', 0)}")
        srh = st.slider("💧 Relative humidity (%)", 5.0, 100.0, float(round(d["rh_pct"])), 1.0, key=f"sr{SS.get('wxv', 0)}")
        f = fire_factors(sw, sd, stc, srh)
        st.markdown(f"<div class='fac'><span>Dead fuel moisture <b>{f['emc_pct']:.1f}%</b></span><span>Fire weather index <b>{f['ffwi']:.0f}</b>/100</span>"
                    f"<span>Fire heads toward <b>{f['heads_to']:.0f}°</b></span><span>Mid-flame wind <b>{f['midflame_ms']:.1f} m/s</b></span></div>",
                    unsafe_allow_html=True)
        with st.expander("Scheduled wind shift · resources · duration"):
            sh_on = st.checkbox("Scheduled wind shift", False)
            sh_at = st.slider("Shift after (minutes from now)", 10, 360, 120, 10)
            sh_deg = st.slider("Direction change (°)", -180, 180, 90, 10)
            sh_fac = st.slider("Speed × at shift", 0.5, 2.5, 1.3, 0.1)
            fl = SS.get("fleet", dict(crew=3, engine=2, helicopter=1))
            nc = st.slider("Ground crews", 0, 8, fl["crew"]); ne = st.slider("Engines", 0, 6, fl["engine"]); nh = st.slider("Helicopters", 0, 3, fl["helicopter"])
            dur = st.slider("Incident duration (h)", 2, 12, SS.get("duration_steps", 48) // 6)
            strat = st.selectbox("Dispatch strategy", list(ui.STRAT_LABEL)[1:], index=list(ui.STRAT_LABEL)[1:].index(SS.get("strategy", "dynamic")),
                                 format_func=lambda s: ui.STRAT_LABEL[s])
        b1, b2 = st.columns(2)
        apply_now = b1.form_submit_button("Apply now", type="primary", icon=":material/bolt:", width="stretch",
                                          help="Changes the weather of the RUNNING incident from now on (no restart); units re-plan")
        restart = b2.form_submit_button("Restart", icon=":material/restart_alt:", width="stretch",
                                        help="Restarts the incident from t = 0 with these conditions, resources, duration and strategy")
    if apply_now or restart:
        SS.manual_wx = dict(wind_ms=sw, wind_from_deg=float(sd), temp_c=stc, rh_pct=srh)
        SS.fleet = dict(crew=nc, engine=ne, helicopter=nh); SS.strategy = strat; SS.duration_steps = dur * 6
        if has_incident():
            S = SS.S
            if restart:
                n = SS.duration_steps
                SS.inc["weather_steps"] = [dict(SS.manual_wx) for _ in range(n)]; SS.inc["weather_mode"] = "MANUAL (operator)"
                start_session(); S = SS.S
            else:
                S.set_weather(**SS.manual_wx)
            if sh_on:
                k0 = S.t + sh_at // STEP_MIN
                for i in range(k0, len(S.weather)):
                    S.weather[i]["wind_from_deg"] = float((sd + sh_deg) % 360); S.weather[i]["wind_ms"] = float(sw * sh_fac)
                S._fc_cache.clear(); S.events.append({"t_min": k0 * STEP_MIN, "event": "scheduled wind shift", "deg": sh_deg, "x": sh_fac})
            SS.sweep = None
            st.toast("Incident restarted with the new conditions" if restart else "Conditions applied: forecast, plan and alerts updated", icon="🔥")
        else:
            st.toast("Saved: used when the next incident is created", icon="💾")

    st.markdown("<div class='navh'>Quick start</div>", unsafe_allow_html=True)
    if st.button("Load demo: Nilgiris fire, 19 Apr 2026", icon=":material/play_circle:", width="stretch",
                 help="Uses the bundled REAL NASA FIRMS VIIRS archive for 19 Apr 2026 near Ooty; no key or internet needed for detection"):
        hs = satellite.replay("2026-04-19", 1); incs = satellite.incidents(hs)
        top = incs.iloc[0]; x = hs.copy()
        near = [i for i in range(len(x)) if satellite.firms.haversine_km(top.lat, top.lon, x.latitude[i], x.longitude[i]) < 4]
        build_incident(float(top.lat), float(top.lon), "Satellite: NASA FIRMS VIIRS (archive replay 2026-04-19)",
                       hotspots=x.iloc[near], radius=1, note=f"{int(top.n_hotspots)} hotspots, FRP {top.frp_total_mw:.0f} MW")
        goto(5)
    with st.expander("API keys", icon=":material/key:"):
        key_in = st.text_input("NASA FIRMS MAP_KEY", type="password", value=os.environ.get("FIRMS_MAP_KEY", ""),
                               help="Free at firms.modaps.eosdis.nasa.gov/api/map_key. Kept in memory only.")
        if key_in: os.environ["FIRMS_MAP_KEY"] = key_in


# ------------------------------------------------------------------ what-if (any page)
def what_if(key):
    """Test a weather change on a COPY of the running incident; the live incident is not touched."""
    if not has_incident():
        return
    import copy
    S = SS.S; w = S.current_weather()
    with st.expander("What-if: test a weather change without touching the live incident", icon=":material/science:"):
        c = st.columns(5)
        ww = c[0].slider("Wind (m/s)", 0.0, 20.0, float(min(20.0, round(w.wind_ms * 1.5 * 2) / 2)), 0.5, key=f"{key}_w")
        wd = c[1].slider("Wind FROM (°)", 0, 359, int(w.wind_from_deg + 180) % 360, key=f"{key}_d")
        wt = c[2].slider("Temp (°C)", 0.0, 45.0, float(round(w.temp_c)), 0.5, key=f"{key}_t")
        wr = c[3].slider("RH (%)", 5.0, 100.0, float(round(w.rh_pct)), 1.0, key=f"{key}_r")
        if c[4].button("Run what-if", key=f"{key}_go", type="primary", icon=":material/science:"):
            with st.spinner("Forecasting both futures..."):
                T = copy.deepcopy(S); base = S.forecast(members=12, seed=1)
                T.set_weather(wind_ms=ww, wind_from_deg=float(wd), temp_c=wt, rh_pct=wr); alt = T.forecast(members=12, seed=1)
                SS[f"{key}_res"] = (base, alt, (ww, wd, wt, wr))
        res = SS.get(f"{key}_res")
        if res:
            base, alt, p = res
            st.dataframe(pd.DataFrame([{"horizon": f"+{h} min", "now (ha)": round(base["area"][h]["mean_ha"]), "what-if (ha)": round(alt["area"][h]["mean_ha"]),
                                        "change (ha)": round(alt["area"][h]["mean_ha"] - base["area"][h]["mean_ha"])} for h in base["horizons_min"]]),
                         hide_index=True, width="stretch")
            c1, c2 = st.columns(2)
            c1.plotly_chart(ui.fire_map(S.inc_L if hasattr(S, "inc_L") else SS.inc["L"], S.sim.state.state, S.sim.state.intensity, prob=base["prob"][120],
                                        wind=w, title="Current conditions · +120 min", height=420), width="stretch", key=f"{key}_m1")
            c2.plotly_chart(ui.fire_map(SS.inc["L"], S.sim.state.state, S.sim.state.intensity, prob=alt["prob"][120],
                                        wind=Weather(wind_ms=p[0], wind_from_deg=p[1], temp_c=p[2], rh_pct=p[3]),
                                        title=f"What-if {p[0]:.1f} m/s from {p[1]}° · +120 min", height=420), width="stretch", key=f"{key}_m2")
            st.caption("Simulated with 12 ensemble members. Use 'Apply now' in the sidebar to make it the live weather.")


SUBTITLE = ["Detect → analyse → forecast → respond → alert, with every factor shown",
            "Camera image, camera video or NASA FIRMS satellite hotspots; computer vision extracts the variables",
            "Location, terrain, fuel and fire-weather factors behind every result",
            "Where the fire will be in 10–240 minutes, with uncertainty",
            "How many units are needed and which dispatch strategy works best",
            "Real-time simulation: clock, weather changes and disruptions",
            "Settlement alerts (operator confirmed) and incident briefing",
            "Accuracy of the computer-vision models on real test data",
            "Camera streams, automatic satellite polling and the operator confirmation queue"]
if has_incident():
    _k = SS.S.kpis(); _w = SS.S.current_weather()
    status = ui.badge(f"INCIDENT · {_k['control'].upper()}", "#ff9500")
    chips = (f"📍 {fmt_ll(SS.inc['lat'], SS.inc['lon'])}", f"⏱ T+{int(_k['t_min'])//60}:{int(_k['t_min'])%60:02d}",
             f"🔥 {_k['affected_ha']:.0f} ha", f"🌬 {_w.wind_ms:.1f} m/s from {_w.wind_from_deg:.0f}°", f"💧 RH {_w.rh_pct:.0f}%", f"🌡 {_w.temp_c:.0f} °C")
else:
    status, chips = ui.badge("STANDBY · NO ACTIVE INCIDENT", "#3fb950"), ()
ui.header(NAV_LABEL[PAGES.index(page)], SUBTITLE[PAGES.index(page)], status, chips if page != PAGES[5] else ())


# =====================================================================================================
if page == PAGES[0]:
    cards = [("Detect fire", ":material/photo_camera:", 1, "Camera image or video through the CV models, or NASA FIRMS satellite hotspots."),
             ("Live feeds & operator", ":material/sensors:", 8, "RTSP camera stream, automatic FIRMS polling, confirm or reject alerts."),
             ("Incident & conditions", ":material/terrain:", 2, "Terrain, fuel, weather and every fire-weather factor at the fire."),
             ("Spread forecast", ":material/trending_up:", 3, "Where the fire will be in 10–240 min, from wind, slope and fuel."),
             ("Live command", ":material/emergency:", 5, "Real-time map, clock, weather changes and disruptions."),
             ("Resources & strategy", ":material/local_shipping:", 4, "How many crews, engines and helicopters; which strategy."),
             ("Alerts & briefing", ":material/campaign:", 6, "Settlement alerts, operator confirmation, briefing."),
             ("Model evidence", ":material/analytics:", 7, "Accuracy of the CV models on real test data.")]
    for row in (cards[:4], cards[4:]):
        cols = st.columns(4)
        for col, (t, ic, i, d) in zip(cols, row):
            with col.container(border=True, height=150):
                st.markdown(f"**{t}**"); st.caption(d)
                st.button("Open", key=f"ov{i}", icon=ic, on_click=on_nav, args=(i,))
    if not has_incident():
        ui.step_box("Start", "Press <b>Load demo</b> in the sidebar (real NASA FIRMS fire, Nilgiris, 19 Apr 2026), or open <b>Detect fire</b> "
                    "and analyse a sample image, video or satellite hotspots, then press <b>Create incident</b>.")
    guide = pd.DataFrame([
        ("Sidebar · Incident conditions", "sliders + Apply now", "Wind speed and direction, temperature and humidity of the RUNNING incident change from now on; derived factors (fuel moisture, fire weather index, heading) update as you move them."),
        ("Sidebar · Incident conditions", "Restart", "Restarts the incident from t = 0 with these conditions, the resources, duration, strategy and an optional scheduled wind shift."),
        ("Sidebar · Quick start", "Load demo", "Real 19 Apr 2026 Nilgiris FIRMS detections become an incident and Live command opens (no key needed)."),
        ("Detect fire · Camera image", "Analyse image", "CV ensemble + YOLO: fire/smoke probability, boxes, flame & smoke area, severity, fire location from the camera pose."),
        ("Detect fire · Camera video", "Analyse video", "Scores frames (5 tiles each) and runs the GRU: first alert time, growth rate, wind direction from smoke drift."),
        ("Detect fire · Satellite", "Fetch hotspots", "LIVE VIIRS hotspots (MAP_KEY) or real archived hotspots; clustered into incidents."),
        ("Detect fire", "Create incident", "Builds terrain + fuel at the fire location, gets the weather, sizes the fire from the detection, starts the simulation."),
        ("Live command · top bar", "Run · Pause · +10 min · +1 h · Reset · speed", "Real-time clock: the map, units, forecast, recommendations and alerts update every tick."),
        ("Live command", "Change the weather now", "Wind, direction, temperature and humidity for the running incident; units re-plan."),
        ("Live command", "Inject a disruption", "Wind reversal and speed-up, unit failure, second fire (or all, configurable); original vs adapted plan compared."),
        ("Incident · Forecast · Resources", "What-if", "Tests a weather change on a copy of the incident and shows both futures side by side; the live incident is untouched."),
        ("Resources & strategy", "Estimate resources · Compare strategies", "Fleet sweep with cost vs protection, recommended fleet; L1–L4 strategies on the same fire."),
        ("Alerts & briefing", "Send to operator · Generate briefing", "Alerts wait in the operator queue until confirmed; briefing and CAP downloads."),
        ("Live feeds & operator", "Start camera monitor · Start FIRMS polling · Confirm / Reject", "Continuous detection from a stream or satellite; nothing is sent without an operator."),
    ], columns=["Where", "Control", "What happens"])
    st.markdown("<div class='navh'>Which control does what</div>", unsafe_allow_html=True)
    st.dataframe(guide, hide_index=True, width="stretch", height=530)
    st.caption("Data: D-Fire (CC0) and PYRONEAR-2025 (Apache-2.0) for the CV models; NASA FIRMS; Copernicus DEM; ESA WorldCover (CC BY 4.0); "
               "Open-Meteo (CC BY 4.0). Spread physics, fuels and unit capabilities are documented estimates. Simulated outputs are labelled.")

# =====================================================================================================
elif page == PAGES[8]:
    ui.step_box("Live feeds + human in the loop",
                "Camera: paste an RTSP/HTTP stream URL, a webcam number (0) or a video file path, then press ▶ Start camera monitor. "
                "Each frame is scored by the deployed CV models and the GRU; a sustained alert creates a PENDING alert. "
                "Satellite: ▶ Start FIRMS polling checks for NEW hotspots every few minutes. "
                "Nothing is sent until an operator presses ✅ Confirm; ❌ Reject saves the frame as a hard negative for retraining.")
    dbc = get_db()
    t_cam, t_sat, t_q = st.tabs(["📹 Camera stream", "🛰 FIRMS auto-polling", "🧑‍🚒 Operator queue"])
    with t_cam:
        c = st.columns([3, 1, 1, 1])
        src = c[0].text_input("Stream URL / webcam index / video file", "demo/pyronear_brison_smoke_onset.mp4",
                              help="e.g. rtsp://user:pass@192.168.1.20:554/stream1 · 0 for the first webcam · a file path for testing")
        itv = c[1].number_input("Seconds between frames", 0.5, 60.0, 1.0, 0.5)
        cam_name = c[2].text_input("Camera name", "tower-1")
        nsteps = c[3].number_input("Frames per refresh", 1, 10, 2)
        cl = st.columns(4)
        if cl[0].button("▶ Start camera monitor", type="primary"):
            try:
                path = src if (src.isdigit() or "://" in src) else str((ROOT / src) if not Path(src).is_absolute() else src)
                SS.mon = live_feed.StreamMonitor(path, load_cv()[1], interval_s=itv).open(); SS.mon_on = True; SS.mon_alerted = False
            except Exception as e:
                st.error(str(e))
        if cl[1].button("⏹ Stop"):
            SS.mon_on = False
            if SS.get("mon"): SS.mon.close()

        @st.fragment(run_every=1.0 if SS.get("mon_on") else None)
        def cam_panel():
            M = SS.get("mon")
            if not M:
                st.info("Not monitoring."); return
            if SS.get("mon_on"):
                for _ in range(int(nsteps)):
                    r = M.step()
                    if r is None:
                        SS.mon_on = False; st.warning("Stream ended or no frame received."); break
                    SS.mon_img, rec = r
                    if rec["alert"] and not SS.get("mon_alerted"):
                        SS.mon_alerted = True
                        p = ROOT / "data" / "alert_frames"; p.mkdir(parents=True, exist_ok=True); fp = p / f"{cam_name}_{int(rec['ts'])}.jpg"
                        cv2.imwrite(str(fp), cv2.cvtColor(SS.mon_img, cv2.COLOR_RGB2BGR))
                        did = svc_db.add_detection(dbc, "camera_stream", rec["fire"], rec["smoke"], camera=cam_name, gru=rec["gru"])
                        svc_db.raise_alert(dbc, did, "WARNING", f"Smoke/fire on camera {cam_name}",
                                           f"GRU {rec['gru']:.2f} >= {M.vs.th:.2f}; P(fire) {rec['fire']:.2f}, P(smoke) {rec['smoke']:.2f}", image_path=str(fp))
            h = pd.DataFrame(list(M.hist))
            if len(h):
                last = h.iloc[-1]
                ui.kpi_cards([("Status", "ALERT" if last.alert else "watching", f"{len(h)} frames scored", "#ff3b30" if last.alert else "#3fb950"),
                              ("P(fire) · P(smoke)", f"{last.fire:.2f} · {last.smoke:.2f}", "max over 5 tiles", "#ff9500"),
                              ("GRU alert prob.", f"{last.gru:.2f}", f"threshold {M.vs.th:.2f}", "#af52de"),
                              ("Pending alerts", str(svc_db.stats(dbc)["alerts_pending"]), "see Operator queue", "#ffd60a")])
                c1, c2 = st.columns([3, 2])
                c1.image(SS.mon_img, caption=f"latest frame · {src}", width="stretch")
                fig = go.Figure([go.Scatter(y=h[k], name=k, line=dict(color=col)) for k, col in (("fire", "#ff3b30"), ("smoke", "#8b949e"), ("gru", "#ff9500"))])
                fig.add_hline(y=M.vs.th, line_dash="dot"); fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="#0d1117",
                                                                             plot_bgcolor="#0d1117", font=dict(color="#e6edf3"), xaxis_title="frame")
                c2.plotly_chart(fig, width="stretch")
        cam_panel()

    with t_sat:
        c = st.columns(5)
        mode = c[0].selectbox("Mode", ["replay", "live"], help="live needs the MAP_KEY; replay steps through the bundled archive")
        plat = c[1].number_input("Watch-area latitude", -90.0, 90.0, 11.40, format="%.4f"); plon = c[2].number_input("Watch-area longitude", -180.0, 180.0, 76.70, format="%.4f")
        prad = c[3].slider("Radius (km)", 5, 150, 50); pmin = c[4].number_input("Poll every (min)", 1, 180, 10)
        rdate = st.date_input("Replay date", dt.date(2026, 4, 19), disabled=mode == "live")
        cl = st.columns(4)
        if cl[0].button("▶ Start FIRMS polling", type="primary"):
            SS.poller = live_feed.FirmsPoller(plat, plon, prad, 1, mode, str(rdate)); SS.poll_on = True; SS.poll_next = 0.0
        if cl[1].button("⏹ Stop polling"):
            SS.poll_on = False

        @st.fragment(run_every=5.0 if SS.get("poll_on") else None)
        def poll_panel():
            P = SS.get("poller")
            if not P:
                st.info("Not polling."); return
            if SS.get("poll_on") and time.time() >= SS.get("poll_next", 0):
                try:
                    new = P.poll(); SS.poll_next = time.time() + pmin * 60
                    if len(new):
                        inc = satellite.incidents(new)
                        for r in inc.itertuples():
                            did = svc_db.add_detection(dbc, f"firms_{P.mode}", None, None, float(r.lat), float(r.lon), payload=dict(n=int(r.n_hotspots)))
                            svc_db.raise_alert(dbc, did, "WATCH", f"New satellite hotspots ({int(r.n_hotspots)})",
                                               f"FIRMS VIIRS, FRP {r.frp_total_mw:.0f} MW", float(r.lat), float(r.lon))
                        SS.poll_last_new = new
                except Exception as e:
                    st.error(f"FIRMS poll failed: {e}"); SS.poll_next = time.time() + pmin * 60
            lg = pd.DataFrame(P.log)
            if len(lg):
                lg["time"] = pd.to_datetime(lg.ts, unit="s"); st.dataframe(lg[["time", "total", "new"]].iloc[::-1], hide_index=True, width="stretch", height=180)
                nxt = max(0, SS.get("poll_next", 0) - time.time())
                st.caption(f"Next poll in {nxt/60:.1f} min · {len(P.seen)} hotspots seen so far")
            nw = SS.get("poll_last_new")
            if nw is not None and len(nw):
                st.plotly_chart(ui.geo_map([dict(lat=a, lon=b, label=f"new hotspot FRP {f:.1f} MW", color="#ff3b30", group="new", size=10)
                                            for a, b, f in zip(nw.latitude, nw.longitude, nw.frp)], (plat, plon), 8, 360), width="stretch")
        poll_panel()

    with t_q:
        who = st.text_input("Operator name", "duty-officer")
        pend = svc_db.alerts(dbc, "pending")
        st.markdown(f"**{len(pend)} pending alert(s).** Confirm sends it through the configured hooks (SMS / WhatsApp / webhook / Telegram); "
                    "with no credentials set the message is logged as *dry run* and nothing leaves this computer.")
        from firevision.service import telegram as tg
        ch = [("Telegram bot", tg.configured(), "TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_IDS"), ("SMS (Twilio)", bool(os.environ.get("TWILIO_ACCOUNT_SID") and os.environ.get("ALERT_SMS_TO")), "TWILIO_* + ALERT_SMS_TO"),
              ("WhatsApp (Twilio)", bool(os.environ.get("TWILIO_ACCOUNT_SID") and os.environ.get("ALERT_WHATSAPP_TO")), "TWILIO_* + ALERT_WHATSAPP_TO"), ("Webhook", bool(os.environ.get("ALERT_WEBHOOK_URL")), "ALERT_WEBHOOK_URL")]
        st.markdown(" ".join(f"<span class='pill' style='border-color:{'#3fb950' if ok else '#6e7681'}' title='{env}'>{'●' if ok else '○'} {nm}: {'ready' if ok else 'not configured'}</span>"
                             for nm, ok, env in ch), unsafe_allow_html=True)
        if not tg.configured():
            st.caption("Telegram field bot: create a bot with @BotFather, set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_IDS in .env, then run "
                       "`python -m firevision.service.telegram`. Rangers can then /confirm or /reject alerts and send photos for checking.")
        for a in pend:
            with st.container(border=True):
                c1, c2 = st.columns([1, 3])
                if a["image_path"] and Path(a["image_path"]).exists(): c1.image(a["image_path"], width="stretch")
                c2.markdown(f"**#{a['id']} {a['level']} · {a['title']}**  \n{a['body']}  \n{dt.datetime.fromtimestamp(a['ts']):%H:%M:%S}"
                            + (f" · {a['lat']:.4f}, {a['lon']:.4f}" if a["lat"] is not None else ""))
                b1, b2, _ = c2.columns([1, 1, 3])
                if b1.button("✅ Confirm & send", key=f"ok{a['id']}"):
                    svc_db.decide(dbc, a["id"], who, True); SS.last_send = notify.send_confirmed(dbc, a["id"]); st.rerun()
                if b2.button("❌ Reject (false alarm)", key=f"no{a['id']}"):
                    svc_db.decide(dbc, a["id"], who, False, "operator: false alarm")
                    if a["image_path"] and Path(a["image_path"]).exists():
                        hn = ROOT / "data" / "hard_negatives"; hn.mkdir(parents=True, exist_ok=True)
                        import shutil; shutil.copy(a["image_path"], hn / Path(a["image_path"]).name)
                    st.rerun()
        if SS.get("last_send"):
            st.success("Last confirmation: " + "; ".join(f"{r['channel']} → {r['status']}" for r in SS.last_send))
        s = svc_db.stats(dbc); ui.kpi_cards([(k.replace("_", " "), str(v), "", "#4c8dff") for k, v in s.items()])
        hist = [a for a in svc_db.alerts(dbc, limit=50) if a["status"] != "pending"]
        if hist:
            st.dataframe(pd.DataFrame(hist)[["id", "level", "title", "status", "decided_by", "reason"]], hide_index=True, width="stretch")

# =====================================================================================================
elif page == PAGES[1]:
    ui.step_box("Choose a detection source", "Camera image or video (computer vision) or satellite hotspots (NASA FIRMS). "
                "After analysis press <b>➡ Create incident</b> to start forecasting and response.")
    t_img, t_vid, t_drone, t_tri, t_sat = st.tabs(["📷 Camera image", "🎥 Camera video", "🚁 Drone", "📐 Multi-camera triangulation", "🛰 Satellite (NASA FIRMS)"])
    SS.setdefault("tri_obs", [])

    def add_bearing_button(D, key):
        if st.button("📐 Add this bearing to triangulation", key=key, help="Collect bearings to the same smoke from 2+ cameras to fix its position"):
            SS.tri_obs.append(dict(camera=f"{key} #{len(SS.tri_obs) + 1}", lat=round(D["cam"][0], 5), lon=round(D["cam"][1], 5), bearing_deg=round(D["brg"], 1), sigma_deg=2.0))
            st.toast(f"Bearing {D['brg']:.0f}° added ({len(SS.tri_obs)} in the triangulation list)")

    def camera_pose(prefix):
        st.markdown("**Camera position** (used to place the fire on the map)")
        c = st.columns(5)
        lat = c[0].number_input("Camera latitude", -90.0, 90.0, 11.4000, format="%.4f", key=prefix + "lat")
        lon = c[1].number_input("Camera longitude", -180.0, 180.0, 76.6800, format="%.4f", key=prefix + "lon")
        hd = c[2].number_input("Camera heading (° from north)", 0, 359, 90, key=prefix + "hd", help="Direction the camera faces")
        fov = c[3].number_input("Horizontal field of view (°)", 10, 180, 60, key=prefix + "fov")
        meth = c[4].selectbox("Distance to fire", ["Auto: camera geometry + terrain (DEM)", "Auto: camera geometry, flat ground", "Manual"],
                              key=prefix + "meth", help="Auto: the ray through the bottom of the smoke/fire is intersected with the Copernicus 30 m "
                              "terrain model (or flat ground). Needs the camera height and tilt. Manual: type the distance.")
        c = st.columns(5)
        mast = c[0].number_input("Camera height above ground (m)", 0.0, 500.0, 15.0, 1.0, key=prefix + "mast")
        tilt = c[1].number_input("Camera tilt (° above horizon, − = down)", -60.0, 30.0, -1.0, 0.5, key=prefix + "tilt")
        vfov = c[2].number_input("Vertical FOV (°, 0 = from aspect)", 0, 120, 0, key=prefix + "vfov")
        ground = c[3].number_input("Camera ground elevation (m, 0 = from DEM)", 0.0, 6000.0, 0.0, 10.0, key=prefix + "gnd")
        dist = c[4].number_input("Manual distance (km)", 0.0, 50.0, 2.0, 0.5, key=prefix + "dist", disabled=not meth.startswith("Manual"),
                                 help="Also the fallback when the ray never meets the ground")
        return dict(lat=lat, lon=lon, hd=hd, fov=fov, dist=dist, meth=meth, mast=mast, tilt=tilt, vfov=vfov, ground=ground)

    with t_img:
        cu = st.columns([3, 2])
        up = cu[0].file_uploader("Upload a camera / drone image", type=["jpg", "jpeg", "png", "bmp", "webp"], key="img_up")
        samples = ["(none)"] + sorted(p_.name for p_ in (ROOT / "demo" / "images").glob("*.jpg"))
        samp = cu[1].selectbox("…or use a bundled sample (real D-Fire test images, CC0)", samples, key="img_sample")
        if up is None and samp != "(none)":
            up = SampleFile(ROOT / "demo" / "images" / samp)
        pose = camera_pose("i_")
        c = st.columns(3)
        cond = c[0].selectbox("Weather robustness test (synthetic overlay)", wxsim.CONDITIONS, help="Adds fog/night/rain/glare/haze to the image to see how the model copes")
        nadir = c[1].checkbox("Top-down drone image", False, help="If ticked, give the ground width of the image to estimate burning area")
        gw = c[2].number_input("Ground width of image (m)", 10, 5000, 300, disabled=not nadir)
        if up and st.button("🔍 Analyse image", type="primary"):
            pipe, _ = load_cv()
            img = cv2.cvtColor(cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            img = wxsim.apply(img, cond, seed=0)
            t0 = time.time(); p = pipe.classify(img, tiles=True); boxes = pipe.detect(img, 0.2); ms = (time.time() - t0) * 1000
            m = cvf.measure_image(img, p, boxes)
            seg = load_seg().predict(img) if max(p["fire"], p["smoke"]) >= 0.3 else None
            if seg:   # learned masks replace the colour heuristics for area and severity
                m["flame_pixel_frac"], m["smoke_pixel_frac"] = seg["fire_frac"], seg["smoke_frac"]
                m["area_source"] = "DINOv2 patch segmenter"
                sev = float(np.clip(p["fire"] * (6 * seg["fire_frac"] + 0.5 * m["flame_brightness"]) + 0.5 * p["smoke"] * min(1, 4 * seg["smoke_frac"]), 0, 1))
                m["severity_index"] = sev
                if m["severity_class"] != "none":
                    m["severity_class"] = "small / early" if sev < 0.25 else ("established" if sev < 0.6 else "large / intense")
                    m["init_radius_cells"] = {"small / early": 1, "established": 2, "large / intense": 3}[m["severity_class"]]
            flat, flon, brg, rinfo = range_fire(pose, img.shape, seg, boxes); m.update(rinfo)
            if nadir:
                m["burning_area_ha_est"] = cvf.area_from_nadir(m["flame_pixel_frac"], gw, img.shape[0] / img.shape[1])
            vis = draw(img if seg is None else overlay_masks(img, seg), boxes, p)
            SS.det_img = dict(img=vis, raw=img, m=m, boxes=boxes, lat=flat, lon=flon, brg=brg, ms=ms, cam=(pose["lat"], pose["lon"]), seg=seg is not None)
        D = SS.get("det_img")
        if D:
            m = D["m"]; alarm = m["severity_class"] != "none"
            ui.kpi_cards([("Verdict", "FIRE" if m["p_fire"] >= 0.5 else ("SMOKE" if m["p_smoke"] >= 0.5 else "CLEAR"), m["severity_class"], "#ff3b30" if alarm else "#3fb950"),
                          ("P(fire)", f"{m['p_fire']:.2f}", "ConvNeXt + DINOv2 ensemble", "#ff9500"),
                          ("P(smoke)", f"{m['p_smoke']:.2f}", "threshold 0.44", "#8b949e"),
                          ("Fire area in image", f"{100*m['flame_pixel_frac']:.2f}%", m.get("area_source", "flame-colour pixels"), "#ffd60a"),
                          ("Smoke area in image", f"{100*m['smoke_pixel_frac']:.1f}%", f"{m['n_smoke_boxes']} smoke box(es)", "#5ac8fa"),
                          ("Severity index", f"{m['severity_index']:.2f}", f"→ initial fire radius {m['init_radius_cells']} cell(s)", "#af52de"),
                          ("Fire location", fmt_ll(D["lat"], D["lon"]), f"bearing {D['brg']:.0f}° from camera", "#4c8dff")])
            c1, c2 = st.columns([3, 2])
            c1.image(D["img"], caption=f"{len(D['boxes'])} YOLO box(es) · {D['ms']:.0f} ms" + (" · red = fire mask, blue = smoke mask (segmenter)" if D.get("seg") else ""), width="stretch")
            with c1.expander("🧠 Why did the model decide this? (Grad-CAM explainability)"):
                st.caption("Heat maps of the image regions that pushed the deployed classifier towards each class: Grad-CAM on ConvNeXt-T and "
                           "gradient × token on DINOv2, averaged. Pointing-game check on 600 D-Fire test images: see Model evidence.")
                if st.button("Compute explanation", key="xai_go"):
                    ex = load_explainer()
                    SS.det_img["xai"] = {k: ex.explain(D["raw"], i) for i, k in enumerate(("fire", "smoke"))}
                if D.get("xai"):
                    from firevision.explain import overlay as cam_overlay
                    xc = st.columns(2)
                    for col, k in zip(xc, ("fire", "smoke")):
                        col.image(cam_overlay(D["raw"], D["xai"][k]["cam"]), caption=f"evidence for {k} (P = {D['xai'][k]['prob']:.2f})", width="stretch")
            with c2:
                st.markdown("**Variables extracted from the image → used by the simulation**")
                st.dataframe(pd.DataFrame([(k, round(v, 4) if isinstance(v, float) else v) for k, v in m.items()], columns=["variable", "value"]).astype({"value": str}),
                             hide_index=True, width="stretch", height=380)
                st.plotly_chart(ui.geo_map([dict(lat=D["cam"][0], lon=D["cam"][1], label="camera", color="#4c8dff", group="camera", size=12),
                                            dict(lat=D["lat"], lon=D["lon"], label="estimated fire", color="#ff3b30", group="fire", size=16)],
                                           (D["lat"], D["lon"]), 11, 260), width="stretch")
            if m.get("range_method"):
                st.caption(f"Fire position: {m['range_method']}, {m['distance_km']:.2f} km at bearing {D['brg']:.0f}°"
                           + (f", plume top ≈ {m['plume_top_agl_m']:.0f} m above ground" if m.get("plume_top_agl_m") == m.get("plume_top_agl_m") and m.get("plume_top_agl_m") is not None else ""))
            add_bearing_button(D, "img")
            if alarm:
                if st.button("➡ Create incident from this detection", type="primary", key="mk_img"):
                    build_incident(D["lat"], D["lon"], "Camera image (CV)", centers_ll=[(D["lat"], D["lon"])],
                                   radius=max(1, m["init_radius_cells"]), cv=m)
                    goto(2)
            else:
                st.success("No fire or smoke: no incident needed.")

    with t_vid:
        cu = st.columns([3, 2])
        upv = cu[0].file_uploader("Upload a camera video / time-lapse", type=["mp4", "avi", "mov", "mkv"], key="vid_up")
        vsamples = ["(none)"] + sorted(p_.name for p_ in (ROOT / "demo").glob("*.mp4"))
        vsamp = cu[1].selectbox("…or use a bundled sample (real Pyronear camera, Apache-2.0)", vsamples, key="vid_sample")
        if upv is None and vsamp != "(none)":
            upv = SampleFile(ROOT / "demo" / vsamp)
        vpose = camera_pose("v_")
        c = st.columns(3)
        fps_s = c[0].number_input("Frames analysed per second of video", 0.1, 10.0, 1.0, 0.1)
        maxf = c[1].number_input("Max frames", 5, 300, 60)
        SS.use_smoke_wind = c[2].checkbox("Use smoke-drift wind direction in the simulation", SS.get("use_smoke_wind", False),
                                          help="Overrides the wind direction with the direction inferred from smoke motion")
        st.caption("Demo videos are in the `demo/` folder (real Pyronear camera frames, Apache-2.0).")
        if upv and st.button("🔍 Analyse video", type="primary"):
            pipe, vs = load_cv()
            tmp = tempfile.NamedTemporaryFile(suffix=Path(upv.name).suffix, delete=False); tmp.write(upv.getvalue()); tmp.close()
            cap = cv2.VideoCapture(tmp.name); vfps = cap.get(cv2.CAP_PROP_FPS) or 25; total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            step = max(1, int(round(vfps / fps_s))); idx = list(range(0, max(total, 1), step))[:int(maxf)]
            rows, cps, frames, prev, dxs = [], [], [], None, []
            bar = st.progress(0.0, "Scoring frames...")
            for j, i in enumerate(idx):
                cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
                if not ok: break
                rgb_ = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                cp = vs.crop_probs(rgb_); cps.append(cp)
                p = dict(fire=float(cp[:, 0].max()), smoke=float(cp[:, 1].max()))
                fm = cvf.flame_mask(rgb_)
                hsv = cv2.cvtColor(rgb_, cv2.COLOR_RGB2HSV); grey = (hsv[..., 1] < 60) & (hsv[..., 2] > 90)
                if prev is not None and max(p.values()) >= 0.5:
                    dx, dy, npx = cvf.smoke_drift(prev, rgb_, grey | fm); dxs.append(dx)
                prev = rgb_
                rows.append(dict(time_s=i / vfps, fire=p["fire"], smoke=p["smoke"], flame_frac=float(fm.mean()) if p["fire"] >= 0.5 else 0.0))
                frames.append(cv2.resize(rgb_, (960, int(rgb_.shape[0] * 960 / rgb_.shape[1]))))
                bar.progress((j + 1) / len(idx), f"Scoring frame {j+1}/{len(idx)}")
            cap.release(); os.unlink(tmp.name)
            df = pd.DataFrame(rows); df["gru"] = vs.gru_scores(np.array(cps)); df["alert"] = df.gru >= vs.th
            j = int(df.alert.idxmax()) if df.alert.any() else int(df[["fire", "smoke"]].max(1).idxmax())
            boxes = pipe.detect(frames[j], 0.2)
            m = cvf.measure_image(frames[j], dict(fire=df.fire[j], smoke=df.smoke[j]), boxes)
            gr = cvf.growth_rate(df.time_s[df.alert | (df.fire > 0.5)], df.flame_frac[df.alert | (df.fire > 0.5)])
            wfrom, wtext = cvf.drift_to_wind(float(np.sum(dxs)), vpose["hd"])
            seg = load_seg().predict(frames[j])
            flat, flon, brg, rinfo = range_fire(vpose, frames[j].shape, seg, boxes); m.update(rinfo)
            SS.det_vid = dict(df=df, frame=draw(frames[j], boxes), j=j, m=m, growth=gr, wfrom=wfrom, wtext=wtext, lat=flat, lon=flon, brg=brg, cam=(vpose["lat"], vpose["lon"]))
        D = SS.get("det_vid")
        if D:
            df = D["df"]; al = df.alert.any(); t_al = df.time_s[df.alert.idxmax()] if al else None
            ui.kpi_cards([("GRU temporal alert", "ALERT" if al else "NO ALERT", f"first at t = {t_al:.0f} s" if al else "no sustained smoke/fire", "#ff3b30" if al else "#3fb950"),
                          ("Frames in alert", f"{int(df.alert.sum())}/{len(df)}", "GRU ≥ val-tuned threshold", "#ff9500"),
                          ("Peak P(fire) · P(smoke)", f"{df.fire.max():.2f} · {df.smoke.max():.2f}", "tiles: full + 2×2", "#ffd60a"),
                          ("Flame-area growth", f"{D['growth']:+.1f} %/min" if D["growth"] is not None else "n/a", "log-linear fit over alert frames", "#af52de"),
                          ("Wind evidence (smoke drift)", f"{D['wfrom']:.0f}°" if D["wfrom"] is not None else "none", D["wtext"][:60], "#5ac8fa"),
                          ("Fire location", fmt_ll(D["lat"], D["lon"]), f"bearing {D['brg']:.0f}°", "#4c8dff")])
            c1, c2 = st.columns([3, 2])
            fig = go.Figure()
            for col, color in (("fire", "#ff3b30"), ("smoke", "#8b949e"), ("gru", "#ff9500")):
                fig.add_trace(go.Scatter(x=df.time_s, y=df[col], name=col if col != "gru" else "GRU alert probability", line=dict(color=color)))
            fig.add_hline(y=load_cv()[1].th, line_dash="dot", annotation_text="GRU alert threshold")
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=30, b=0), title="Per-frame probabilities and temporal alert",
                              paper_bgcolor="#0d1117", plot_bgcolor="#0d1117", font=dict(color="#e6edf3"), xaxis_title="video time (s)")
            c1.plotly_chart(fig, width="stretch")
            c1.image(D["frame"], caption=f"Key frame (t = {df.time_s[D['j']]:.0f} s) with YOLO boxes", width="stretch")
            with c2:
                st.markdown("**Variables extracted from the video → simulation inputs**")
                v = dict(D["m"]); v.update(growth_pct_per_min=D["growth"], smoke_drift_wind_from_deg=D["wfrom"], first_alert_s=t_al)
                st.dataframe(pd.DataFrame([(k, round(x, 4) if isinstance(x, float) else x) for k, x in v.items()], columns=["variable", "value"]).astype({"value": str}),
                             hide_index=True, width="stretch", height=420)
            st.caption(f"Fire position: {D['m'].get('range_method')}, {D['m'].get('distance_km', 0):.2f} km at bearing {D['brg']:.0f}°")
            add_bearing_button(D, "vid")
            if al or D["m"]["severity_class"] != "none":
                if st.button("➡ Create incident from this video detection", type="primary"):
                    build_incident(D["lat"], D["lon"], "Camera video (CV + GRU)", centers_ll=[(D["lat"], D["lon"])],
                                   radius=max(1, D["m"]["init_radius_cells"]), cv=v, wind_evidence=D["wfrom"])
                    goto(2)

    with t_drone:
        st.caption("Drone photo or video frame + its GPS/gimbal telemetry → fire and smoke mapped on the ground, with burning area from the "
                   "projected segmentation mask (flat ground at take-off level). Telemetry is read from DJI photo metadata (EXIF/XMP) "
                   "or a DJI flight-log subtitle file (.SRT); otherwise type it in.")
        cu = st.columns([3, 2])
        dup = cu[0].file_uploader("Drone photo or video", type=["jpg", "jpeg", "png", "mp4", "mov"], key="drone_up")
        srt = cu[1].file_uploader("Flight log subtitles (.SRT, optional, for video)", type=["srt", "txt"], key="drone_srt")
        tel = {}
        if dup is not None and Path(dup.name).suffix.lower() in (".jpg", ".jpeg"):
            try:
                tel = geo.exif_telemetry(dup.getvalue())
            except Exception:
                tel = {}
        recs = geo.parse_srt(srt.getvalue().decode("utf-8", "ignore")) if srt is not None else []
        vt = 0.0
        if dup is not None and Path(dup.name).suffix.lower() in (".mp4", ".mov"):
            vt = st.slider("Video time to analyse (s)", 0.0, 600.0, 0.0, 0.5, key="drone_t")
        if recs:
            r0 = min(recs, key=lambda r: abs(r["t_s"] - vt))
            tel = dict(lat=r0["lat"], lon=r0["lon"], RelativeAltitude=r0.get("rel_alt"), GimbalYawDegree=r0.get("gb_yaw"), GimbalPitchDegree=r0.get("gb_pitch"))
            st.caption(f"Telemetry from SRT at t = {r0['t_s']:.1f} s ({len(recs)} records)")
        elif tel:
            st.caption("Telemetry read from photo metadata: " + ", ".join(f"{k} {v:.5g}" for k, v in tel.items()))
        c = st.columns(6)
        d_lat = c[0].number_input("Drone latitude", -90.0, 90.0, float(tel.get("lat") or 11.4000), format="%.5f", key="d_lat")
        d_lon = c[1].number_input("Drone longitude", -180.0, 180.0, float(tel.get("lon") or 76.6800), format="%.5f", key="d_lon")
        d_alt = c[2].number_input("Height above ground (m)", 5.0, 1500.0, float(tel.get("RelativeAltitude") or 120.0), 5.0, key="d_alt")
        d_yaw = c[3].number_input("Camera yaw (° from north)", -180.0, 360.0, float(tel.get("GimbalYawDegree") or 0.0), 1.0, key="d_yaw")
        d_pitch = c[4].number_input("Gimbal pitch (°, −90 = down)", -90.0, 0.0, float(tel["GimbalPitchDegree"]) if tel.get("GimbalPitchDegree") is not None else -90.0, 1.0, key="d_pitch")
        d_fov = c[5].number_input("Horizontal FOV (°)", 20.0, 130.0, 73.7, 0.1, key="d_fov", help="Horizontal field of view of the drone camera (see its spec sheet)")
        if dup is not None and st.button("🔍 Analyse drone view", type="primary", key="drone_go"):
            if Path(dup.name).suffix.lower() in (".mp4", ".mov"):
                tmp = tempfile.NamedTemporaryFile(suffix=Path(dup.name).suffix, delete=False); tmp.write(dup.getvalue()); tmp.close()
                cap = cv2.VideoCapture(tmp.name); cap.set(cv2.CAP_PROP_POS_MSEC, vt * 1000); ok, fr = cap.read(); cap.release(); os.unlink(tmp.name)
                img = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if ok else None
            else:
                img = cv2.cvtColor(cv2.imdecode(np.frombuffer(dup.getvalue(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            if img is None:
                st.error("Could not read a frame at that time.")
            else:
                pipe, _ = load_cv(); p = pipe.classify(img, tiles=True); boxes = pipe.detect(img, 0.2); seg = load_seg().predict(img)
                fp = geo.drone_mask_footprint(seg["fire_mask"], d_lat, d_lon, d_alt, d_yaw, d_pitch, d_fov)
                sp = geo.drone_mask_footprint(seg["smoke_mask"], d_lat, d_lon, d_alt, d_yaw, d_pitch, d_fov)
                H, W = img.shape[:2]
                foot = [geo.drone_pixel_to_ground(d_lat, d_lon, d_alt, d_yaw, d_pitch, d_fov, W, H, x, y) for x, y in ((0, H), (W, H), (W, 0), (0, 0))]
                dets = []
                for b in boxes:
                    x1, y1, x2, y2 = b["xyxy"]
                    g = geo.drone_pixel_to_ground(d_lat, d_lon, d_alt, d_yaw, d_pitch, d_fov, W, H, (x1 + x2) / 2, y2 if d_pitch > -80 else (y1 + y2) / 2)
                    if g: dets.append(dict(cls=b["cls"], conf=round(b["conf"], 2), lat=round(g[0], 6), lon=round(g[1], 6), slant_m=round(g[2])))
                SS.det_drone = dict(img=draw(overlay_masks(img, seg), boxes, p), p=p, fire=fp, smoke=sp, dets=dets, foot=foot, drone=(d_lat, d_lon),
                                    gsd=geo.drone_gsd_m(d_alt, d_fov, W, d_pitch))
        D = SS.get("det_drone")
        if D:
            f = D["fire"]
            tgt = (f["lat"], f["lon"]) if f["lat"] else ((D["dets"][0]["lat"], D["dets"][0]["lon"]) if D["dets"] else None)
            ui.kpi_cards([("P(fire) · P(smoke)", f"{D['p']['fire']:.2f} · {D['p']['smoke']:.2f}", "deployed classifier", "#ff9500"),
                          ("Burning area (ground)", f"{f['area_ha']:.3f} ha", "projected fire mask", "#ff3b30"),
                          ("Smoke footprint", f"{D['smoke']['area_ha']:.2f} ha", "projected smoke mask", "#8b949e"),
                          ("Ground resolution", f"{100*D['gsd']:.1f} cm/px", "at image centre", "#5ac8fa"),
                          ("Fire position", fmt_ll(*tgt) if tgt else "none", f"{len(D['dets'])} box(es) mapped", "#4c8dff")])
            c1, c2 = st.columns([3, 2])
            c1.image(D["img"], caption="red = fire mask, blue = smoke mask, boxes = YOLO", width="stretch")
            pts = [dict(lat=D["drone"][0], lon=D["drone"][1], label="drone", color="#4c8dff", group="drone", size=12)]
            pts += [dict(lat=d["lat"], lon=d["lon"], label=f"{d['cls']} {d['conf']}", color="#ff3b30" if d["cls"] == "fire" else "#8b949e", group=d["cls"], size=12) for d in D["dets"]]
            if f["lat"]: pts.append(dict(lat=f["lat"], lon=f["lon"], label=f"fire centroid {f['area_ha']:.3f} ha", color="#ffd60a", group="fire centroid", size=16))
            fl = [q for q in D["foot"] if q]
            lines = [dict(lats=[q[0] for q in fl] + [fl[0][0]], lons=[q[1] for q in fl] + [fl[0][1]], color="#5ac8fa", name="camera footprint")] if len(fl) == 4 else []
            c2.plotly_chart(ui.geo_map(pts, tgt or D["drone"], 15, 360, lines=lines), width="stretch")
            if D["dets"]: c2.dataframe(pd.DataFrame(D["dets"]), hide_index=True, width="stretch")
            if tgt and max(D["p"]["fire"], D["p"]["smoke"]) >= 0.5 and st.button("➡ Create incident from the drone detection", type="primary", key="mk_drone"):
                build_incident(tgt[0], tgt[1], "Drone (CV + telemetry)", centers_ll=[tgt], radius=1 if f["area_ha"] < 1 else 2,
                               cv=dict(p_fire=D["p"]["fire"], p_smoke=D["p"]["smoke"], burning_area_ha=f["area_ha"]))
                goto(2)

    with t_tri:
        st.caption("Two or more cameras that see the same smoke each give a bearing. The fire is where the bearings cross "
                   "(weighted least squares, weights from the bearing uncertainty and range), with a 95% uncertainty ellipse. "
                   "Add bearings with the 📐 button after analysing an image or video, or type them here. The two starting rows are an EXAMPLE.")
        df0 = pd.DataFrame(SS.tri_obs or [dict(camera="example cam A", lat=11.40, lon=76.60, bearing_deg=45.0, sigma_deg=2.0),
                                          dict(camera="example cam B", lat=11.40, lon=76.70, bearing_deg=315.0, sigma_deg=2.0)])
        ed = st.data_editor(df0, num_rows="dynamic", width="stretch", key=f"tri_ed{len(SS.tri_obs)}",
                            column_config={"bearing_deg": st.column_config.NumberColumn("bearing (° from north)"), "sigma_deg": st.column_config.NumberColumn("uncertainty (°)")})
        cc = st.columns([1, 1, 4])
        go_tri = cc[0].button("📐 Triangulate", type="primary", key="tri_go")
        if cc[1].button("Clear list", key="tri_clear"):
            SS.tri_obs = []; SS.pop("det_tri", None); st.rerun()
        if go_tri:
            E = ed.dropna(subset=["lat", "lon", "bearing_deg"])
            obs = [dict(lat=float(r.lat), lon=float(r.lon), bearing_deg=float(r.bearing_deg), sigma_deg=float(r.sigma_deg) if r.sigma_deg == r.sigma_deg else 2.0) for r in E.itertuples()]
            spread_m = max((geo_dist_m(a, b) for a in obs for b in obs), default=0)
            SS.det_tri = dict(obs=obs, res=geo.triangulate(obs) if len(obs) >= 2 and spread_m >= 100 else None, names=[str(x) for x in E.camera], spread_m=spread_m)
        D = SS.get("det_tri")
        if D:
            t = D["res"]
            if not t:
                st.error("Need bearings from at least two cameras at different positions (≥100 m apart) whose lines are not parallel."
                         if D.get("spread_m", 1e9) >= 100 else "All bearings come from the same camera position: triangulation needs a second camera site.")
            else:
                if not t["all_in_front"]: st.warning("The crossing point lies BEHIND at least one camera: check the bearings.")
                ui.kpi_cards([("Fire position", fmt_ll(t["lat"], t["lon"]), f"{len(D['obs'])} cameras", "#ff3b30"),
                              ("95% ellipse", f"{t['ellipse_major_m']:.0f} × {t['ellipse_minor_m']:.0f} m", f"major axis {t['ellipse_orientation_deg']:.0f}°", "#ff9500"),
                              ("Ranges", " · ".join(f"{x:.1f}" for x in t["ranges_km"]) + " km", "camera → fire", "#4c8dff"),
                              ("RMS miss", f"{t['rms_miss_m']:.0f} m", "bearing lines vs solution", "#8b949e")])
                lines = []
                for o, nm in zip(D["obs"], D["names"]):
                    la, lo = geo.bearing_line(o["lat"], o["lon"], o["bearing_deg"], max(t["ranges_km"]) * 1.4)
                    lines.append(dict(lats=la, lons=lo, color="#4c8dff", name=f"bearing {nm}", legend=False))
                la, lo = geo.ellipse_points(t); lines.append(dict(lats=la, lons=lo, color="#ff9500", name="95% ellipse"))
                pts = [dict(lat=o["lat"], lon=o["lon"], label=nm, color="#4c8dff", group="camera", size=11) for o, nm in zip(D["obs"], D["names"])]
                pts.append(dict(lat=t["lat"], lon=t["lon"], label="triangulated fire", color="#ff3b30", group="fire", size=16))
                st.plotly_chart(ui.geo_map(pts, (t["lat"], t["lon"]), 11, 460, lines=lines), width="stretch")
                if st.button("➡ Create incident at the triangulated position", type="primary", key="mk_tri"):
                    build_incident(t["lat"], t["lon"], "Multi-camera triangulation", centers_ll=[(t["lat"], t["lon"])], radius=1,
                                   note=f"{len(D['obs'])} bearings, 95% ellipse {t['ellipse_major_m']:.0f}x{t['ellipse_minor_m']:.0f} m")
                    goto(2)

    with t_sat:

        mode = st.radio("Mode", ["Replay real archive (offline)", "LIVE (needs MAP_KEY)"], horizontal=True,
                        help="Replay = bundled real FIRMS VIIRS detections 2013–2026 for 76–77°E, 11–12°N")
        c = st.columns(4)
        slat = c[0].number_input("Search centre latitude", -90.0, 90.0, 11.40, format="%.4f")
        slon = c[1].number_input("Search centre longitude", -180.0, 180.0, 76.70, format="%.4f")
        rad = c[2].slider("Radius (km)", 5, 150, 40)
        days = c[3].slider("Days back", 1, 5, 1)
        date = st.date_input("Replay date", dt.date(2026, 4, 19), disabled=mode.startswith("LIVE"))
        if st.button("🛰 Fetch hotspots", type="primary"):
            try:
                if mode.startswith("LIVE"):
                    hs = satellite.live(slat, slon, rad, days)
                else:
                    hs = satellite.replay(str(date), days)
                    hs = hs[[satellite.firms.haversine_km(slat, slon, a, b) <= rad for a, b in zip(hs.latitude, hs.longitude)]].reset_index(drop=True)
                SS.det_sat = dict(hs=hs, inc=satellite.incidents(hs), mode=mode, center=(slat, slon))
            except Exception as e:
                st.error(f"FIRMS query failed: {e}")
        D = SS.get("det_sat")
        if D:
            hs, incs = D["hs"], D["inc"]
            ui.kpi_cards([("Hotspots", str(len(hs)), D["mode"], "#ff3b30"), ("Incidents (clusters ≤2 km)", str(len(incs)), "single-linkage", "#ff9500"),
                          ("Total FRP", f"{hs.frp.sum():.0f} MW" if len(hs) else "0", "fire radiative power", "#ffd60a")])
            if len(hs):
                pts = [dict(lat=a, lon=b, label=f"FRP {f:.1f} MW {d} {t}", color="#ff3b30", group="hotspot", size=8 + min(f, 30) / 2)
                       for a, b, f, d, t in zip(hs.latitude, hs.longitude, hs.frp, hs.acq_date, hs.acq_time)]
                pts += [dict(lat=r.lat, lon=r.lon, label=f"incident {r.incident}: {r.n_hotspots} hotspots", color="#ffd60a", group="incident centre", size=14)
                        for r in incs.itertuples()]
                c1, c2 = st.columns([3, 2])
                c1.plotly_chart(ui.geo_map(pts, D["center"], 9, 470), width="stretch")
                c2.dataframe(incs, hide_index=True, width="stretch", height=300)
                pick = c2.selectbox("Incident to respond to", incs.incident.tolist(), format_func=lambda i: f"incident {i} ({int(incs.set_index('incident').n_hotspots[i])} hotspots)")
                if c2.button("➡ Create incident from this cluster", type="primary"):
                    r = incs.set_index("incident").loc[pick]
                    near = [i for i in range(len(hs)) if satellite.firms.haversine_km(r.lat, r.lon, hs.latitude[i], hs.longitude[i]) < 4]
                    build_incident(float(r.lat), float(r.lon), f"Satellite: NASA FIRMS ({D['mode'].split(' (')[0]})", hotspots=hs.iloc[near], radius=1,
                                   note=f"{int(r.n_hotspots)} hotspots, FRP {r.frp_total_mw:.0f} MW")
                    goto(2)
            else:
                st.info("No hotspots for this area and period.")

# =====================================================================================================
elif not has_incident():
    st.warning("No active incident. Open **Detect fire** or press **Load demo** in the sidebar.")

elif page == PAGES[2]:
    I, S = SS.inc, SS.S; L, g = I["L"], I["grid"]
    if I["warn"]: st.warning(I["warn"])
    w0 = S.current_weather(); emc = emc_simard(w0.temp_c, w0.rh_pct)
    ui.kpi_cards([("Source", I["source"].split(":")[0], I["source"][:48], "#ff3b30"),
                  ("Location", fmt_ll(I["lat"], I["lon"]), f"grid 6.4×6.4 km · EPSG:{I['info']['epsg']}", "#4c8dff"),
                  ("Initial fire", f"{len(I['ignitions'])} ha", f"{len(I['ign_centers'])} ignition point(s), radius {I['radius']}", "#ff9500"),
                  ("Weather", I["weather_mode"].split(":")[0].split(" (")[0].split(" +")[0], I["weather_mode"][:90], "#5ac8fa"),
                  ("Wind now", f"{w0.wind_ms:.1f} m/s", f"from {w0.wind_from_deg:.0f}°", "#af52de"),
                  ("Dead fuel moisture", f"{100*emc:.1f}%", f"T {w0.temp_c:.0f} °C · RH {w0.rh_pct:.0f}% (Simard EMC)", "#ffd60a"),
                  ("Fire weather index", f"{fire_factors(w0.wind_ms, w0.wind_from_deg, w0.temp_c, w0.rh_pct)['ffwi']:.0f}/100", "Fosberg FFWI", "#ff9500"),
                  ("Terrain", f"{I['info']['elevation_range_m'][0]:.0f}–{I['info']['elevation_range_m'][1]:.0f} m", f"mean slope {I['info']['slope_mean_deg']:.1f}°", "#3fb950")])
    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(ui.fire_map(L, S.sim.state.state, S.sim.state.intensity, title="Fire on terrain (hillshade + land cover)", height=380, wind=w0), width="stretch")
    c2.plotly_chart(ui.heat(L["elevation"], "Elevation (m) — Copernicus DEM", "earth", unit="m"), width="stretch")
    c3.plotly_chart(ui.heat(L["slope"], "Slope (°) — drives uphill spread", "magma", unit="°"), width="stretch")
    lc = pd.Series(I["info"]["landcover_cells"]).rename(lambda k: f"{ui.LC_NAMES.get(int(k), k)} ({k})")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Fuel / land cover (ESA WorldCover 2021) → fuel model (estimated parameters)**")
        fu = pd.DataFrame([dict(cover=ui.LC_NAMES.get(k, k), cells_ha=int(I["info"]["landcover_cells"].get(k, I["info"]["landcover_cells"].get(str(k), 0))),
                                burnable=v["burnable"], spread_R0_m_min=v["r0_m_min"], fuel_load_kg_m2=v["load_kg_m2"],
                                wind_sensitivity=v.get("wind_sens", 1.0), moisture_ext=v["mx"]) for k, v in cfg["fuels"].items()])
        st.dataframe(fu[fu.cells_ha > 0], hide_index=True, width="stretch")
        if I.get("cv"):
            st.markdown("**Computer-vision inputs used for this incident**")
            st.dataframe(pd.DataFrame([(k, round(v, 4) if isinstance(v, float) else v) for k, v in I["cv"].items()], columns=["variable", "value"]).astype({"value": str}),
                         hide_index=True, width="stretch", height=250)
    with c2:
        st.markdown(f"**Weather timeline used by the simulator** — {I['weather_mode']}")
        if I["live_wx"]:
            st.dataframe(pd.DataFrame(I["wx"]["hourly"][:9]), hide_index=True, width="stretch", height=250)
        elif I["wx"] and "error" in I["wx"]:
            st.caption(f"Live weather not reachable here: {I['wx']['error'][:120]}")
        st.markdown("**Physics parameters (config/default.yaml; ESTIMATED where marked in the file)**")
        ph = cfg["physics"]
        st.dataframe(pd.DataFrame([(k, v) for k, v in ph.items()], columns=["parameter", "value"]).astype(str), hide_index=True, width="stretch", height=250)
    st.markdown("---")
    st.markdown("<div class='navh'>Resources on the ground: stations, depots, helipads, water points, roads</div>", unsafe_allow_html=True)
    cr = st.columns([2, 3])
    rf = cr[0].file_uploader("Resource file (CSV: name,type,lat,lon[,capacity] or GeoJSON incl. roads)", type=["csv", "geojson", "json"], key="res_up",
                             help="From your forest department, or OpenStreetMap via scripts/28_fetch_osm_resources.py")
    if rf is not None:
        try:
            SS.res_pending = res_mod.load(rf.getvalue(), rf.name)
        except Exception as e:
            cr[0].error(f"Could not read the file: {e}")
    RP = SS.get("res_pending") or SS.get("resources")
    if RP:
        tab = res_mod.eta_table(RP, I["lat"], I["lon"], cfg)
        cr[1].dataframe(tab, hide_index=True, width="stretch", height=220)
        pts = [dict(lat=r.lat, lon=r.lon, label=f"{r.name} ({r.type})", color={"fire_station": "#4c8dff", "depot": "#4c8dff", "helipad": "#ef476f"}.get(r.type, "#5ac8fa"),
                    group=r.type, size=11) for r in RP["points"].itertuples()] + [dict(lat=I["lat"], lon=I["lon"], label="fire", color="#ff3b30", group="fire", size=16)]
        cr[0].plotly_chart(ui.geo_map(pts, (I["lat"], I["lon"]), 10, 300), width="stretch")
        cr[1].caption(f"{len(RP['points'])} facilities, {len(RP['roads'])} road lines. Response times are ESTIMATES (1.4 × straight line at road speed + dispatch delay).")
        if SS.get("res_pending") and cr[1].button("Use these resources in the simulation", icon=":material/local_shipping:", type="primary"):
            SS.resources = SS.res_pending; SS.res_pending = None; start_session(); bump_wx()
            st.toast("Units now start at your stations, engines refill at the nearest water point and drive at road speed on roads", icon="🚒"); st.rerun()
        if SS.get("resources"):
            st.success("Simulation uses your resources: layers " + ", ".join(I.get("res_layers", [])) + " (inside the 6.4 km grid).")
    else:
        cr[1].info("No resource file loaded: units start at built-up areas and refill there; engine speed comes from terrain only.")
    st.markdown("<div class='navh'>Incident settings: fire size, weather source, resources</div>", unsafe_allow_html=True)
    with st.form("rebuild"):
        c = st.columns(4)
        wm = c[0].radio("Weather", ["Live (if available)", "Manual"], index=0 if I["live_wx"] else 1)
        mw = c[1].slider("Manual wind (m/s)", 0.0, 20.0, float(round(w0.wind_ms)), 0.5)
        md = c[1].slider("Manual wind FROM (°)", 0, 359, int(w0.wind_from_deg))
        mt = c[2].slider("Temperature (°C)", 0.0, 45.0, float(round(w0.temp_c)), 0.5)
        mr = c[2].slider("Relative humidity (%)", 5.0, 100.0, float(round(w0.rh_pct)), 1.0)
        rad = c[3].slider("Initial fire radius (cells of 100 m)", 0, 5, int(I["radius"]))
        st.markdown("**Resources available to dispatch**")
        c = st.columns(4)
        fl = SS.get("fleet", dict(crew=3, engine=2, helicopter=1))
        nc = c[0].slider("Ground crews (hand line, ≤350 kW/m)", 0, 8, fl["crew"])
        ne = c[1].slider("Engines (water, ≤1700 kW/m, slope ≤15°)", 0, 6, fl["engine"])
        nh = c[2].slider("Helicopters (bucket drops, ≤4000 kW/m)", 0, 3, fl["helicopter"])
        strat = c[3].selectbox("Dispatch strategy", list(ui.STRAT_LABEL)[1:], index=2, format_func=lambda s: ui.STRAT_LABEL[s])
        if st.form_submit_button("🔁 Rebuild incident with these settings", type="primary"):
            SS.fleet = dict(crew=nc, engine=ne, helicopter=nh); SS.strategy = strat
            if wm == "Manual" or not I["live_wx"]:
                I["weather_steps"] = [dict(wind_ms=mw, wind_from_deg=float(md), temp_c=mt, rh_pct=mr) for _ in range(SS.duration_steps)]
                I["weather_mode"] = "MANUAL (operator)"
            if rad != I["radius"]:
                I["radius"] = rad; I["ignitions"] = inc_mod.ignition_cells(L, I["ign_centers"], rad)
            start_session(); st.rerun()

    st.markdown('---'); what_if('wi2')

elif page == PAGES[3]:
    I, S = SS.inc, SS.S; L = I["L"]
    ui.step_box("How it is computed", "Rothermel-structured cellular automaton on 100 m cells: spread rate from fuel (land cover), slope, wind "
                "(vector sum, elliptical head), and dead-fuel moisture from temperature + humidity. 24 ensemble members perturb wind, "
                "humidity and fuel to give P10–P90 ranges. Forecast assumes no further suppression.")
    st.caption(calibration_note())
    fc = S.forecast(); w = S.current_weather()
    h = st.select_slider("Horizon shown on the map", cfg["forecast"]["horizons_min"], 120, format_func=lambda x: f"+{x} min")
    al = alerts_mod.evaluate_alerts(I["grid"], L, fc, S.sim.state.t_min, S.sim.state.state)
    burning = S.sim.state.state == BURNING
    head = S.sim.fields["head_deg"]
    hd = float(np.degrees(np.arctan2(np.sin(np.radians(head[burning])).mean(), np.cos(np.radians(head[burning])).mean())) % 360) if burning.any() else None
    a = fc["area"][h]
    ui.kpi_cards([("Affected at +%d min" % h, f"{a['mean_ha']:.0f} ha", f"P10–P90 {a['p10_ha']:.0f}–{a['p90_ha']:.0f} ha", "#ff3b30"),
                  ("New area", f"+{a['new_mean_ha']:.0f} ha", f"confidence {a['confidence']}", "#ff9500"),
                  ("Head direction", f"{hd:.0f}° ({recommend.compass(hd)})" if hd is not None else "–", "where the fire runs fastest", "#ffd60a"),
                  ("Spread rate now", f"{S.sim.state.new_ignitions[-1] * 6 if S.sim.state.new_ignitions else 0:.0f} ha/h", "last 10-min step × 6", "#af52de"),
                  ("Peak intensity", f"{S.sim.state.intensity.max():.0f} kW/m", "Byram fireline intensity", "#ff2d55"),
                  ("Settlements alerted", str(len(al)), ", ".join(f"{x['zone_id']} {x['level']}" for x in al[:3]) or "none", "#5ac8fa")])
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(ui.fire_map(L, S.sim.state.state, S.sim.state.intensity, prob=fc["prob"][h], alert_list=al, wind=w,
                                title=f"Burn probability contours at +{h} min (orange solid p≥0.5, dotted p≥0.1)"), width="stretch")
    with c2:
        st.dataframe(pd.DataFrame([{"horizon": f"+{x} min", "mean (ha)": round(fc["area"][x]["mean_ha"], 1),
                                    "P10–P90 (ha)": f"{fc['area'][x]['p10_ha']:.0f}–{fc['area'][x]['p90_ha']:.0f}",
                                    "new (ha)": round(fc["area"][x]["new_mean_ha"], 1), "confidence": fc["area"][x]["confidence"]}
                                   for x in fc["horizons_min"]]), hide_index=True, width="stretch")
        arr = fc["median_arrival_min"].copy()
        st.plotly_chart(ui.heat(np.where(np.isfinite(arr), arr, np.nan), "Median fire arrival time (min from now)", "Turbo", unit="min", height=330), width="stretch")
    st.markdown("**What drives the spread right now**")
    emc = emc_simard(w.temp_c, w.rh_pct)
    st.dataframe(pd.DataFrame([("Wind speed (10 m)", f"{w.wind_ms:.1f} m/s", "faster head-fire; grass ~3× more wind-sensitive than forest litter"),
                               ("Wind direction (from)", f"{w.wind_from_deg:.0f}°", f"fire heads toward {(w.wind_from_deg + 180) % 360:.0f}°"),
                               ("Dead fuel moisture", f"{100*emc:.1f}%", "Simard EMC from temperature and RH; higher = slower"),
                               ("Slope", f"mean {L['slope'].mean():.1f}°, max {L['slope'].max():.1f}°", "uphill spread ∝ tan²(slope)"),
                               ("Fuel", f"{100*L['burnable'].mean():.0f}% burnable", "land cover → spread rate R0, load, residence time"),
                               ("Ensemble", f"{fc['members']} members", "perturbs wind ±, RH ±, fuel → uncertainty band")],
                              columns=["driver", "value", "effect"]), hide_index=True, width="stretch")

    st.markdown('---'); what_if('wi3')

elif page == PAGES[4]:
    I, S = SS.inc, SS.S
    ui.step_box("Resource estimate", "Every combination of crews, engines and helicopters up to the pool below is simulated 3 h ahead from the "
                "current fire state. The recommended fleet is the cheapest one reaching ≥90% of the best achievable protected area "
                "(unit costs are relative planning weights: crew 1, engine 2, helicopter 5).")
    c = st.columns(4)
    pc = c[0].slider("Pool: crews", 0, 8, 6); pe = c[1].slider("Pool: engines", 0, 6, 4); ph = c[2].slider("Pool: helicopters", 0, 3, 2)
    if c[3].button("🧮 Estimate resources needed", type="primary"):
        with st.spinner("Simulating every fleet mix 3 h ahead (about 10–60 s)..."):
            pool = dict(crew=pc, engine=pe, helicopter=ph)
            tmp = inc_mod.make_session(I["grid"], I["L"], cfg, [list(x) for x in np.argwhere(S.sim.state.state == BURNING)] or I["ignitions"],
                                       [dict(x) for x in S.weather[S.t:]] or [S.current_weather().to_dict()], pool, "dynamic")
            SS.req = tmp.fleet_analysis(what_if_extra=False)
    R = SS.get("req")
    if R:
        ch = R["chosen"]; rows = pd.DataFrame([r for r in R["rows"] if not r["what_if_extra"]])
        ui.kpi_cards([("Recommended fleet", f"{ch['fleet']['crew']} crew · {ch['fleet']['engine']} eng · {ch['fleet']['helicopter']} heli", f"{ch['units']} units", "#3fb950"),
                      ("Protected area (3 h)", f"{ch['protected_ha']:.0f} ha", f"best possible {R['full_fleet_protected_ha']:.0f} ha", "#34c759"),
                      ("Affected with this fleet", f"{ch['affected_ha']:.0f} ha", "3 h look-ahead", "#ff9500"),
                      ("Water needed", f"{ch['water_l']/1000:.1f} kL", "engines + helicopter drops", "#5ac8fa"),
                      ("Relative cost", f"{ch['cost']:.0f}", f"{ch['ha_per_cost']:.1f} ha protected per cost unit", "#ffd60a")])
        rows["fleet"] = rows.fleet.apply(lambda f: f"{f['crew']}C {f['engine']}E {f['helicopter']}H")
        fig = go.Figure(go.Scatter(x=rows.cost, y=rows.protected_ha, mode="markers", text=rows.fleet, marker=dict(size=9, color=rows.units, colorscale="Viridis", showscale=True, colorbar=dict(title="units"))))
        fig.add_trace(go.Scatter(x=[ch["cost"]], y=[ch["protected_ha"]], mode="markers+text", text=["recommended"], textposition="top center",
                                 marker=dict(size=18, color="#ff3b30", symbol="star")))
        fig.update_layout(title="Every fleet mix: cost vs protected area", xaxis_title="relative cost", yaxis_title="protected ha (3 h)", height=380,
                          showlegend=False, paper_bgcolor="#0d1117", plot_bgcolor="#0d1117", font=dict(color="#e6edf3"))
        c1, c2 = st.columns([3, 2]); c1.plotly_chart(fig, width="stretch")
        c2.dataframe(rows.sort_values("protected_ha", ascending=False)[["fleet", "units", "cost", "protected_ha", "affected_ha", "water_l"]].head(15),
                     hide_index=True, width="stretch", height=380)
        if st.button("✅ Use the recommended fleet for the live incident"):
            SS.fleet = ch["fleet"]; start_session(); st.success("Incident restarted with the recommended fleet."); st.rerun()
    st.markdown("---")
    ui.step_box("Dispatch strategies", "The same fire, weather and fleet are run to the end under each strategy. L1 sends the nearest feasible "
                "unit; L2 assigns units by risk (Hungarian assignment on settlements/assets ahead of the fire); L3 re-plans every step as "
                "the fire and wind change; L4 does the same with the minimum fleet and keeps the rest in reserve.")
    if st.button("⚔ Compare dispatch strategies", type="primary"):
        with st.spinner("Running the same incident under 5 strategies..."):
            SS.cmp = inc_mod.compare_strategies(I["grid"], I["L"], cfg, I["ignitions"], I["weather_steps"], SS.get("fleet", dict(crew=3, engine=2, helicopter=1)),
                                                list(ui.STRAT_LABEL))
    if SS.get("cmp"):
        m = pd.DataFrame(SS.cmp).T
        m.index = [ui.STRAT_LABEL[i] for i in m.index]
        cols = ["affected_ha", "burned_ha", "protected_ha", "containment_time_min", "water_l", "travel_km", "agent_active_h", "resource_cost", "protected_per_cost", "exposed_built_cells"]
        st.dataframe(m[cols].astype(float).round(1), width="stretch")
        fig = go.Figure(go.Bar(x=m.index, y=m.affected_ha.astype(float), marker_color=["#8b949e", "#ff9500", "#ffd60a", "#3fb950", "#4c8dff"]))
        fig.update_layout(title="Area affected at end of incident (lower is better)", height=330, paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                          font=dict(color="#e6edf3"), yaxis_title="ha")
        st.plotly_chart(fig, width="stretch")
        st.caption("One simulated incident; the paired 30-fire evaluation of these strategies is in the Fireline report (L3 −26.8 ha vs L1, p=0.013).")

    st.markdown('---'); what_if('wi4')

elif page == PAGES[5]:
    I, S = SS.inc, SS.S; L = I["L"]
    # ---------------- control bar (clock) ----------------
    c = st.columns([1, 1, 1, 1, 1, 1.4, 2.6])
    if c[0].button("Run", icon=":material/play_arrow:", type="primary", width="stretch", disabled=S.done, help="Real-time run: one 10-min step per tick"):
        SS.playing = True
    if c[1].button("Pause", icon=":material/pause:", width="stretch"):
        SS.playing = False
    if c[2].button("+10 min", icon=":material/skip_next:", width="stretch", disabled=S.done):
        S.step(1); SS.sweep = None
    if c[3].button("+1 h", icon=":material/fast_forward:", width="stretch", disabled=S.done):
        S.step(6); SS.sweep = None
    if c[4].button("Reset", icon=":material/restart_alt:", width="stretch", help="Restart this incident from t = 0"):
        start_session(); bump_wx(); st.rerun()
    SS.speed = c[5].selectbox("Speed", [1, 2, 3, 6], index=[1, 2, 3, 6].index(SS.get("speed", 1)), format_func=lambda x: f"{x * 10} min / tick",
                              label_visibility="collapsed")
    horizon = c[6].select_slider("Forecast on map", cfg["forecast"]["horizons_min"], 60, format_func=lambda h: f"forecast +{h} min",
                                 label_visibility="collapsed")
    # ---------------- weather + disruptions (applied to the RUNNING incident) ----------------
    e1, e2 = st.columns(2)
    with e1.expander("Change the weather now", icon=":material/air:"):
        w_now = S.current_weather(); cc = st.columns(4)
        nw = cc[0].slider("Wind (m/s)", 0.0, 20.0, float(round(w_now.wind_ms * 2) / 2), 0.5, key="lw")
        nd = cc[1].slider("From (°)", 0, 359, int(w_now.wind_from_deg) % 360, key="ld")
        nt = cc[2].slider("Temp (°C)", 0.0, 45.0, float(round(w_now.temp_c)), 0.5, key="lt")
        nr = cc[3].slider("RH (%)", 5.0, 100.0, float(round(w_now.rh_pct)), 1.0, key="lr")
        if st.button("Apply weather change", icon=":material/air:", type="primary"):
            S.set_weather(wind_ms=nw, wind_from_deg=float(nd), temp_c=nt, rh_pct=nr); SS.sweep = None
            st.toast("Weather changed: forecast, plan and alerts updated", icon="🌬"); bump_wx(); st.rerun()
    with e2.expander("Inject a disruption (no restart)", icon=":material/bolt:"):
        dis = not S.mgr.agents or S.done
        cc = st.columns(4)
        d_rev = cc[0].checkbox("Reverse wind", True); d_fac = cc[1].slider("Wind ×", 1.0, 2.5, 1.5, 0.1)
        units = ["auto (most capable)", "none"] + [a.id for a in S.mgr.agents if not a.failed]
        d_fail = cc[2].selectbox("Unit failure", units); d_ign = cc[3].selectbox("Second fire", ["auto (≥1.5 km)", "none"])
        q = st.columns(4)
        go_custom = q[0].button("Inject", icon=":material/bolt:", type="primary", disabled=dis, width="stretch")
        go_wind = q[1].button("Wind shift", icon=":material/cyclone:", disabled=dis, width="stretch")
        go_unit = q[2].button("Unit failure", icon=":material/build:", disabled=dis, width="stretch")
        go_fire = q[3].button("Second fire", icon=":material/local_fire_department:", disabled=dis, width="stretch")
        D = None
        if go_custom:
            D = Disruption(wind_reverse=d_rev, wind_speed_factor=d_fac, fail_unit=None if d_fail == "none" else ("auto" if d_fail.startswith("auto") else d_fail),
                           secondary_ignition=None if d_ign == "none" else "auto")
        elif go_wind: D = Disruption(wind_reverse=True, wind_speed_factor=1.5, fail_unit=None, secondary_ignition=None)
        elif go_unit: D = Disruption(wind_reverse=False, wind_speed_factor=1.0, fail_unit="auto", secondary_ignition=None)
        elif go_fire: D = Disruption(wind_reverse=False, wind_speed_factor=1.0, fail_unit=None, secondary_ignition="auto")
        if D is not None:
            with st.spinner("Disruption applied: reassessing risk, re-planning, comparing original vs adapted plan..."):
                S.disrupt(D)
            SS.sweep = None; bump_wx(); st.rerun()
        if dis and S.mgr.agents: st.caption("Incident finished: press Reset to run it again.")

    @st.fragment(run_every=2.0 if SS.get("playing") else None)
    def live():
        S = SS.S
        if SS.get("playing"):
            if S.done: SS.playing = False
            else: S.step(int(SS.get("speed", 1)))
        k = S.kpis(); fc = S.forecast(members=12 if SS.get("playing") else None)
        al = alerts_mod.evaluate_alerts(I["grid"], L, fc, S.sim.state.t_min, S.sim.state.state)
        w = S.current_weather(); a120 = fc["area"][120]; f = fire_factors(w.wind_ms, w.wind_from_deg, w.temp_c, w.rh_pct)
        burning = S.sim.state.state == BURNING
        ros = float(S.sim._fields["r_head"][burning].max()) if burning.any() and getattr(S.sim, "_fields", None) else 0.0
        st.markdown(f"<div class='ctrl'>{'<span class=\"pill red\">● LIVE · RUNNING</span>' if SS.get('playing') else '<span class=\"pill green\">● PAUSED</span>'}"
                    f" &nbsp; <b>T+{int(k['t_min'])//60}:{int(k['t_min'])%60:02d}</b> of {len(S.weather) * STEP_MIN // 60} h · "
                    f"{ui.STRAT_LABEL[S.strategy_name]} · {I['source']}</div>", unsafe_allow_html=True)
        st.markdown("<div class='navh'>Fire situation</div>", unsafe_allow_html=True)
        ui.kpi_cards([("Status", k["control"].upper(), f"{k['new_cells_last_step']} ha ignited last 10 min", "#ff3b30" if k["control"] == "spreading" else "#3fb950"),
                      ("Affected now", f"{k['affected_ha']:.0f} ha", f"burned {k['burned_ha']:.0f} · burning {k['burning_ha']:.0f}", "#ff9500"),
                      ("Forecast +120 min", f"{a120['mean_ha']:.0f} ha", f"P10–P90 {a120['p10_ha']:.0f}–{a120['p90_ha']:.0f}", "#ff3b30"),
                      ("Protected vs no action", f"{k['protected_ha']:.0f} ha", f"no-action fire {k['counterfactual_affected_ha']:.0f} ha", "#34c759"),
                      ("Units deployed / total", f"{k['units_deployed']} / {k['units_total']}", f"idle {k['units_available']} · reserve {k['units_reserve']}", "#ffd60a"),
                      ("Water · line · travel", f"{k['water_l']/1000:.1f} kL", f"{k['fireline_m']/1000:.1f} km line · {k['travel_km']:.1f} km", "#5ac8fa")])
        st.markdown("<div class='navh'>Fire behaviour & weather factors</div>", unsafe_allow_html=True)
        ui.kpi_cards([("Wind", f"{w.wind_ms:.1f} m/s", f"from {w.wind_from_deg:.0f}° → heads {f['heads_to']:.0f}°", "#af52de"),
                      ("Temp · RH", f"{w.temp_c:.0f} °C · {w.rh_pct:.0f}%", "air temperature · relative humidity", "#5ac8fa"),
                      ("Dead fuel moisture", f"{f['emc_pct']:.1f}%", "Simard EMC (lower = faster spread)", "#ffd60a"),
                      ("Fire weather index", f"{f['ffwi']:.0f}/100", "Fosberg FFWI (wind + moisture)", "#ff9500"),
                      ("Head rate of spread", f"{ros:.1f} m/min", f"{ros*0.06:.2f} km/h at the head", "#ff3b30"),
                      ("Peak intensity · flame", f"{k['max_intensity_kw_m']:.0f} kW/m", f"flame length ≈ {flame_length_m(k['max_intensity_kw_m']):.1f} m (Byram)", "#ff2d55")])
        left, right = st.columns([3, 2])
        prot = protected_mask(S.sim.state.state, S.cf.state.state, S.treated) if S.mgr.agents else None
        sec = (S.disruption_report or {}).get("event", {}).get("secondary_ignition")
        left.plotly_chart(ui.fire_map(L, S.sim.state.state, S.sim.state.intensity, S.mgr.snapshot(), S.agent_frames, prob=fc["prob"][horizon],
                                      protected=prot, alert_list=al, wind=w, secondary=sec,
                                      title=f"Live map · T+{k['t_min']:.0f} min · forecast +{horizon} min"), width="stretch", key="livemap")
        with right:
            st.markdown("<div class='navh'>Recommendations</div>", unsafe_allow_html=True)
            for r in recommend.build(S, fc, SS.get("sweep"))[:6]:
                st.markdown(f"<div class='rec p{r['priority']}'><b>{r['title']}</b><br>{r['detail']}<br><small>{r['evidence']}</small></div>", unsafe_allow_html=True)
            st.markdown("<div class='navh'>Settlement alerts (simulated)</div>", unsafe_allow_html=True)
            for a in al:
                eta = "fire in zone" if a["fire_in_zone"] else (f"ETA ~{a['eta_min']:.0f} min" if a["eta_min"] is not None else "")
                st.markdown(f"<div class='alertbox' style='background:{ui.LEVEL_COLOR[a['level']]}'>{a['level']} · zone {a['zone_id']} · {eta}</div>", unsafe_allow_html=True)
            if not al: st.caption("No settlement reaches an alert threshold.")
        st.caption("Map: yellow→red burning by intensity · dark burned · cyan fireline · light blue wetted · green protected · magenta built-up · "
                   "triangles alert zones · circles crews, squares engines, diamonds helicopters (lines = current task route).")
        hist = pd.DataFrame(S.kpi_log)
        fig = go.Figure()
        for col, name, color in (("counterfactual_affected_ha", "no suppression", "#ff3b30"), ("affected_ha", "with response", "#ff9500"), ("protected_ha", "protected", "#34c759")):
            fig.add_trace(go.Scatter(x=hist.t_min, y=hist[col], name=name, line=dict(color=color)))
        for e in S.events:
            fig.add_vline(x=e["t_min"], line_dash="dot", line_color="#5ac8fa")
        fig.update_layout(title="Area over time (ha) · dotted lines = weather changes / disruptions", height=300, margin=dict(l=0, r=0, t=40, b=0),
                          paper_bgcolor="#0d1117", plot_bgcolor="#0d1117", font=dict(color="#e6edf3"), xaxis_title="minutes since detection")
        c1, c2 = st.columns(2); c1.plotly_chart(fig, width="stretch", key="liveplot")
        c2.markdown("<div class='navh'>Decision log (latest first)</div>", unsafe_allow_html=True)
        c2.dataframe(pd.DataFrame([d for d in S.mgr.log if "reason" in d][-12:][::-1]), hide_index=True, width="stretch", height=260)
    live()
    R = SS.S.disruption_report
    if R:
        st.markdown("---"); st.markdown("### ⚡ Last disruption: original plan vs adapted re-plan")
        ev = R["event"]
        st.markdown(f"t = {ev['t_min']:.0f} min · wind {ev['old_weather']['wind_ms']:.1f} → {ev['new_weather']['wind_ms']:.1f} m/s, from "
                    f"{ev['old_weather']['wind_from_deg']:.0f}° → {ev['new_weather']['wind_from_deg']:.0f}°"
                    + (f" · unit **{ev['failed_unit']['id']}** failed" if ev.get("failed_unit") else "")
                    + (f" · new ignition at row {ev['secondary_ignition'][0]}, col {ev['secondary_ignition'][1]}" if ev.get("secondary_ignition") else ""))
        rp = R.get("replan") or {}
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Risk reassessment", f"{R['reassess_ms']:.0f} ms"); m2.metric("Re-planning", f"{rp.get('replan_ms', 0):.0f} ms")
        m3.metric("Unit tasks changed", len(rp.get("changes", []))); m4.metric("Settlement alerts", f"{len(R['alerts_before'])} → {len(R['alerts_after'])}")
        if R.get("comparison"):
            o, a_ = R["comparison"]["original"], R["comparison"]["adapted"]
            keys = (("Additional area affected after disruption (ha)", "additional_affected_after_disruption_ha"), ("Affected at end (ha)", "affected_ha"),
                    ("Protected vs no suppression (ha)", "protected_ha"), ("Water used after disruption (L)", "water_after_disruption_l"),
                    ("Minutes until a unit reaches the new fire", "secondary_first_unit_min"))
            st.dataframe(pd.DataFrame([{"metric": l, "original plan": None if o.get(k) is None else round(float(o[k]), 1),
                                        "adapted re-plan": None if a_.get(k) is None else round(float(a_[k]), 1)} for l, k in keys]),
                         hide_index=True, width="stretch")

elif page == PAGES[6]:
    I, S = SS.inc, SS.S
    fc = S.forecast(); al = alerts_mod.evaluate_alerts(I["grid"], I["L"], fc, S.sim.state.t_min, S.sim.state.state)
    ui.step_box("Alert levels (SIMULATED, nothing is sent)", "EVACUATE: fire likely (p≥0.5) at a settlement within 60 min or already there · "
                "WARNING: likely within 120 min · WATCH: possible (p≥0.1) within 240 min. Messages follow the CAP v1.2 fields.")
    if al:
        st.dataframe(pd.DataFrame([dict(zone=a["zone_id"], level=a["level"], eta_min=a["eta_min"], lat=a["lat"], lon=a["lon"], cells=a["cells"],
                                        headline=a["cap"]["headline"], instruction=a["cap"]["instruction"]) for a in al]), hide_index=True, width="stretch")
    else:
        st.success("No settlement zone currently reaches an alert threshold.")
    if al and st.button("📤 Send these alerts to the operator for confirmation", help="Creates PENDING alerts in the operator queue; nothing is sent until confirmed"):
        dbc = get_db()
        for a in al:
            did = svc_db.add_detection(dbc, "simulation", None, None, a["lat"], a["lon"], payload=dict(incident=I["source"]))
            svc_db.raise_alert(dbc, did, a["level"], f"Zone {a['zone_id']}: {a['cap']['headline']}", a["cap"]["instruction"] + " (SIMULATED forecast)", a["lat"], a["lon"])
        st.success(f"{len(al)} alert(s) waiting for confirmation in Live feeds & operator → Operator queue.")
    if st.button("📝 Generate incident briefing", type="primary"):
        facts = incident_facts(S, fc, recommend.build(S, fc, SS.get("sweep")), al)
        facts["detection_source"] = I["source"]; facts["location"] = fmt_ll(I["lat"], I["lon"]); facts["weather_mode"] = I["weather_mode"]
        SS.briefing = dict(text=template_briefing(facts), facts=facts)
    if SS.get("briefing"):
        b = SS.briefing
        md = (f"# Incident briefing (simulated)\n\n**Detection:** {I['source']}  \n**Location:** {fmt_ll(I['lat'], I['lon'])}  \n"
              f"**Weather:** {I['weather_mode']}  \n**Generated:** {dt.datetime.now():%Y-%m-%d %H:%M}\n\n{b['text']}\n\n"
              + "\n".join(f"- **{a['level']}** zone {a['zone_id']}: {a['cap']['headline']}. {a['cap']['instruction']}" for a in al))
        st.markdown(md)
        c1, c2, c3 = st.columns(3)
        c1.download_button("⬇ Briefing (.md)", md, "incident_briefing.md")
        c2.download_button("⬇ CAP alerts (.json)", json.dumps([a["cap"] for a in al], indent=2, default=str), "cap_alerts.json")
        c3.download_button("⬇ Incident facts (.json)", json.dumps(b["facts"], indent=2, default=str), "incident_facts.json")

elif page == PAGES[7]:
    R = ROOT / "results"
    for title, f in [("Backbone comparison (D-Fire test, 4,306 images)", "backbone_comparison.csv"), ("Final models incl. YOLO fusion", "final_comparison.csv"),
                     ("Weather robustness", "weather_robustness.csv"), ("Video temporal alerting (PYRONEAR-2025 test)", "video_temporal_comparison.csv"),
                     ("Hard look-alike negatives (false-alarm reduction; D-Fire test)", "hard_negatives.csv"),
                     ("Edge deployment: ONNX / INT8 on this CPU (1,000 D-Fire test images)", "edge_benchmark.csv"),
                     ("Fine-tuned models (GPU; appears after scripts/gpu_train_all.sh)", "finetuned_comparison.csv"),
                     ("Your own footage (appears after scripts/22_eval_local_footage.py)", "local_footage_eval.csv")]:
        if (R / f).exists():
            st.markdown(f"**{title}**"); st.dataframe(pd.read_csv(R / f).round(4), hide_index=True, width="stretch")
    sv = R / "spread_validation_firms.json"
    if sv.exists():
        j = json.load(open(sv))
        st.markdown(f"**Spread simulator vs later satellite detections** ({j['events']} real FIRMS fires, {j['new_hotspots']} new hotspots, ERA5 weather)")
        ui.kpi_cards([("Directional skill", f"{j['directional_skill']['sim']:.3f}", f"0.5 = none · 95% CI of gain {j['skill_sim_minus_half'][1]:+.3f}…{j['skill_sim_minus_half'][2]:+.3f}", "#ff9500"),
                      ("Wind reversed", f"{j['directional_skill']['sim_wind_reversed']:.3f}", "same model, wind turned 180°", "#8b949e"),
                      ("Median direction error", f"{j['median_direction_error_deg']['sim']:.0f}°", f"random 90° · wind reversed {j['median_direction_error_deg']['sim_wind_reversed']:.0f}°", "#5ac8fa")])
        st.caption("Weak, not statistically significant directional skill: the simulator is uncalibrated and VIIRS sees only two overpasses a day. See the report.")
    gp = R / "gradcam_pointing.json"
    if gp.exists():
        j = json.load(open(gp))
        st.markdown("**Explainability check: Grad-CAM pointing game** (D-Fire test, 300 positive images per class; hit = heat-map peak inside a labelled box)")
        ui.kpi_cards([("Fire: peak inside box", f"{j['fire']['pointing_acc']:.1%}", f"image-centre baseline {j['fire']['centre_baseline']:.1%}", "#ff3b30"),
                      ("Smoke: peak inside box", f"{j['smoke']['pointing_acc']:.1%}", f"image-centre baseline {j['smoke']['centre_baseline']:.1%}", "#8b949e")])
    se_ = R / "segmentation_eval.json"
    if se_.exists():
        j = json.load(open(se_))
        st.markdown(f"**Fire / smoke segmentation** ({j['images']} D-Fire test images; trained from boxes, no pixel labels exist, so precision = mask pixels inside boxes)")
        rows = [dict(model=n, pixel_precision=j[k]["pixel_precision"], box_recall=j[k]["box_recall"], image_accuracy=j[k]["image_acc"], area_rank_corr=j[k]["area_spearman"])
                for n, k in (("fire: DINOv2 patch segmenter", "fire"), ("fire: HSV colour rule (old)", "fire_hsv_baseline"), ("smoke: DINOv2 patch segmenter", "smoke"))]
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    sc_ = R / "spread_calibration.json"
    if sc_.exists():
        j = json.load(open(sc_)); d, c = j["test_default"], j["test_calibrated"]
        st.markdown(f"**Spread-model calibration on real fires** (chosen on {j['calibration_events']} fires 2013–2020, tested on {j['test_events']} held-out fires 2021–2026)")
        ui.kpi_cards([("Chosen parameters", f"R0 × {j['chosen']['r0_mult']} · wind × {j['chosen']['wind_mult']}", "multipliers on the default config", "#ff9500"),
                      ("Timing error (test)", f"{d['timing_err']:.2f} → {c['timing_err']:.2f}", "median |log(sim/obs arrival)|, lower is better", "#3fb950" if c["timing_err"] < d["timing_err"] else "#ff3b30"),
                      ("New hotspots reached (test)", f"{d['reached']:.0%} → {c['reached']:.0%}", "by the second overpass time × 1.5", "#5ac8fa"),
                      ("Directional skill (test)", f"{d['skill']:.3f} → {c['skill']:.3f}", "0.5 = no skill", "#af52de")])
        st.caption(f"95% CI of the change in timing error: {j['timing_err_change_ci95'][0]:+.2f} … {j['timing_err_change_ci95'][1]:+.2f}. " + j.get("note", ""))
    figs = sorted((ROOT / "docs" / "figures").glob("*.png")) + sorted((ROOT / "docs" / "figures").glob("*.jpg"))
    cols = st.columns(2)
    for i, p in enumerate(figs):
        cols[i % 2].image(str(p), caption=p.stem, width="stretch")
