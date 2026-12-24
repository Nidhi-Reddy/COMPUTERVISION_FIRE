"""Shared UI helpers for the FireVision Command app: theme, cards, maps."""
from __future__ import annotations
import math
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

KIND_SYMBOL = {"crew": "circle", "engine": "square", "helicopter": "diamond"}
KIND_COLOR = {"crew": "#ffd166", "engine": "#06d6a0", "helicopter": "#ef476f"}
LEVEL_COLOR = {"EVACUATE": "#ff3b30", "WARNING": "#ff9500", "WATCH": "#ffd60a"}
STRAT_LABEL = {"no_suppression": "No suppression (reference)", "baseline": "L1 Baseline: nearest feasible unit",
               "risk_aware": "L2 Risk-aware assignment", "dynamic": "L3 Dynamic re-planning",
               "resource_optimised": "L4 Resource-optimised (minimum fleet)"}
LC_NAMES = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up", 60: "Bare/sparse",
            70: "Snow/ice", 80: "Water", 90: "Wetland", 95: "Mangroves", 100: "Moss/lichen"}

CSS = """<style>
.block-container {padding-top: 1.2rem; max-width: 1500px}
.fv-header {background: linear-gradient(90deg,#1a0d06 0%,#3a1408 45%,#0d1117 100%); border:1px solid #3d2415;
  border-radius:10px; padding:14px 20px; margin-bottom:12px; display:flex; justify-content:space-between; align-items:center}
.fv-header h1 {font-size:1.55rem; margin:0; color:#fff; letter-spacing:.5px}
.fv-header .sub {color:#f0b48a; font-size:.86rem}
.fv-badge {display:inline-block; padding:3px 10px; border-radius:20px; font-size:.78rem; font-weight:700; margin-left:6px}
.step {background:#161b22; border:1px solid #30363d; border-left:4px solid #ff5a1f; border-radius:8px; padding:10px 14px; margin:6px 0 12px}
.step b {color:#ffb380}
.kpis {display:grid; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); gap:8px; margin:6px 0 10px}
.kpi {background:#161b22; border:1px solid #30363d; border-radius:8px; padding:8px 12px}
.kpi .kl {font-size:.76rem; color:#8b949e; text-transform:uppercase; letter-spacing:.4px}
.kpi .kv {font-size:1.45rem; font-weight:700; color:#f0f6fc} .kpi .ks {font-size:.76rem; color:#c9d1d9}
.rec {border-left:4px solid #888; padding:5px 10px; margin:5px 0; background:#161b22; border-radius:4px}
.rec.p1 {border-color:#ff3b30} .rec.p2 {border-color:#ff9500} .rec.p3 {border-color:#4c8dff}
.rec small {color:#8b949e}
.alertbox {padding:7px 12px; margin:4px 0; border-radius:5px; color:#111; font-weight:700}
.help {color:#8b949e; font-size:.82rem}
div[data-testid="stSidebar"] {border-right:1px solid #30363d; background:#0b0f14}
div[data-testid="stSidebar"] .block-container, section[data-testid="stSidebar"] > div {padding-top:.6rem}
section[data-testid="stSidebar"] .stButton button {justify-content:flex-start !important; text-align:left; padding:.3rem .75rem; min-height:2.1rem; border-radius:8px; font-weight:500}
section[data-testid="stSidebar"] .stButton button > div {justify-content:flex-start !important; width:100%}
section[data-testid="stSidebar"] .stButton button p {text-align:left}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.3rem}
section[data-testid="stSidebar"] .stButton {margin:0}
section[data-testid="stSidebar"] .navh {padding:14px 0 14px; margin-bottom:2px}
section[data-testid="stSidebar"] button[kind="tertiary"] {color:#c9d1d9}
section[data-testid="stSidebar"] button[kind="tertiary"]:hover {background:#161b22; color:#fff}
section[data-testid="stSidebar"] button[kind="primary"] {background:linear-gradient(90deg,#ff5a1f,#c2410c); border:none}
.brand {display:flex; gap:10px; align-items:center; margin:2px 0 6px}
.brand .logo {width:38px; height:38px; border-radius:10px; background:radial-gradient(circle at 50% 70%,#3a1408,#0b0f14); display:flex; align-items:center; justify-content:center; border:1px solid #5a2a12}
.brand .bt {font-weight:800; font-size:1.15rem; color:#fff; letter-spacing:.3px} .brand .bs {font-size:.72rem; color:#f0b48a; text-transform:uppercase; letter-spacing:.8px}
.pill {display:inline-block; font-size:.7rem; font-weight:700; padding:2px 9px; border-radius:12px; margin:2px 0 4px}
.pill.red {background:#3a0d0d; color:#ff6b5a; border:1px solid #ff3b30} .pill.green {background:#0d2a17; color:#3fb950; border:1px solid #238636}
.navh {font-size:.68rem; color:#8b949e; text-transform:uppercase; letter-spacing:1.2px; margin:0; padding:12px 0 4px; font-weight:700; line-height:1.3}
.fac {display:grid; grid-template-columns:1fr 1fr; gap:4px; margin:4px 0 8px} .fac span {background:#161b22; border:1px solid #30363d; border-radius:6px; padding:4px 7px; font-size:.72rem; color:#8b949e}
.fac b {color:#f0f6fc; display:block; font-size:.9rem}
.ctrl {background:#111821; border:1px solid #30363d; border-radius:10px; padding:8px 12px; margin-bottom:8px}
.chips {display:flex; flex-wrap:wrap; gap:6px; margin-top:6px} .chip {background:#0d1117aa; border:1px solid #3d2415; border-radius:14px; padding:2px 10px; font-size:.78rem; color:#f0d0b8}
/* keep live elements fully visible while they refresh (no grey-out flicker) */
[data-stale="true"], .stale-element {opacity:1 !important; transition:none !important}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {visibility:hidden; height:0}
header[data-testid="stHeader"] {background:transparent}
</style>"""

FLAME_SVG = """<svg width="24" height="24" viewBox="0 0 24 24"><defs><linearGradient id="fg" x1="0" y1="1" x2="0" y2="0">
<stop offset="0" stop-color="#ff3b30"/><stop offset=".6" stop-color="#ff9500"/><stop offset="1" stop-color="#ffd60a"/></linearGradient></defs>
<path fill="url(#fg)" d="M12 2c1 3.2-.6 5-2 6.6C8.6 10.2 7 12 7 14.8 7 18.2 9.3 21 12 21s5-2.6 5-6c0-2.3-1-3.9-2.2-5.1.2 1.6-.4 2.9-1.5 3.4.4-3.4-.6-7.1-1.3-10.3z"/></svg>"""


def header(title, subtitle="", status_html="", chips=()):
    st.markdown(CSS, unsafe_allow_html=True)
    ch = "".join(f"<span class='chip'>{c}</span>" for c in chips)
    st.markdown(f"""<div class='fv-header'><div><div class='sub'>FIREVISION COMMAND</div><h1>{title}</h1>
    <div class='sub' style='color:#c9d1d9'>{subtitle}</div><div class='chips'>{ch}</div></div>
    <div style='text-align:right'>{status_html}</div></div>""", unsafe_allow_html=True)


def badge(text, color):
    return f"<span class='fv-badge' style='background:{color};color:#111'>{text}</span>"


def step_box(title, body):
    st.markdown(f"<div class='step'><b>{title}</b><br><span class='help'>{body}</span></div>", unsafe_allow_html=True)


def kpi_cards(cards):
    html = "".join(f"<div class='kpi' style='border-top:3px solid {c}'><div class='kl'>{a}</div><div class='kv'>{b}</div><div class='ks'>{d}</div></div>"
                   for a, b, d, c in cards)
    st.markdown(f"<div class='kpis'>{html}</div>", unsafe_allow_html=True)


def base_rgb(L):
    hs = (L["hillshade"] * 150 + 60).astype(np.uint8)
    img = np.stack([hs, hs, hs], -1).astype(float)
    lc = np.rint(L["landcover"]).astype(int)
    for k, col in {10: (40, 90, 40), 30: (120, 120, 50), 40: (110, 100, 60), 20: (80, 100, 50)}.items():
        m = lc == k
        img[m] = 0.6 * img[m] + 0.4 * np.array(col)
    img[lc == 80] = (40, 80, 160)
    img[lc == 50] = (200, 60, 200)
    return img


def rgb(L, state, intensity, protected=None):
    img = base_rgb(L)
    if protected is not None:
        img[protected] = 0.45 * img[protected] + 0.55 * np.array([40, 220, 120])
    img[state == 3] = (35, 30, 30)
    img[state == 5] = (0, 230, 255)
    img[state == 4] = (90, 160, 255)
    burn = state == 2
    if burn.any():
        k = np.clip(intensity[burn] / 3000.0, 0, 1)[:, None]
        img[burn] = (1 - k) * np.array([255, 200, 0]) + k * np.array([255, 30, 0])
    return img.astype(np.uint8)


def fire_map(L, state, intensity, snaps=None, history=None, title="", height=620, prob=None, protected=None,
             alert_list=None, wind=None, secondary=None, cell_m=100):
    H, W = state.shape
    fig = go.Figure(go.Image(z=rgb(L, state, intensity, protected), hoverinfo="skip"))
    if prob is not None and (prob > 0).any():
        for lev, dash, col in ((0.5, "solid", "#ff6b00"), (0.1, "dot", "#ffb347")):
            fig.add_trace(go.Contour(z=prob, x=np.arange(W), y=np.arange(H), showscale=False, hoverinfo="skip",
                                     contours=dict(start=lev, end=lev, size=1, coloring="none"),
                                     line=dict(color=col, width=2, dash=dash), name=f"forecast p≥{lev}", showlegend=True))
    if snaps:
        for kind in ("crew", "engine", "helicopter"):
            a = [s for s in snaps if s["kind"] == kind and not s.get("reserved")]
            if not a:
                continue
            for s in a:
                if history:
                    tr = [(x["c"], x["r"]) for fr in history for x in fr if x["id"] == s["id"]]
                    if tr:
                        xs, ys = zip(*tr)
                        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=KIND_COLOR[kind], width=1, dash="dot"),
                                                 showlegend=False, hoverinfo="skip"))
                if s["target"]:
                    pts = [(s["c"], s["r"])] + [(p[1], p[0]) for p in s.get("path", [])] + [(s["target"][1], s["target"][0])]
                    fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines",
                                             line=dict(color=KIND_COLOR[kind], width=2.5), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[s["c"] for s in a], y=[s["r"] for s in a], mode="markers+text", name=kind,
                                     text=[s["id"] for s in a], textposition="top center", textfont=dict(size=10, color="white"),
                                     marker=dict(symbol=KIND_SYMBOL[kind], size=13, color=KIND_COLOR[kind], line=dict(color="black", width=1)),
                                     hovertext=[f"{s['id']} {s['status']} target {s['target']}" for s in a], hoverinfo="text"))
        bad = [a for a in snaps if a.get("failed")]
        if bad:
            fig.add_trace(go.Scatter(x=[a["c"] for a in bad], y=[a["r"] for a in bad], mode="markers+text",
                                     marker=dict(symbol="x", size=20, color="#ff2d55"), text=[f"{a['id']} FAILED" for a in bad],
                                     textposition="top center", textfont=dict(color="#ff2d55", size=11), name="failed unit"))
    if secondary:
        fig.add_trace(go.Scatter(x=[secondary[1]], y=[secondary[0]], mode="markers+text", marker=dict(symbol="star", size=22, color="#fff",
                                 line=dict(color="#ff2d55", width=2)), text=["new ignition"], textposition="bottom center",
                                 textfont=dict(color="white"), name="secondary ignition"))
    if wind is not None:
        to = math.radians((wind.wind_from_deg + 180) % 360)
        x0, y0 = W - 7, 6
        fig.add_annotation(x=x0 + 4 * math.sin(to), y=y0 - 4 * math.cos(to), ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowsize=1.5, arrowwidth=3, arrowcolor="#5ac8fa", text="")
        fig.add_annotation(x=x0, y=y0 + 5, text=f"wind {wind.wind_ms:.0f} m/s", showarrow=False, font=dict(color="#5ac8fa", size=12))
    if alert_list:
        fig.add_trace(go.Scatter(x=[a["col"] for a in alert_list], y=[a["row"] for a in alert_list], mode="markers+text",
                                 marker=dict(symbol="triangle-up", size=18, color=[LEVEL_COLOR[a["level"]] for a in alert_list],
                                             line=dict(color="black", width=1)),
                                 text=[f"{a['zone_id']} {a['level']}" for a in alert_list], textposition="bottom center",
                                 textfont=dict(color="white", size=10), name="alert zones"))
    fig.update_layout(title=title, height=height, margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=-0.12, font=dict(size=11)),
                      paper_bgcolor="#0d1117", plot_bgcolor="#0d1117", font=dict(color="#e6edf3"),
                      xaxis=dict(title=f"east → ({cell_m:.0f} m cells)", showgrid=False, range=[-0.5, W - 0.5]),
                      yaxis=dict(title="north at top", showgrid=False, range=[H - 0.5, -0.5]))
    return fig


def heat(a, title, cs="YlOrRd", zmin=None, zmax=None, unit="", height=360):
    fig = px.imshow(a, color_continuous_scale=cs, zmin=zmin, zmax=zmax, origin="upper", aspect="equal")
    fig.update_layout(title=title, height=height, margin=dict(l=0, r=0, t=40, b=0), coloraxis_colorbar=dict(title=unit),
                      paper_bgcolor="#0d1117", font=dict(color="#e6edf3"))
    return fig


def geo_map(points, center, zoom=9, height=460, title="", lines=()):
    """points: list of dict(lat, lon, label, color, size, symbol-name group); lines: list of dict(lats, lons, color, name)."""
    fig = go.Figure()
    for ln in lines:
        fig.add_trace(go.Scattermap(lat=ln["lats"], lon=ln["lons"], mode="lines", line=dict(color=ln["color"], width=ln.get("width", 2)),
                                    name=ln["name"], hoverinfo="name", showlegend=ln.get("legend", True)))
    groups = {}
    for p in points:
        groups.setdefault(p["group"], []).append(p)
    for g, pts in groups.items():
        fig.add_trace(go.Scattermap(lat=[p["lat"] for p in pts], lon=[p["lon"] for p in pts], mode="markers",
                                    marker=dict(size=[p.get("size", 10) for p in pts], color=pts[0]["color"]),
                                    text=[p["label"] for p in pts], hoverinfo="text", name=g))
    fig.update_layout(map=dict(style="open-street-map", center=dict(lat=center[0], lon=center[1]), zoom=zoom),
                      height=height, margin=dict(l=0, r=0, t=30 if title else 0, b=0), title=title,
                      paper_bgcolor="#0d1117", font=dict(color="#e6edf3"), legend=dict(orientation="h", y=-0.02))
    return fig
