"""FireVision dashboard:  streamlit run app/app.py"""
import sys, os, json, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd, cv2, streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from firevision.inference import FirePipeline, VideoScorer, draw
from firevision.temporal import alerts
from firevision import weather, firms

st.set_page_config(page_title="FireVision - forest fire detection", layout="wide")


@st.cache_resource
def load_pipeline():
    return FirePipeline()


@st.cache_resource
def load_video():
    return VideoScorer()


pipe = load_pipeline()
cfg = pipe.cfg
st.title("FireVision: forest fire and smoke detection from images and video")
st.caption("Ensemble classifier + YOLO detector + temporal alerting + NASA FIRMS satellite cross-check. "
           "Models trained on D-Fire (CC0) and evaluated on Pyronear wildfire camera sequences (Apache-2.0).")

with st.sidebar:
    st.header("Settings")
    th_fire = st.slider("Fire threshold", 0.05, 0.95, float(pipe.th[0]), 0.01)
    th_smoke = st.slider("Smoke threshold", 0.05, 0.95, float(pipe.th[1]), 0.01)
    tiles = st.checkbox("Tile large frames (2x2) for small distant smoke", True)
    det_conf = st.slider("Detector box confidence", 0.05, 0.9, 0.25, 0.05)
    st.divider()
    st.subheader("Camera location (for satellite check)")
    lat = st.number_input("Latitude", value=11.41, format="%.4f")
    lon = st.number_input("Longitude", value=76.70, format="%.4f")
    key_in = st.text_input("NASA FIRMS MAP_KEY (or set FIRMS_MAP_KEY)", type="password")
    st.caption("Deployed members: " + ", ".join(m["name"] for m in cfg["members"]))

tab_img, tab_vid, tab_sat, tab_res, tab_data = st.tabs(["Image", "Video", "Satellite (FIRMS)", "Model results", "Datasets & licences"])


def verdict(p):
    f, s = p["fire"] >= th_fire, p["smoke"] >= th_smoke
    if f and s: return "FIRE and SMOKE detected", "error"
    if f: return "FIRE detected", "error"
    if s: return "SMOKE detected (possible early-stage fire)", "warning"
    return "No fire or smoke detected", "success"


with tab_img:
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    cond = st.selectbox("Optional: simulate weather on this image (robustness demo)", weather.CONDITIONS)
    if up:
        img = cv2.cvtColor(cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        img = weather.apply(img, cond, seed=0)
        t0 = time.time(); p = pipe.classify(img, tiles=tiles); dets = pipe.detect(img, det_conf); ms = (time.time() - t0) * 1000
        msg, kind = verdict(p); getattr(st, kind)(msg)
        c1, c2 = st.columns([3, 2])
        c1.image(draw(img, dets, p), caption=f"{len(dets)} box(es); {ms:.0f} ms on this machine", use_container_width=True)
        c2.metric("Fire probability", f"{p['fire']:.2f}", help=f"threshold {th_fire:.2f}")
        c2.metric("Smoke probability", f"{p['smoke']:.2f}", help=f"threshold {th_smoke:.2f}")
        c2.write("Per-model probabilities [fire, smoke] (ensemble = mean):")
        c2.dataframe(pd.DataFrame(p["per_member"], index=["fire", "smoke"]).T.round(3))
        if dets: c2.dataframe(pd.DataFrame(dets)[["cls", "conf"]].round(3))

with tab_vid:
    st.write("Upload a camera video (or a time-lapse). Frames are sampled, scored on the full frame + 2x2 tiles, "
             "and an alert is raised by the selected temporal rule. The GRU is the best method in our tests "
             "(46/52 real test fires caught at <=10% false alarms, vs 27/52 for single-frame).")
    upv = st.file_uploader("Upload a video (mp4/avi/mov)", type=["mp4", "avi", "mov", "mkv"])
    c1, c2, c3 = st.columns(3)
    fps_s = c1.number_input("Frames analysed per second", 0.1, 10.0, 1.0, 0.1)
    method = c2.selectbox("Alert rule", ["GRU temporal model", "kofn", "ema", "single"], help="kofn = k of the last n frames above threshold")
    k = c3.number_input("k (kofn)", 1, 10, 2); n = c3.number_input("n (kofn)", 1, 15, 3)
    if upv and st.button("Analyse video"):
        vs = load_video()
        tmp = tempfile.NamedTemporaryFile(suffix=Path(upv.name).suffix, delete=False); tmp.write(upv.read()); tmp.close()
        cap = cv2.VideoCapture(tmp.name); vfps = cap.get(cv2.CAP_PROP_FPS) or 25; total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(round(vfps / fps_s))); times, cps, frames = [], [], []
        bar = st.progress(0.0)
        for i in range(0, max(total, 1), step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
            if not ok: break
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB); cps.append(vs.crop_probs(rgb)); times.append(i / vfps)
            frames.append(cv2.resize(rgb, (min(960, rgb.shape[1]), int(rgb.shape[0] * min(960, rgb.shape[1]) / rgb.shape[1]))))
            bar.progress(min(1.0, (i + 1) / max(total, 1)))
        cap.release(); os.unlink(tmp.name)
        if cps:
            cp = np.array(cps); df = pd.DataFrame(dict(time_s=times, fire=cp[:, :, 0].max(1), smoke=cp[:, :, 1].max(1)))
            df["frame_score"] = cp.max(axis=(1, 2))
            if method == "GRU temporal model":
                df["gru"] = vs.gru_scores(cp); df["alert"] = df.gru >= vs.th; plot_cols = ["fire", "smoke", "gru"]
            else:
                th = float(np.mean([th_fire, th_smoke])); df["alert"] = alerts(df.frame_score.values, method, th, k=int(k), n=int(n)); plot_cols = ["fire", "smoke"]
            st.line_chart(df.set_index("time_s")[plot_cols])
            if df.alert.any():
                j = int(df.alert.idxmax()); t = df.time_s[j]
                st.error(f"ALERT raised at t = {t:.1f} s by '{method}'; {int(df.alert.sum())} of {len(df)} sampled frames in alert")
                st.image(draw(frames[j], pipe.detect(frames[j], det_conf)), caption=f"first alert frame, t={t:.1f}s")
            else:
                st.success("No alert raised for this video")
            st.dataframe(df.round(3))

with tab_sat:
    st.write("Cross-check camera alerts against NASA FIRMS VIIRS active-fire detections near the camera.")
    r = st.slider("Radius (km)", 5, 100, 25); days = st.slider("Days", 1, 5, 2)
    cam_alert = st.checkbox("Camera currently alerting", False)
    if st.button("Query FIRMS"):
        try:
            hs = firms.hotspots(lat, lon, r, days, key=key_in or None)
            st.info(firms.corroborate(cam_alert, hs))
            if len(hs):
                st.map(hs.rename(columns={"latitude": "lat", "longitude": "lon"})[["lat", "lon"]])
                st.dataframe(hs[[c for c in ["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp", "source", "dist_km"] if c in hs]])
        except Exception as e:
            st.warning(f"FIRMS query failed: {e}")

with tab_res:
    R = ROOT / "results"
    for title, f in [("Backbone comparison (frozen features, D-Fire test)", "backbone_comparison.csv"),
                     ("Ensembles", "ensemble_comparison.csv"), ("Final models", "final_comparison.csv"),
                     ("Weather robustness", "weather_robustness.csv"), ("Video / temporal alerting (Pyronear test videos)", "video_temporal_comparison.csv")]:
        if (R / f).exists():
            st.subheader(title); st.dataframe(pd.read_csv(R / f).round(4))
    if (R / "yolo_detection.json").exists():
        st.subheader("YOLO detector (D-Fire test)"); st.json(json.load(open(R / "yolo_detection.json")))
    for png in sorted((ROOT / "docs" / "figures").glob("*.png")):
        st.image(str(png), caption=png.stem)

with tab_data:
    p = ROOT / "DATASETS.md"
    st.markdown(p.read_text() if p.exists() else "See DATASETS.md")
