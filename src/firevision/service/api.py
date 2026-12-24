"""FireVision REST API (FastAPI). Run:  uvicorn firevision.service.api:app --host 0.0.0.0 --port 8000
Docs at /docs. Roles: viewer (read), operator (detect + confirm/reject), admin (users).
First admin: env FIREVISION_ADMIN_USER / FIREVISION_ADMIN_PASSWORD at start-up (never stored in the repo).

Endpoints
  GET  /health                      liveness + model/db status (no login)
  GET  /metrics                     Prometheus text format (no login; put behind your network policy)
  POST /auth/login                  form: username, password -> bearer token (12 h)
  POST /users                       admin: create user
  POST /detect/image                operator: upload image -> P(fire), P(smoke), boxes, CV variables; raises a PENDING alert if fire/smoke
  POST /detect/firms                operator: FIRMS hotspots near a point (live with MAP_KEY) -> incidents; PENDING alert per incident
  GET  /alerts?status=pending       viewer
  POST /alerts/{id}/confirm         operator: confirm -> sends via SMS / WhatsApp / webhook / Telegram hooks (dry run if not configured)
  POST /alerts/{id}/reject          operator: reject (false alarm) -> image kept as hard negative
  GET  /stats                       viewer
  GET  /channels                    viewer: which alert channels (Telegram / SMS / WhatsApp / webhook) are configured
  POST /locate/triangulate          operator: JSON list of camera bearings -> fire position + 95% ellipse
"""
from __future__ import annotations
import os, time, shutil
from pathlib import Path
import numpy as np, cv2
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form, Header
from fastapi.responses import PlainTextResponse
from . import db, notify

app = FastAPI(title="FireVision API", version="1.0", description="Wildfire detection, operator-confirmed alerts and notification hooks")
CONN = db.connect()
_PIPE = None
_T0 = time.time()
_REQ = {"detect_image": 0, "detect_firms": 0, "errors": 0}
_LAT = []
ROOT = db.ROOT

if os.environ.get("FIREVISION_ADMIN_USER") and os.environ.get("FIREVISION_ADMIN_PASSWORD"):
    if not CONN.execute("SELECT 1 FROM users WHERE username=?", (os.environ["FIREVISION_ADMIN_USER"],)).fetchone():
        db.add_user(CONN, os.environ["FIREVISION_ADMIN_USER"], os.environ["FIREVISION_ADMIN_PASSWORD"], "admin")


def pipe():
    global _PIPE
    if _PIPE is None:
        from firevision.inference import FirePipeline
        _PIPE = FirePipeline()
    return _PIPE


def need(role):
    rank = {r: i for i, r in enumerate(db.ROLES)}

    def dep(authorization: str = Header(default="")):
        u = db.user_of(CONN, authorization.removeprefix("Bearer ").strip())
        if not u:
            raise HTTPException(401, "login required")
        if rank[u["role"]] < rank[role]:
            raise HTTPException(403, f"needs role {role}")
        return u
    return dep


@app.get("/health")
def health():
    return dict(status="ok", uptime_s=round(time.time() - _T0), models_loaded=_PIPE is not None, db=str(CONN.execute("PRAGMA database_list").fetchone()[2]))


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    s = db.stats(CONN); lines = [f"firevision_uptime_seconds {time.time() - _T0:.0f}"]
    lines += [f"firevision_{k} {v}" for k, v in s.items()]
    lines += [f'firevision_requests_total{{endpoint="{k}"}} {v}' for k, v in _REQ.items()]
    if _LAT:
        lines.append(f"firevision_detect_latency_ms_p50 {np.median(_LAT[-200:]):.1f}")
    return "\n".join(lines) + "\n"


@app.post("/auth/login")
def auth_login(username: str = Form(...), password: str = Form(...)):
    tok = db.login(CONN, username, password)
    if not tok:
        raise HTTPException(401, "wrong username or password")
    return dict(access_token=tok, token_type="bearer", role=db.user_of(CONN, tok)["role"])


@app.post("/users")
def create_user(username: str = Form(...), password: str = Form(...), role: str = Form("operator"), u=Depends(need("admin"))):
    try:
        db.add_user(CONN, username, password, role)
    except AssertionError as e:
        raise HTTPException(400, str(e))
    return dict(created=username, role=role)


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...), camera: str = Form(""), lat: float | None = Form(None), lon: float | None = Form(None),
                       u=Depends(need("operator"))):
    from firevision.command import cv_features as cvf
    _REQ["detect_image"] += 1; t0 = time.time()
    img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        _REQ["errors"] += 1; raise HTTPException(400, "not an image")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB); P = pipe()
    p = P.classify(rgb, tiles=True); boxes = P.detect(rgb, 0.2); m = cvf.measure_image(rgb, p, boxes)
    _LAT.append((time.time() - t0) * 1000)
    did = db.add_detection(CONN, "api_image", float(p["fire"]), float(p["smoke"]), lat, lon, camera, payload=dict(m=m, boxes=boxes))
    alert_id = None
    if m["severity_class"] != "none":
        fdir = ROOT / "data" / "alert_frames"; fdir.mkdir(parents=True, exist_ok=True); fp = fdir / f"api_{did}.jpg"; cv2.imwrite(str(fp), img)
        alert_id = db.raise_alert(CONN, did, "WARNING", f"Fire/smoke detected{' on ' + camera if camera else ''}",
                                  f"P(fire) {p['fire']:.2f}, P(smoke) {p['smoke']:.2f}, severity {m['severity_class']}", lat, lon, str(fp))
    return dict(detection_id=did, alert_id=alert_id, probs=p, boxes=boxes, variables=m, latency_ms=round(_LAT[-1], 1))


@app.post("/detect/firms")
def detect_firms(lat: float = Form(...), lon: float = Form(...), radius_km: float = Form(30), days: int = Form(1), u=Depends(need("operator"))):
    from firevision.command import satellite
    _REQ["detect_firms"] += 1
    try:
        hs = satellite.live(lat, lon, radius_km, days)
    except Exception as e:
        _REQ["errors"] += 1; raise HTTPException(502, f"FIRMS query failed: {e}")
    inc = satellite.incidents(hs) if len(hs) else []
    out = []
    for r in (inc.itertuples() if len(hs) else []):
        did = db.add_detection(CONN, "firms_live", None, None, float(r.lat), float(r.lon), payload=dict(n=int(r.n_hotspots)))
        aid = db.raise_alert(CONN, did, "WATCH", f"Satellite hotspots ({int(r.n_hotspots)})", f"FRP {r.frp_total_mw:.0f} MW", float(r.lat), float(r.lon))
        out.append(dict(alert_id=aid, lat=float(r.lat), lon=float(r.lon), hotspots=int(r.n_hotspots)))
    return dict(hotspots=len(hs), incidents=out)


@app.get("/alerts")
def list_alerts(status: str | None = None, limit: int = 100, u=Depends(need("viewer"))):
    return db.alerts(CONN, status, limit)


@app.post("/alerts/{alert_id}/confirm")
def confirm(alert_id: int, u=Depends(need("operator"))):
    a = db.get_alert(CONN, alert_id)
    if not a: raise HTTPException(404, "no such alert")
    if a["status"] != "pending": raise HTTPException(409, f"alert already {a['status']}")
    db.decide(CONN, alert_id, u["username"], True)
    return dict(alert=db.get_alert(CONN, alert_id), notifications=notify.send_confirmed(CONN, alert_id))


@app.post("/alerts/{alert_id}/reject")
def reject(alert_id: int, reason: str = Form("false alarm"), u=Depends(need("operator"))):
    a = db.get_alert(CONN, alert_id)
    if not a: raise HTTPException(404, "no such alert")
    if a["status"] != "pending": raise HTTPException(409, f"alert already {a['status']}")
    db.decide(CONN, alert_id, u["username"], False, reason)
    if a["image_path"] and Path(a["image_path"]).exists():
        hn = ROOT / "data" / "hard_negatives"; hn.mkdir(parents=True, exist_ok=True); shutil.copy(a["image_path"], hn / Path(a["image_path"]).name)
    return dict(alert=db.get_alert(CONN, alert_id))


@app.get("/stats")
def stats(u=Depends(need("viewer"))):
    return db.stats(CONN)


@app.get("/channels")
def channels(u=Depends(need("viewer"))):
    """Which alert channels are configured (no secrets returned)."""
    from . import telegram
    return dict(telegram=telegram.configured(), sms=bool(os.environ.get("TWILIO_ACCOUNT_SID") and os.environ.get("ALERT_SMS_TO")),
                whatsapp=bool(os.environ.get("TWILIO_ACCOUNT_SID") and os.environ.get("ALERT_WHATSAPP_TO")), webhook=bool(os.environ.get("ALERT_WEBHOOK_URL")))


@app.post("/locate/triangulate")
def locate_triangulate(obs: list[dict], u=Depends(need("operator"))):
    """Body: [{"lat":..,"lon":..,"bearing_deg":..,"sigma_deg":2}, ...] from 2+ cameras -> fire position + 95% ellipse."""
    from firevision.command import geometry as geo
    r = geo.triangulate(obs) if len(obs) >= 2 else None
    if not r: raise HTTPException(400, "need 2+ non-parallel bearings from different camera positions")
    return r
