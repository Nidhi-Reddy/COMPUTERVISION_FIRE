"""Service layer: logins, roles, detection -> pending alert -> operator confirm -> notification (dry run)."""
import os, sys, importlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def client(tmp_path):
    os.environ["FIREVISION_DB"] = str(tmp_path / "t.db")
    os.environ["FIREVISION_ADMIN_USER"], os.environ["FIREVISION_ADMIN_PASSWORD"] = "admin", "admin-pass-123"
    for k in ("ALERT_SMS_TO", "ALERT_WHATSAPP_TO", "ALERT_WEBHOOK_URL", "TWILIO_ACCOUNT_SID", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_IDS"):
        os.environ.pop(k, None)
    import firevision.service.api as api
    importlib.reload(api)
    from fastapi.testclient import TestClient
    return TestClient(api.app), api


def test_auth_roles_and_alert_flow(tmp_path):
    c, api = client(tmp_path)
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/alerts").status_code == 401
    adm = c.post("/auth/login", data=dict(username="admin", password="admin-pass-123")).json()["access_token"]
    H = {"Authorization": f"Bearer {adm}"}
    assert c.post("/users", data=dict(username="op", password="op-pass-123", role="operator"), headers=H).status_code == 200
    assert c.post("/users", data=dict(username="v", password="viewer-pass1", role="viewer"), headers=H).status_code == 200
    assert c.post("/auth/login", data=dict(username="op", password="wrong")).status_code == 401
    op = {"Authorization": "Bearer " + c.post("/auth/login", data=dict(username="op", password="op-pass-123")).json()["access_token"]}
    vw = {"Authorization": "Bearer " + c.post("/auth/login", data=dict(username="v", password="viewer-pass1")).json()["access_token"]}
    from firevision.service import db
    did = db.add_detection(api.CONN, "test", 0.9, 0.8)
    aid = db.raise_alert(api.CONN, did, "WARNING", "test fire", "unit test")
    assert c.post(f"/alerts/{aid}/confirm", headers=vw).status_code == 403            # viewers cannot confirm
    assert [a["id"] for a in c.get("/alerts?status=pending", headers=vw).json()] == [aid]
    r = c.post(f"/alerts/{aid}/confirm", headers=op).json()
    assert r["alert"]["status"] == "confirmed" and r["notifications"][0]["status"] == "dry_run"   # nothing sent without credentials
    assert c.post(f"/alerts/{aid}/confirm", headers=op).status_code == 409            # no double send
    aid2 = db.raise_alert(api.CONN, did, "WATCH", "maybe", "unit test")
    assert c.post(f"/alerts/{aid2}/reject", headers=op).json()["alert"]["status"] == "rejected"
    m = c.get("/metrics").text
    assert "firevision_alerts_confirmed 1" in m and "firevision_alerts_rejected 1" in m


def test_unconfirmed_alert_cannot_be_sent(tmp_path):
    c, api = client(tmp_path)
    from firevision.service import db, notify
    aid = db.raise_alert(api.CONN, None, "WARNING", "x", "y")
    try:
        notify.send_confirmed(api.CONN, aid); assert False
    except ValueError:
        pass


def test_channels_and_triangulation_endpoints(tmp_path):
    c, api = client(tmp_path)
    H = {"Authorization": "Bearer " + c.post("/auth/login", data=dict(username="admin", password="admin-pass-123")).json()["access_token"]}
    assert c.get("/channels", headers=H).json() == dict(telegram=False, sms=False, whatsapp=False, webhook=False)
    r = c.post("/locate/triangulate", json=[dict(lat=11.40, lon=76.60, bearing_deg=45), dict(lat=11.40, lon=76.70, bearing_deg=315)], headers=H)
    assert r.status_code == 200 and abs(r.json()["lon"] - 76.65) < 1e-6
    assert c.post("/locate/triangulate", json=[dict(lat=11.4, lon=76.6, bearing_deg=0)], headers=H).status_code == 400
