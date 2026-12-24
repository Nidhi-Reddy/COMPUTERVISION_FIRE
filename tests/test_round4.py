"""Round-4 modules: camera geometry, triangulation, drone projection/telemetry, Telegram bot (mocked HTTP)."""
import math, os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from firevision.command import geometry as G


def _dist_km(a, b, c, d):
    return math.hypot((d - b) * 111.32 * math.cos(math.radians(a)), (c - a) * 110.57)


def test_flat_ground_distance_matches_closed_form():
    # 20 m mast, level camera, base pixel 100 px below centre, hfov 60 on 1000 px -> fy = 866
    r = G.plume_from_camera(11.4, 76.7, 2000, 20, 90, 0, 60, 1000, 750, 500, 475, y_top=300)
    expect = 20 / math.tan(math.atan(100 / 866.025))
    assert abs(r["distance_km"] * 1000 - expect) < 35        # 30 m ray step
    assert r["plume_top_agl_m"] > 20


def test_triangulation_recovers_known_point():
    tgt = (11.45, 76.65); cams = [(11.40, 76.60), (11.40, 76.70), (11.50, 76.66)]
    obs = []
    for la, lo in cams:
        b = math.degrees(math.atan2((tgt[1] - lo) * math.cos(math.radians(la)), tgt[0] - la)) % 360
        obs.append(dict(lat=la, lon=lo, bearing_deg=b, sigma_deg=1.0))
    t = G.triangulate(obs)
    assert _dist_km(t["lat"], t["lon"], *tgt) < 0.05 and t["all_in_front"]
    assert G.triangulate([dict(lat=11.4, lon=76.6, bearing_deg=0), dict(lat=11.4, lon=76.7, bearing_deg=0)]) is None


def test_drone_nadir_centre_and_offset():
    la, lo, slant = G.drone_pixel_to_ground(11.4, 76.7, 100, 0, -90, 80, 4000, 3000, 2000, 1500)
    assert abs(la - 11.4) < 1e-6 and abs(slant - 100) < 1e-6
    la2, lo2, _ = G.drone_pixel_to_ground(11.4, 76.7, 100, 0, -90, 80, 4000, 3000, 2000, 0)   # top edge, north of drone
    assert la2 > 11.4 and abs(G.drone_gsd_m(100, 80, 4000) - 2 * 100 * math.tan(math.radians(40)) / 4000) < 1e-9
    assert G.drone_pixel_to_ground(11.4, 76.7, 100, 0, 0, 80, 4000, 3000, 2000, 100) is None   # above horizon


def test_parse_dji_srt():
    srt = ("1\n00:00:00,000 --> 00:00:00,033\nFrameCnt: 1 [latitude: 11.401234] [longitude: 76.701234] [rel_alt: 80.500 abs_alt: 2100.2] "
           "[gb_yaw: 45.0 gb_pitch: -60.0 gb_roll: 0.0]\n\n2\n00:00:01,000 --> 00:00:01,033\nGPS(76.7013,11.4013,81.0)")
    r = G.parse_srt(srt)
    assert len(r) == 2 and r[0]["gb_pitch"] == -60.0 and r[1]["lat"] == 11.4013 and r[1]["t_s"] == 1.0


def test_telegram_bot_commands_and_send(tmp_path, monkeypatch):
    from firevision.service import db, telegram, notify
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "TEST"); monkeypatch.setenv("TELEGRAM_CHAT_IDS", "42")
    for k in ("ALERT_SMS_TO", "ALERT_WHATSAPP_TO", "ALERT_WEBHOOK_URL"): monkeypatch.delenv(k, raising=False)
    sent = []

    class R:
        def __init__(self, j): self._j = j
        def raise_for_status(self): pass
        def json(self): return self._j
    def fake_post(url, data=None, files=None, timeout=None, **k):
        sent.append((url.rsplit("/", 1)[-1], dict(data or {})))
        if url.endswith("getUpdates"):
            return R({"ok": True, "result": [{"update_id": 7, "message": {"chat": {"id": 42}, "from": {"username": "ranger"}, "text": "/alerts"}},
                                              {"update_id": 8, "message": {"chat": {"id": 99}, "text": "/status"}}]})
        return R({"ok": True, "result": {}})
    monkeypatch.setattr(telegram.requests, "post", fake_post)
    c = db.connect(str(tmp_path / "t.db"))
    d = db.add_detection(c, "test", 0.9, 0.1); aid = db.raise_alert(c, d, "WARNING", "Test fire", "body", 11.4, 76.7)
    assert f"#{aid}" in telegram.handle_command(c, "/alerts", "u")
    assert telegram.poll_once(c, 0) == 9
    replies = [d for m, d in sent if m == "sendMessage"]
    assert len(replies) == 1 and replies[0]["chat_id"] == "42"          # unauthorised chat 99 ignored
    msg = telegram.handle_command(c, f"/confirm {aid}", "telegram:ranger")
    assert "telegram=sent" in msg and any(m == "sendLocation" for m, _ in sent)
    assert "already confirmed" in telegram.handle_command(c, f"/reject {aid}", "x")


def test_telegram_photo_creates_pending_alert(tmp_path, monkeypatch):
    import numpy as np, cv2
    from firevision.service import db, telegram
    monkeypatch.chdir(tmp_path)
    c = db.connect(str(tmp_path / "t.db")); ok, buf = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))
    msg = telegram.handle_photo(c, buf.tobytes(), "telegram:r", scorer=lambda x: dict(fire=0.9, smoke=0.2))
    assert "Pending alert" in msg and db.alerts(c, "pending")[0]["image_path"].endswith(".jpg")
    assert "No fire" in telegram.handle_photo(c, buf.tobytes(), "telegram:r", scorer=lambda x: dict(fire=0.1, smoke=0.1))


def test_drone_footprint_area_matches_gsd_and_oblique_centre():
    import numpy as np
    m = np.zeros((300, 400), bool); m[100:200, 150:250] = True
    r = G.drone_mask_footprint(m, 11.4, 76.7, 100, 0, -90, 80)
    assert abs(r["area_ha"] - 1e4 * G.drone_gsd_m(100, 80, 400) ** 2 / 1e4) / r["area_ha"] < 0.02
    la, lo, s = G.drone_pixel_to_ground(11.4, 76.7, 100, 90, -45, 80, 400, 300, 200, 150)   # 45 deg east -> 100 m east
    assert abs((lo - 76.7) * 111320 * math.cos(math.radians(11.4)) - 100) < 1 and abs(s - 141.42) < 0.1
