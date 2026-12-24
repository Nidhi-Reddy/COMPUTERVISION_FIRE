"""SQLite store for detections, alerts (with the human confirm step), users and an audit log.
One file (FIREVISION_DB, default data/firevision.db). Swap for PostgreSQL in production by changing connect()."""
from __future__ import annotations
import os, json, sqlite3, time, hashlib, secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = """
CREATE TABLE IF NOT EXISTS users(username TEXT PRIMARY KEY, pw_hash TEXT, salt TEXT, role TEXT, created REAL);
CREATE TABLE IF NOT EXISTS tokens(token TEXT PRIMARY KEY, username TEXT, expires REAL);
CREATE TABLE IF NOT EXISTS detections(id INTEGER PRIMARY KEY, ts REAL, source TEXT, camera TEXT, lat REAL, lon REAL,
  p_fire REAL, p_smoke REAL, gru REAL, payload TEXT);
CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY, ts REAL, detection_id INTEGER, level TEXT, title TEXT, body TEXT,
  lat REAL, lon REAL, status TEXT DEFAULT 'pending', decided_by TEXT, decided_ts REAL, reason TEXT, image_path TEXT);
CREATE TABLE IF NOT EXISTS outbox(id INTEGER PRIMARY KEY, ts REAL, alert_id INTEGER, channel TEXT, target TEXT, status TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, ts REAL, who TEXT, action TEXT, detail TEXT);
"""
ROLES = ("viewer", "operator", "admin")


def connect(path: str | None = None) -> sqlite3.Connection:
    p = Path(path or os.environ.get("FIREVISION_DB", ROOT / "data" / "firevision.db")); p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p, check_same_thread=False); c.row_factory = sqlite3.Row; c.executescript(SCHEMA); return c


def audit(c, who, action, detail=""):
    c.execute("INSERT INTO audit(ts,who,action,detail) VALUES(?,?,?,?)", (time.time(), who, action, json.dumps(detail, default=str))); c.commit()


# ---------------- users / login ----------------
def _hash(pw: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()


def add_user(c, username, password, role="operator"):
    assert role in ROLES and len(password) >= 8, "role must be viewer/operator/admin; password >= 8 chars"
    salt = secrets.token_hex(16)
    c.execute("INSERT OR REPLACE INTO users VALUES(?,?,?,?,?)", (username, _hash(password, salt), salt, role, time.time())); c.commit()
    audit(c, "system", "add_user", dict(username=username, role=role))


def login(c, username, password, ttl_h=12) -> str | None:
    r = c.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    if not r or not secrets.compare_digest(r["pw_hash"], _hash(password, r["salt"])):
        audit(c, username, "login_failed"); return None
    tok = secrets.token_urlsafe(32)
    c.execute("INSERT INTO tokens VALUES(?,?,?)", (tok, username, time.time() + ttl_h * 3600)); c.commit(); audit(c, username, "login")
    return tok


def user_of(c, token) -> dict | None:
    r = c.execute("SELECT u.username, u.role FROM tokens t JOIN users u USING(username) WHERE token=? AND expires>?", (token, time.time())).fetchone()
    return dict(r) if r else None


# ---------------- detections / alerts ----------------
def add_detection(c, source, p_fire, p_smoke, lat=None, lon=None, camera="", gru=None, payload=None) -> int:
    cur = c.execute("INSERT INTO detections(ts,source,camera,lat,lon,p_fire,p_smoke,gru,payload) VALUES(?,?,?,?,?,?,?,?,?)",
                    (time.time(), source, camera, lat, lon, p_fire, p_smoke, gru, json.dumps(payload or {}, default=str)))
    c.commit(); return cur.lastrowid


def raise_alert(c, detection_id, level, title, body, lat=None, lon=None, image_path=None) -> int:
    """Creates a PENDING alert. Nothing is sent until an operator confirms it (human-in-the-loop)."""
    cur = c.execute("INSERT INTO alerts(ts,detection_id,level,title,body,lat,lon,image_path) VALUES(?,?,?,?,?,?,?,?)",
                    (time.time(), detection_id, level, title, body, lat, lon, image_path))
    c.commit(); audit(c, "system", "alert_pending", dict(id=cur.lastrowid, title=title)); return cur.lastrowid


def decide(c, alert_id, who, confirm: bool, reason=""):
    st = "confirmed" if confirm else "rejected"
    c.execute("UPDATE alerts SET status=?, decided_by=?, decided_ts=?, reason=? WHERE id=? AND status='pending'",
              (st, who, time.time(), reason, alert_id)); c.commit(); audit(c, who, f"alert_{st}", dict(id=alert_id, reason=reason))
    return get_alert(c, alert_id)


def get_alert(c, alert_id):
    r = c.execute("SELECT * FROM alerts WHERE id=?", (alert_id,)).fetchone(); return dict(r) if r else None


def alerts(c, status=None, limit=100):
    q = "SELECT * FROM alerts" + (" WHERE status=?" if status else "") + " ORDER BY id DESC LIMIT ?"
    return [dict(r) for r in c.execute(q, ((status, limit) if status else (limit,)))]


def stats(c) -> dict:
    g = lambda q: c.execute(q).fetchone()[0]
    return dict(detections_total=g("SELECT COUNT(*) FROM detections"), alerts_pending=g("SELECT COUNT(*) FROM alerts WHERE status='pending'"),
                alerts_confirmed=g("SELECT COUNT(*) FROM alerts WHERE status='confirmed'"), alerts_rejected=g("SELECT COUNT(*) FROM alerts WHERE status='rejected'"),
                notifications_sent=g("SELECT COUNT(*) FROM outbox WHERE status='sent'"), notifications_dry_run=g("SELECT COUNT(*) FROM outbox WHERE status='dry_run'"),
                notifications_failed=g("SELECT COUNT(*) FROM outbox WHERE status='failed'"))
