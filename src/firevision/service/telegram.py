"""Telegram field-alert bot (Bot API over HTTPS, long polling; no extra library).
Outgoing: confirmed alerts (text + the alert frame as a photo) go to every chat in TELEGRAM_CHAT_IDS.
Incoming (only from the authorised chats): /status, /alerts, /confirm <id>, /reject <id> [reason], /help,
and a PHOTO sent to the bot is run through the detector; a fire/smoke hit becomes a PENDING alert.
Env (never stored in the repo): TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_IDS (comma-separated chat ids).
Run the bot:  python -m firevision.service.telegram      (create the bot with @BotFather to get a token)
"""
from __future__ import annotations
import os, time, json
import requests
from . import db

API = "https://api.telegram.org"


def configured() -> bool:
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN") and chat_ids())


def chat_ids() -> list[str]:
    return [x.strip() for x in os.environ.get("TELEGRAM_CHAT_IDS", "").split(",") if x.strip()]


def _call(method, token=None, files=None, timeout=20, **data):
    token = token or os.environ["TELEGRAM_BOT_TOKEN"]
    r = requests.post(f"{API}/bot{token}/{method}", data=data, files=files, timeout=timeout)
    r.raise_for_status(); j = r.json()
    if not j.get("ok"): raise RuntimeError(j.get("description", "telegram error"))
    return j["result"]


def send_alert(a: dict, text: str) -> list[dict]:
    """Send one confirmed alert to all authorised chats. Returns per-chat results (sent / failed)."""
    out = []
    for cid in chat_ids():
        try:
            img = a.get("image_path")
            if img and os.path.exists(img):
                with open(img, "rb") as f:
                    _call("sendPhoto", files={"photo": f}, chat_id=cid, caption=text[:1000])
            else:
                _call("sendMessage", chat_id=cid, text=text)
            if a.get("lat") is not None:
                _call("sendLocation", chat_id=cid, latitude=a["lat"], longitude=a["lon"])
            out.append(dict(channel="telegram", target=cid, status="sent", detail="ok"))
        except Exception as e:
            out.append(dict(channel="telegram", target=cid, status="failed", detail=str(e)[:300]))
    return out


def handle_command(c, text: str, who: str) -> str:
    """Pure command handler (testable without Telegram)."""
    parts = (text or "").strip().split(maxsplit=2); cmd = parts[0].split("@")[0].lower() if parts else ""
    if cmd in ("/start", "/help", ""):
        return "FireVision bot. /status, /alerts, /confirm <id>, /reject <id> [reason]. Send a photo to check it for fire/smoke."
    if cmd == "/status":
        s = db.stats(c); return "\n".join(f"{k.replace('_', ' ')}: {v}" for k, v in s.items())
    if cmd == "/alerts":
        p = db.alerts(c, "pending", 10)
        return "No pending alerts." if not p else "\n".join(f"#{a['id']} [{a['level']}] {a['title']}" for a in p)
    if cmd in ("/confirm", "/reject"):
        if len(parts) < 2 or not parts[1].lstrip("#").isdigit(): return f"Usage: {cmd} <alert id>"
        aid = int(parts[1].lstrip("#")); a = db.get_alert(c, aid)
        if not a: return f"Alert #{aid} not found."
        if a["status"] != "pending": return f"Alert #{aid} is already {a['status']}."
        db.decide(c, aid, who, cmd == "/confirm", parts[2] if len(parts) > 2 else "via telegram")
        if cmd == "/confirm":
            from . import notify
            res = notify.send_confirmed(c, aid)
            return f"Alert #{aid} confirmed. Sent: " + ", ".join(f"{r['channel']}={r['status']}" for r in res)
        return f"Alert #{aid} rejected."
    return "Unknown command. /help"


def handle_photo(c, img_bytes: bytes, who: str, scorer=None) -> str:
    """Run the detector on a photo from the field. Hit -> pending alert (operator must still confirm)."""
    import numpy as np, cv2
    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None: return "Could not read the image."
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    th = (0.55, 0.44)
    if scorer is None:
        from ..inference import FirePipeline
        pipe = FirePipeline(use_detector=False); scorer = lambda x: pipe.classify(x, tiles=True); th = tuple(pipe.th)
    r = scorer(rgb); pf, ps = float(r["fire"]), float(r["smoke"])          # probabilities
    det = db.add_detection(c, "telegram", pf, ps, camera=who)
    hit = pf >= th[0] or ps >= th[1]
    if not hit:
        return f"No fire or smoke detected (P fire {pf:.2f}, P smoke {ps:.2f})."
    os.makedirs("data/alert_frames", exist_ok=True); path = f"data/alert_frames/telegram_{det}.jpg"
    cv2.imwrite(path, img)
    aid = db.raise_alert(c, det, "WARNING", "Field photo: possible fire/smoke", f"Sent by {who}. P fire {pf:.2f}, P smoke {ps:.2f}", image_path=path)
    return f"Possible fire/smoke (P fire {pf:.2f}, P smoke {ps:.2f}). Pending alert #{aid}: an operator must confirm before it is sent."


def _poll(token, offset, timeout):
    t = token or os.environ["TELEGRAM_BOT_TOKEN"]
    r = requests.post(f"{API}/bot{t}/getUpdates", data=dict(offset=offset, timeout=timeout), timeout=timeout + 10)
    r.raise_for_status(); return r.json().get("result", [])


def poll_once(c, offset=0, scorer=None, token=None, timeout=25) -> int:
    """One long-poll round. Ignores chats that are not authorised. Returns the next offset."""
    allowed = set(chat_ids())
    for u in _poll(token, offset, timeout):
        offset = u["update_id"] + 1; m = u.get("message") or {}
        cid = str((m.get("chat") or {}).get("id", "")); who = f"telegram:{(m.get('from') or {}).get('username') or cid}"
        if cid not in allowed:
            db.audit(c, who, "telegram_rejected_chat", dict(chat=cid)); continue
        if m.get("photo"):
            fid = m["photo"][-1]["file_id"]; fp = _call("getFile", token=token, file_id=fid)["file_path"]
            tok = token or os.environ["TELEGRAM_BOT_TOKEN"]
            data = requests.get(f"{API}/file/bot{tok}/{fp}", timeout=30).content
            reply = handle_photo(c, data, who, scorer)
        else:
            reply = handle_command(c, m.get("text", ""), who)
        _call("sendMessage", token=token, chat_id=cid, text=reply)
    return offset


def main():
    if not configured():
        raise SystemExit("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_IDS first (see .env.example).")
    c = db.connect(); off = 0; print("FireVision Telegram bot running. Ctrl+C to stop.")
    while True:
        try:
            off = poll_once(c, off)
        except Exception as e:
            print("poll error:", e); time.sleep(5)


if __name__ == "__main__":
    main()
