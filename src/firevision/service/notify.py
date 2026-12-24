"""Alert hooks: SMS and WhatsApp (Twilio REST API) and a generic JSON webhook (Slack/Teams/your server).
Only CONFIRMED alerts are sent. With no credentials configured every message is recorded as 'dry_run' in the outbox
table (so the full flow can be tested without sending anything).
Env vars (never stored in the repo):
  TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM (SMS number), TWILIO_WHATSAPP_FROM (e.g. whatsapp:+14155238886)
  ALERT_SMS_TO, ALERT_WHATSAPP_TO  (comma-separated E.164 numbers),  ALERT_WEBHOOK_URL
  TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_IDS  (see telegram.py)
"""
from __future__ import annotations
import os, json, time
import requests
from . import db


def _targets(var):
    return [x.strip() for x in os.environ.get(var, "").split(",") if x.strip()]


def format_alert(a: dict) -> str:
    loc = f" at {a['lat']:.4f}N {a['lon']:.4f}E" if a.get("lat") is not None else ""
    return f"[FireVision {a['level']}] {a['title']}{loc}. {a['body']} (confirmed by {a.get('decided_by')})"[:1500]


def _twilio(to, body, from_):
    sid, tok = os.environ["TWILIO_ACCOUNT_SID"], os.environ["TWILIO_AUTH_TOKEN"]
    r = requests.post(f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json", data=dict(To=to, From=from_, Body=body), auth=(sid, tok), timeout=15)
    r.raise_for_status(); return r.json().get("sid")


def send_confirmed(c, alert_id: int) -> list[dict]:
    a = db.get_alert(c, alert_id)
    if not a or a["status"] != "confirmed":
        raise ValueError("only confirmed alerts are sent (human confirmation required)")
    body = format_alert(a); out = []
    have_tw = all(os.environ.get(k) for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN"))
    jobs = [("sms", t, os.environ.get("TWILIO_FROM")) for t in _targets("ALERT_SMS_TO")]
    jobs += [("whatsapp", t if t.startswith("whatsapp:") else f"whatsapp:{t}", os.environ.get("TWILIO_WHATSAPP_FROM")) for t in _targets("ALERT_WHATSAPP_TO")]
    if os.environ.get("ALERT_WEBHOOK_URL"):
        jobs.append(("webhook", os.environ["ALERT_WEBHOOK_URL"], None))
    from . import telegram
    if not jobs and not telegram.configured():
        jobs = [("none_configured", "-", None)]
    for ch, to, frm in jobs:
        try:
            if ch == "webhook":
                requests.post(to, json=dict(text=body, alert=a), timeout=15).raise_for_status(); st, det = "sent", "200"
            elif ch in ("sms", "whatsapp") and have_tw and frm:
                st, det = "sent", _twilio(to, body, frm)
            else:
                st, det = "dry_run", "no credentials configured: message not sent"
        except Exception as e:
            st, det = "failed", str(e)[:300]
        c.execute("INSERT INTO outbox(ts,alert_id,channel,target,status,detail) VALUES(?,?,?,?,?,?)", (time.time(), alert_id, ch, to, st, det)); c.commit()
        out.append(dict(channel=ch, target=to, status=st, detail=det))
    if telegram.configured():
        for r in telegram.send_alert(a, body):
            c.execute("INSERT INTO outbox(ts,alert_id,channel,target,status,detail) VALUES(?,?,?,?,?,?)", (time.time(), alert_id, r["channel"], r["target"], r["status"], r["detail"])); c.commit()
            out.append(r)
    db.audit(c, "system", "notify", dict(alert=alert_id, results=out)); return out
