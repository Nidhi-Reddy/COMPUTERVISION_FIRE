"""Upgrade 3: evaluate the deployed video pipeline on YOUR OWN footage (e.g. Nilgiris watch-tower or drone videos).
Labels CSV (one row per video):  video, smoke_start_s   (leave smoke_start_s empty for videos with no fire/smoke)
Optional columns: site, notes.  Example: data/local_footage/labels_example.csv

Outputs results/local_footage_eval.csv (per video) + results/local_footage_summary.json:
  detected (alert at/after smoke start), delay_s, false alarm before smoke start / in negative videos (per hour),
and saves every falsely-alerting frame to data/hard_negatives/ (feeds upgrade 7: hard look-alike negatives).
  python scripts/22_eval_local_footage.py --labels data/local_footage/labels.csv --fps 1
"""
import sys, json, argparse
from pathlib import Path
import numpy as np, pandas as pd, cv2
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from firevision.inference import VideoScorer

ap = argparse.ArgumentParser(); ap.add_argument("--labels", default="data/local_footage/labels_example.csv")
ap.add_argument("--fps", type=float, default=1.0, help="frames analysed per second of video"); ap.add_argument("--max_frames", type=int, default=600)
ap.add_argument("--out", default="results/local_footage"); a = ap.parse_args()
vs = VideoScorer(); L = pd.read_csv(a.labels); hn = ROOT / "data" / "hard_negatives"; hn.mkdir(parents=True, exist_ok=True)
rows = []
for r in L.itertuples():
    path = Path(r.video) if Path(r.video).is_absolute() else ROOT / r.video
    cap = cv2.VideoCapture(str(path)); vfps = cap.get(cv2.CAP_PROP_FPS) or 25; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(vfps / a.fps))); idx = list(range(0, n, step))[:a.max_frames]; cps, frames = [], []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
        if not ok: break
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB); cps.append(vs.crop_probs(rgb)); frames.append(fr)
    cap.release()
    t = np.array(idx[:len(cps)]) / vfps; s = vs.gru_scores(np.array(cps)); al = s >= vs.th
    start = r.smoke_start_s if pd.notna(r.smoke_start_s) else None
    pre = al & (t < start) if start is not None else al
    for j in np.where(pre)[0]:
        cv2.imwrite(str(hn / f"{path.stem}_t{t[j]:.0f}s.jpg"), frames[j])
    post = al & (t >= start) if start is not None else np.zeros_like(al)
    pre_hours = ((start if start is not None else t[-1] + 1 / a.fps)) / 3600
    rows.append(dict(video=r.video, positive=start is not None, frames=len(t), detected=bool(post.any()) if start is not None else None,
                     delay_s=float(t[post][0] - start) if post.any() else None, false_alert_frames=int(pre.sum()),
                     false_alerts_per_hour=float(pre.sum() / max(pre_hours, 1e-9)) if pre_hours > 0 else 0.0, max_gru=float(s.max())))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows); Path(a.out).parent.mkdir(exist_ok=True); df.to_csv(a.out + "_eval.csv", index=False)
pos = df[df.positive]
summ = dict(videos=len(df), positives=len(pos), detected=int(pos.detected.sum()) if len(pos) else 0,
            median_delay_s=float(pos.delay_s.dropna().median()) if pos.delay_s.notna().any() else None,
            false_alert_frames_total=int(df.false_alert_frames.sum()), hard_negative_frames_saved=int(df.false_alert_frames.sum()),
            note="evaluated with the deployed pipeline, no retraining on this footage")
json.dump(summ, open(a.out + "_summary.json", "w"), indent=2); print(json.dumps(summ, indent=1))
