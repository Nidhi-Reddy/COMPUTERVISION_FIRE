"""E10: YOLO fire/smoke object detector (Ultralytics) on D-Fire, same split as the classifiers.
CPU run used for the report: yolo11n, imgsz 416, subset of train (see docs). On a GPU run the full set:
  python scripts/09_train_yolo.py --model yolo11s.pt --imgsz 640 --epochs 60 --device 0
"""
import argparse, json
from pathlib import Path
from ultralytics import YOLO
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="yolo11n.pt"); ap.add_argument("--imgsz", type=int, default=416)
ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--device", default="cpu"); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--data", default="data/yolo/data.yaml"); ap.add_argument("--name", default="dfire_yolo")
a = ap.parse_args()
m = YOLO(a.model)
m.train(data=str(Path(a.data).resolve()), imgsz=a.imgsz, epochs=a.epochs, device=a.device, batch=a.batch, workers=3,
        project=str(Path("runs").resolve()), name=a.name, exist_ok=True, patience=50, plots=True, seed=0, deterministic=True,
        hsv_v=0.5, degrees=0, mosaic=1.0, close_mosaic=2)
best = YOLO(str(Path("runs") / a.name / "weights" / "best.pt"))
r = best.val(data=str(Path(a.data).resolve()), split="test", imgsz=a.imgsz, device=a.device, project=str(Path("runs").resolve()), name=a.name + "_test", exist_ok=True)
out = dict(model=a.model, imgsz=a.imgsz, epochs=a.epochs, test_mAP50=float(r.box.map50), test_mAP50_95=float(r.box.map),
           precision=float(r.box.mp), recall=float(r.box.mr),
           per_class={n: dict(AP50=float(r.box.ap50[i]), AP50_95=float(r.box.ap[i])) for i, n in r.names.items()},
           speed_ms=r.speed)
import shutil; Path("models").mkdir(exist_ok=True); shutil.copy(Path("runs") / a.name / "weights" / "best.pt", "models/yolo_fire_smoke.pt")
json.dump(out, open("results/yolo_detection.json", "w"), indent=2); print(json.dumps(out, indent=1))
