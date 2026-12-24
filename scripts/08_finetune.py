"""E9: end-to-end fine-tuning of the selected backbone (multi-label fire/smoke head).
Augmentation: horizontal flip, random resized crop, colour jitter and (optionally) the weather
corruptions from firevision.weather. Best epoch chosen on VAL mAP; TEST evaluated once at the end.
GPU recommended (use --device cuda --amp); on CPU use --max_train to bound time.
--backbone accepts a fused pair, e.g. convnext_tiny+dinov2_vits14 (end-to-end version of the deployed ensemble).
--smoke_test runs 2 training batches and scores 64 val/test images, to check the pipeline before a long GPU run.
--deploy writes models/deploy_finetuned.json so the app can use the fine-tuned model (set FIREVISION_DEPLOY to it).
"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from firevision.models import build_classifier, to_tensor
from firevision.weather import random_weather
from firevision.metrics import best_thresholds, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default="efficientnet_b0"); ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--max_train", type=int, default=0); ap.add_argument("--weather_p", type=float, default=0.3)
ap.add_argument("--device", default="cpu"); ap.add_argument("--tag", default="")
ap.add_argument("--amp", action="store_true"); ap.add_argument("--smoke_test", action="store_true")
ap.add_argument("--deploy", action="store_true"); ap.add_argument("--hard_neg_weight", type=float, default=1.0,
                help="loss weight for training images listed in results/hard_negatives_train.csv (see scripts/24)")
a = ap.parse_args(); torch.manual_seed(0); torch.set_num_threads(4)
C = Path("data/cache"); R = Path("results"); M = Path("models"); M.mkdir(exist_ok=True)
X = {s: np.load(C / f"{s}_224.npy", mmap_mode="r") for s in ["train", "val", "test"]}
Y = {s: pd.read_csv(C / f"{s}.csv")[["fire", "smoke"]].values.astype(np.float32) for s in X}
tr_idx = np.arange(len(X["train"]))
if a.max_train: tr_idx = np.random.default_rng(0).permutation(len(tr_idx))[:a.max_train]
if a.smoke_test:
    tr_idx = tr_idx[:2 * a.bs]; X = {k: (v if k == "train" else v[:64]) for k, v in X.items()}; Y = {k: (v if k == "train" else v[:64]) for k, v in Y.items()}
    a.epochs = 1
W = np.ones(len(X["train"]), np.float32)
hn = Path("results/hard_negatives_train.csv")
if a.hard_neg_weight != 1.0 and hn.exists():
    W[pd.read_csv(hn).idx.values] = a.hard_neg_weight; print(f"hard negatives up-weighted x{a.hard_neg_weight}: {len(pd.read_csv(hn))}")
rng = np.random.default_rng(0)


def augment(im):
    if rng.random() < 0.5: im = im[:, ::-1]
    s = rng.uniform(0.7, 1.0); h = int(224 * s); y0, x0 = rng.integers(0, 225 - h, 2)
    im = cv2.resize(np.ascontiguousarray(im[y0:y0 + h, x0:x0 + h]), (224, 224))
    im = np.clip(im.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
    return random_weather(im, rng, p=a.weather_p) if a.weather_p > 0 else im


def predict(m, Xs):
    m.eval(); out = []
    with torch.inference_mode():
        for i in range(0, len(Xs), 64):
            with torch.autocast(device_type=a.device.split(":")[0], enabled=a.amp):
                out.append(torch.sigmoid(m(to_tensor(np.asarray(Xs[i:i + 64])).to(a.device)).float()).cpu().numpy())
    return np.concatenate(out)


m = build_classifier(a.backbone).to(a.device)
scaler = torch.amp.GradScaler(enabled=a.amp)
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.05)
steps = max(1, a.epochs * (len(tr_idx) // a.bs)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
best, log = -1, []
name = f"finetuned_{a.backbone.replace('+', '_')}{a.tag}" + ("_SMOKETEST" if a.smoke_test else "")
for ep in range(a.epochs):
    m.train(); perm = rng.permutation(tr_idx); t0 = time.time()
    for i in range(0, len(perm) - a.bs + 1, a.bs):
        b = np.sort(perm[i:i + a.bs])
        xb = to_tensor(np.stack([augment(im) for im in X["train"][b]])).to(a.device)
        with torch.autocast(device_type=a.device.split(":")[0], enabled=a.amp):
            lo = nn.functional.binary_cross_entropy_with_logits(m(xb).float(), torch.from_numpy(Y["train"][b]).to(a.device), reduction="none")
        loss = (lo.mean(1) * torch.from_numpy(W[b]).to(a.device)).mean()
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        if (i // a.bs) % 50 == 0: print(f"ep{ep} it{i // a.bs} loss {loss.item():.4f} {(i + a.bs) / (time.time() - t0):.1f} img/s", flush=True)
    pv = predict(m, X["val"]); vm = evaluate(Y["val"], pv, best_thresholds(Y["val"], pv))["mAP"]
    log.append(dict(epoch=ep, val_mAP=vm, minutes=(time.time() - t0) / 60)); print(log[-1], flush=True)
    if vm > best:
        best = vm; torch.save(m.state_dict(), M / f"{name}.pt")
m.load_state_dict(torch.load(M / f"{name}.pt")); pv = predict(m, X["val"]); pt = predict(m, X["test"])
th = best_thresholds(Y["val"], pv)
np.save(R / f"{name}_val_probs.npy", pv); np.save(R / f"{name}_test_probs.npy", pt)
res = dict(smoke_test=a.smoke_test, model=name, train_images=len(tr_idx), epochs=a.epochs, weather_p=a.weather_p, thresholds=th.tolist(), log=log, test=evaluate(Y["test"], pt, th))
json.dump(res, open(R / f"{name}.json", "w"), indent=2, default=float); print(json.dumps(res["test"], indent=1, default=float))

if a.deploy and not a.smoke_test:
    d = json.load(open(M / "deploy.json"))
    d["members"] = [dict(name=name, type="finetuned", backbone=a.backbone, weights=f"models/{name}.pt")]
    d["thresholds"] = th.tolist(); d["ensemble"] = name
    json.dump(d, open(M / "deploy_finetuned.json", "w"), indent=2); print("wrote models/deploy_finetuned.json")
