"""Upgrade 8: edge deployment. Exports the two deployed backbones (ConvNeXt-T, DINOv2 ViT-S/14) to ONNX, makes INT8
versions with ONNX Runtime dynamic quantisation (weights INT8, activations quantised at run time), and measures on THIS
machine: latency per image (batch 1, 5 crops = one tiled frame) and accuracy on a fixed D-Fire test subset with the
deployed concat probe. Results: results/edge_benchmark.json / .csv. On a Jetson, rebuild the INT8 engine with TensorRT
(trtexec --onnx=... --int8) and re-run --bench_only there.
  python scripts/26_export_edge.py --n_test 1000
"""
import sys, json, time, argparse, pickle
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from firevision.models import make_backbone, to_tensor
from firevision.metrics import evaluate
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

ap = argparse.ArgumentParser(); ap.add_argument("--n_test", type=int, default=1000); ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args(); torch.set_num_threads(a.threads)
E = Path("models/edge"); E.mkdir(parents=True, exist_ok=True); BB = ["convnext_tiny", "dinov2_vits14"]
for b in BB:
    f32 = E / f"{b}_fp32.onnx"
    if not f32.exists():
        m = make_backbone(b).eval()
        torch.onnx.export(m, torch.randn(1, 3, 224, 224), str(f32), input_names=["x"], output_names=["f"],
                          dynamic_axes={"x": {0: "n"}, "f": {0: "n"}}, opset_version=17, dynamo=False)
    i8 = E / f"{b}_int8.onnx"
    if not i8.exists():
        quantize_dynamic(str(f32), str(i8), weight_type=QuantType.QInt8)
so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
sess = {(b, v): ort.InferenceSession(str(E / f"{b}_{v}.onnx"), so, providers=["CPUExecutionProvider"]) for b in BB for v in ("fp32", "int8")}
torch_m = {b: make_backbone(b).eval() for b in BB}

X = np.load("data/cache/test_224.npy", mmap_mode="r"); Y = pd.read_csv("data/cache/test.csv")[["fire", "smoke"]].values
idx = np.sort(np.random.default_rng(11).permutation(len(X))[:a.n_test])
probe = pickle.load(open("models/probe_concat.pkl", "rb")); th = np.array(json.load(open("models/deploy.json"))["thresholds"])


def feats(kind, xb):
    if kind == "torch":
        with torch.inference_mode(): return np.hstack([torch_m[b](xb).numpy() for b in BB])
    return np.hstack([sess[(b, kind)].run(None, {"x": xb.numpy()})[0] for b in BB])


rows, P = [], {}
for kind in ("torch", "fp32", "int8"):
    F = np.vstack([feats(kind, to_tensor(np.asarray(X[idx[i:i + 32]]))) for i in range(0, len(idx), 32)])
    P[kind] = np.stack([m.predict_proba(F)[:, 1] for m in probe["models"]], 1)
    x5 = to_tensor(np.asarray(X[idx[:5]]))                     # one tiled frame = 5 crops
    feats(kind, x5); t = []
    for _ in range(10):
        t0 = time.perf_counter(); feats(kind, x5); t.append(time.perf_counter() - t0)
    x1 = to_tensor(np.asarray(X[idx[:1]])); feats(kind, x1); t1 = []
    for _ in range(20):
        t0 = time.perf_counter(); feats(kind, x1); t1.append(time.perf_counter() - t0)
    size = sum((E / f"{b}_{kind}.onnx").stat().st_size for b in BB) / 1e6 if kind != "torch" else None
    ev = evaluate(Y[idx], P[kind], th)
    rows.append(dict(runtime={"torch": "PyTorch FP32", "fp32": "ONNX Runtime FP32", "int8": "ONNX Runtime INT8 (dynamic)"}[kind],
                     model_MB=size, ms_per_image=1000 * float(np.median(t1)), ms_per_tiled_frame=1000 * float(np.median(t)),
                     mAP=ev["mAP"], false_alarm_rate=ev["false_alarm_rate"], miss_rate=ev["miss_rate"],
                     max_abs_prob_diff_vs_torch=float(np.abs(P[kind] - P["torch"]).max())))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv("results/edge_benchmark.csv", index=False)
json.dump(dict(n_test=len(idx), seed=11, threads=a.threads, cpu="build machine CPU (4 cores)", rows=rows), open("results/edge_benchmark.json", "w"), indent=2)
print(df.round(4).to_string(index=False))
