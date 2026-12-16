"""Compare PyTorch vs ONNX FP32 vs ONNX INT8: output fidelity and model latency.

    python scripts/export_onnx.py --quantize
    python scripts/compare_backends.py

Fidelity is measured on 40 augmented views of the bundled samples, generated
with a different random seed from the INT8 calibration set. This checks that
the exported/quantised graphs agree with the reference, *not* clinical accuracy.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import onnxruntime as ort  # noqa: E402

from app.backends import TorchBackend, op_norm  # noqa: E402
from app.preprocessing import prepare  # noqa: E402

MODELS = ROOT / "models"


def eval_inputs(n: int = 40, seed: int = 123) -> list[np.ndarray]:
    base = [prepare(p.read_bytes()).array[0, 0] for p in sorted((ROOT / "samples").glob("*"))]
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        m = cv2.getRotationMatrix2D((112, 112), rng.uniform(-12, 12), rng.uniform(0.88, 1.12))
        m[:, 2] += rng.uniform(-15, 15, 2)
        img = cv2.warpAffine(base[i % len(base)], m, (224, 224), borderMode=cv2.BORDER_REFLECT)
        img = np.clip(img * rng.uniform(0.8, 1.2) + rng.uniform(-80, 80), -1024, 1024)
        out.append(img[None, None].astype(np.float32))
    return out


def median_ms(fn, x, n: int = 15) -> float:
    fn(x)
    times = []
    for _ in range(n):
        t = time.perf_counter()
        fn(x)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def main() -> None:
    torch_b = TorchBackend("densenet121-res224-all", threads=2)
    th = np.load(MODELS / "head.npz")["op_threshs"].astype(np.float64)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sessions = {
        p.stem: ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        for p in sorted(MODELS.glob("*.onnx"))
    }
    X = eval_inputs()

    def onnx_scores(sess, x):
        logits, _ = sess.run(None, {"x": x})
        return op_norm(1 / (1 + np.exp(-logits[0].astype(np.float64))), th)

    ref = np.array([torch_b.classify(x)[0] for x in X])
    print(f"{'variant':24s} {'max|Δ|':>8s} {'top-1':>6s} {'top-3':>6s} {'flags':>6s} {'ms':>6s}")
    print(
        f"{'pytorch (reference)':24s} {'-':>8s} {'-':>6s} {'-':>6s} {'-':>6s} {median_ms(torch_b.classify, X[0]):6.0f}"
    )
    for name in ("classifier", "classifier.int8"):
        if name not in sessions:
            continue
        got = np.array([onnx_scores(sessions[name], x) for x in X])
        top1 = np.mean(ref.argmax(1) == got.argmax(1))
        top3 = np.mean(
            [len(set(np.argsort(-a)[:3]) & set(np.argsort(-b)[:3])) / 3 for a, b in zip(ref, got, strict=True)]
        )
        flags = np.mean((ref >= 0.5) == (got >= 0.5))
        ms = median_ms(lambda x, s=sessions[name]: s.run(None, {"x": x}), X[0])
        print(f"{name:24s} {np.abs(ref - got).max():8.4f} {top1:6.0%} {top3:6.0%} {flags:6.1%} {ms:6.0f}")

    print()
    print(f"autoencoder ms: pytorch {median_ms(torch_b.reconstruction, X[0]):.0f}", end="")
    for name in ("autoencoder", "autoencoder.int8"):
        if name in sessions:
            print(f" | {name} {median_ms(lambda x, s=sessions[name]: s.run(None, {'x': x}), X[0]):.0f}", end="")
    print()


if __name__ == "__main__":
    main()
