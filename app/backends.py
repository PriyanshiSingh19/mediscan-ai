"""Inference backends.

`OnnxBackend` (default for serving) needs only onnxruntime + NumPy: no
PyTorch in the production image. `TorchBackend` runs the original
torchxrayvision models and is used for exporting and parity tests.

Both expose the same three operations:
    classify(x)          -> calibrated scores [18], last feature map [1024, 7, 7]
    reconstruction(x)    -> autoencoder reconstruction error (OOD score)
    cams(features, idx)  -> {idx: 224x224 Grad-CAM map in [0, 1]}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

MODEL_RES = 224


class Backend(Protocol):
    name: str
    pathologies: list[str]

    def classify(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...
    def reconstruction(self, x: np.ndarray) -> float: ...
    def cams(self, features: np.ndarray, indices: list[int]) -> dict[int, np.ndarray]: ...


def op_norm(probs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Map each pathology's operating threshold to 0.5 (piecewise linear), as torchxrayvision does."""
    out = np.full_like(probs, 0.5)
    valid = ~np.isnan(thresholds)
    below = valid & (probs < thresholds)
    above = valid & ~(probs < thresholds)
    out[below] = probs[below] / (thresholds[below] * 2)
    out[above] = 1.0 - (1.0 - probs[above]) / ((1 - thresholds[above]) * 2)
    return out


def gradcam_from_features(features: np.ndarray, weight: np.ndarray, indices: list[int]) -> dict[int, np.ndarray]:
    """Grad-CAM without autograd.

    The head is logit_c = W_c · GAP(ReLU(F)) + b_c, so analytically
        dlogit_c / dF_k(i,j) = W_ck / (h*w) * [F_k(i,j) > 0]
    Grad-CAM's channel weight is the spatial mean of that gradient, and the
    map is ReLU(sum_k alpha_k F_k), upsampled to the input size.
    """
    c, h, w = features.shape
    active = (features > 0).reshape(c, -1).mean(axis=1)  # fraction of ReLU-active positions per channel
    maps = {}
    for idx in indices:
        alpha = weight[idx] / (h * w) * active  # GAP of the analytic gradient
        cam = np.maximum((alpha[:, None, None] * features).sum(axis=0), 0)
        cam = cv2.resize(cam.astype(np.float32), (MODEL_RES, MODEL_RES), interpolation=cv2.INTER_LINEAR)
        peak = cam.max()
        maps[idx] = cam / peak if peak > 0 else cam
    return maps


class OnnxBackend:
    name = "onnx"

    def __init__(self, model_dir: Path, threads: int = 0):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = threads
        providers = ["CPUExecutionProvider"]
        self._clf = ort.InferenceSession(str(model_dir / "classifier.onnx"), so, providers=providers)
        self._ae = ort.InferenceSession(str(model_dir / "autoencoder.onnx"), so, providers=providers)
        head = np.load(model_dir / "head.npz")
        self._weight, self._thresholds = head["weight"], head["op_threshs"]
        meta = json.loads((model_dir / "model.json").read_text())
        self.pathologies, self.weights_name = meta["pathologies"], meta["weights"]

    def classify(self, x):
        logits, feats = self._clf.run(None, {"x": x})
        probs = 1.0 / (1.0 + np.exp(-logits[0].astype(np.float64)))
        return op_norm(probs, self._thresholds.astype(np.float64)), feats[0]

    def reconstruction(self, x):
        return float(self._ae.run(None, {"x": x})[0][0])

    def cams(self, features, indices):
        return gradcam_from_features(features, self._weight, indices)


class TorchBackend:
    name = "torch"

    def __init__(self, weights: str, threads: int = 0):
        import torch
        import torchxrayvision as xrv

        if threads:
            torch.set_num_threads(threads)
        self._torch = torch
        self.model = xrv.models.DenseNet(weights=weights).eval()
        self.autoencoder = xrv.autoencoders.ResNetAE(weights="101-elastic").eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.pathologies = list(self.model.pathologies)
        self.weights_name = weights

    def classify(self, x):
        """One backbone pass, same graph as the ONNX export (features -> ReLU -> GAP -> linear)."""
        import torch.nn.functional as F

        torch = self._torch
        with torch.no_grad():
            feats = self.model.features(torch.from_numpy(x))
            logits = self.model.classifier(F.adaptive_avg_pool2d(F.relu(feats), 1).flatten(1))
        probs = torch.sigmoid(logits)[0].numpy().astype(np.float64)
        thresholds = self.model.op_threshs.numpy().astype(np.float64)
        return op_norm(probs, thresholds), feats[0].numpy()

    def reconstruction(self, x):
        torch = self._torch
        t = torch.from_numpy(x)
        with torch.no_grad():
            return float((self.autoencoder(t)["out"] - t).abs().mean())

    def cams(self, features, indices):
        """Autograd Grad-CAM (the reference implementation the NumPy version is tested against)."""
        import torch.nn.functional as F

        torch = self._torch
        feats = torch.from_numpy(features[None]).requires_grad_(True)
        maps = {}
        with torch.enable_grad():
            logits = self.model.classifier(F.adaptive_avg_pool2d(F.relu(feats), 1).flatten(1))
            for n, idx in enumerate(indices):
                if feats.grad is not None:
                    feats.grad.zero_()
                logits[0, idx].backward(retain_graph=n < len(indices) - 1)
                weights = feats.grad[0].mean(dim=(1, 2))
                cam = F.relu((weights[:, None, None] * feats[0]).sum(0)).detach().numpy()
                cam = cv2.resize(cam.astype(np.float32), (MODEL_RES, MODEL_RES), interpolation=cv2.INTER_LINEAR)
                peak = cam.max()
                maps[idx] = cam / peak if peak > 0 else cam
        return maps


def make_backend(kind: str, model_dir: Path, weights: str, threads: int = 0) -> Backend:
    if kind == "auto":
        kind = "onnx" if (model_dir / "classifier.onnx").exists() else "torch"
    if kind == "onnx":
        return OnnxBackend(model_dir, threads)
    if kind == "torch":
        return TorchBackend(weights, threads)
    raise ValueError(f"Unknown backend {kind!r}")
