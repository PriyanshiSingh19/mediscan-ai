"""Heat-map rendering. Grad-CAM itself (Selvaraju et al., 2017) lives in backends.py.

Notes on the method for the torchxrayvision DenseNet:

Why a custom implementation instead of forward hooks: the library's
`features2` applies an *in-place* ReLU to the last feature map, which would
overwrite the activations a hook captured. Re-running the head ourselves
(features -> ReLU -> GAP -> classifier) keeps the graph clean and lets one
backbone pass serve several target classes (backward with retain_graph).

Because the head is ReLU -> global-average-pool -> linear, Grad-CAM here is
very close to the original CAM (Zhou et al., 2016): the gradient of a logit
w.r.t. the feature map is the class's linear weight divided by h*w, masked
by where the ReLU is active. Using the gradient formulation keeps the code valid if the
head is ever changed.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np

OVERLAY_SIZE = 448


def overlay_png_b64(gray: np.ndarray, cam: np.ndarray, max_alpha: float = 0.6) -> str:
    """Blend a heat map over the grayscale image; return a base64 PNG.

    Opacity ramps with activation strength, so weak activations fade out and
    the anatomy underneath stays readable.
    """
    size = (OVERLAY_SIZE, OVERLAY_SIZE)
    gray = cv2.resize(gray, size, interpolation=cv2.INTER_CUBIC)
    cam = cv2.resize(cam.astype(np.float32), size, interpolation=cv2.INTER_CUBIC).clip(0, 1)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    alpha = (np.clip((cam - 0.2) / 0.8, 0, 1) * max_alpha)[..., None]
    blended = (base * (1 - alpha) + heat * alpha).astype(np.uint8)
    return encode_png_b64(blended)


def encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:  # pragma: no cover
        raise RuntimeError("PNG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")
