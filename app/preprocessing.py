"""Image decoding and normalisation for chest radiographs (NumPy + OpenCV only).

Accepts PNG / JPEG (8- or 16-bit) and DICOM, and produces exactly the input
layout the models were trained on (torchxrayvision conventions):
    1 x 1 x 224 x 224, float32, pixel range [-1024, 1024], centre-cropped.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

MODEL_RES = 224
MIN_SIDE = 64
MAX_PIXELS = 40_000_000  # guards against decompression bombs


class InvalidImageError(ValueError):
    """Raised when an upload cannot be decoded as a usable image."""


@dataclass
class PreparedImage:
    array: np.ndarray  # 1x1x224x224 float32 model input
    display: np.ndarray  # 224x224 uint8, what the model "sees" (for overlays)
    source_format: str  # "png", "jpeg", "dicom", ...
    original_size: tuple[int, int]  # (width, height)
    colorfulness: float  # mean |channel - grey|; radiographs are ~0


def _is_dicom(data: bytes) -> bool:
    return len(data) > 132 and data[128:132] == b"DICM"


def _decode_dicom(data: bytes) -> tuple[np.ndarray, float]:
    try:
        import pydicom
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise InvalidImageError("DICOM support requires the 'pydicom' package") from exc
    try:
        ds = pydicom.dcmread(io.BytesIO(data))
        arr = ds.pixel_array.astype(np.float32)
    except Exception as exc:
        raise InvalidImageError(f"Could not read DICOM pixel data: {exc}") from exc
    # Apply rescale slope/intercept, then invert MONOCHROME1 so bone is bright like the training data.
    arr = arr * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() - arr
    arr -= arr.min()
    return arr, float(arr.max()) or 1.0


def _decode_raster(data: bytes) -> tuple[np.ndarray, float, str, float]:
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("File is not a readable PNG/JPEG/DICOM image") from exc

    fmt = (img.format or "unknown").lower()
    colorfulness = 0.0
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(img, dtype=np.float32)
        maxval = 65535.0 if arr.max() > 255 else 255.0
    else:
        if img.mode not in ("L", "1"):
            rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
            colorfulness = float(np.abs(rgb - rgb.mean(axis=2, keepdims=True)).mean())
        arr = np.asarray(img.convert("L"), dtype=np.float32)
        maxval = 255.0
    return arr, maxval, fmt, colorfulness


def decode(data: bytes) -> tuple[np.ndarray, float, str, float]:
    """Return a 2-D float array, its max possible value, the source format and colourfulness."""
    if not data:
        raise InvalidImageError("Empty file")
    if _is_dicom(data):
        arr, maxval = _decode_dicom(data)
        fmt, colorfulness = "dicom", 0.0
    else:
        arr, maxval, fmt, colorfulness = _decode_raster(data)
    if arr.ndim != 2:
        raise InvalidImageError("Expected a single-channel radiograph")
    h, w = arr.shape
    if min(h, w) < MIN_SIDE:
        raise InvalidImageError(f"Image too small ({w}x{h}); need at least {MIN_SIDE}px per side")
    return arr, maxval, fmt, colorfulness


def normalise(arr: np.ndarray, maxval: float) -> np.ndarray:
    """Scale [0, maxval] to [-1024, 1024] (torchxrayvision's convention)."""
    return (2.0 * (arr.astype(np.float32) / maxval) - 1.0) * 1024.0


def centre_crop(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape
    s = min(h, w)
    top, left = h // 2 - s // 2, w // 2 - s // 2  # same integer maths as torchxrayvision's XRayCenterCrop
    return arr[top : top + s, left : left + s]


def prepare(data: bytes) -> PreparedImage:
    arr, maxval, fmt, colorfulness = decode(data)
    h, w = arr.shape
    img = centre_crop(normalise(arr, maxval))
    img = cv2.resize(img, (MODEL_RES, MODEL_RES), interpolation=cv2.INTER_AREA).astype(np.float32)
    display = ((img + 1024.0) / 2048.0 * 255.0).clip(0, 255).astype(np.uint8)
    return PreparedImage(
        array=img[None, None], display=display, source_format=fmt, original_size=(w, h), colorfulness=colorfulness
    )
