"""Model service: runs the full analysis pipeline on top of an inference backend.

Pipeline for one upload
    decode + normalise  ->  colour guard  ->  autoencoder OOD guard
    ->  18-pathology classifier  ->  triage rules  ->  Grad-CAM for top findings
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import cv2

from .backends import Backend, make_backend
from .config import Settings
from .gradcam import OVERLAY_SIZE, encode_png_b64, overlay_png_b64
from .preprocessing import prepare
from .triage import FLAG_THRESHOLD, triage

log = logging.getLogger("mediscan.analyzer")


class NotAChestXRayError(ValueError):
    def __init__(self, reason: str, score: float | None = None):
        super().__init__(f"This image does not look like a chest X-ray ({reason}).")
        self.reason = reason
        self.score = score


@dataclass
class Finding:
    pathology: str
    score: float  # calibrated: 0.5 == model's operating point
    flagged: bool
    heatmap_png: str | None = None


@dataclass
class Analysis:
    sha256: str
    priority: str
    reason: str
    findings: list[Finding]
    ood_score: float | None
    image_png: str
    source_format: str
    original_size: tuple[int, int]
    timings_ms: dict[str, float] = field(default_factory=dict)
    cached: bool = False


class _LRU(OrderedDict):
    """O(1) LRU: move_to_end on hit, popitem(last=False) to evict."""

    def __init__(self, capacity: int):
        super().__init__()
        self.capacity = capacity

    def get_item(self, key):
        if key not in self:
            return None
        self.move_to_end(key)
        return self[key]

    def put(self, key, value):
        self[key] = value
        self.move_to_end(key)
        while len(self) > self.capacity:
            self.popitem(last=False)


class XRayAnalyzer:
    def __init__(self, settings: Settings, backend: Backend | None = None):
        self.settings = settings
        t0 = time.perf_counter()
        self.backend = backend or make_backend(
            settings.backend, settings.model_dir, settings.classifier_weights, settings.torch_threads
        )
        self.pathologies = [p for p in self.backend.pathologies if p]
        self._cache = _LRU(settings.result_cache_size)
        self._cache_lock = threading.Lock()
        self.load_seconds = time.perf_counter() - t0
        log.info("models loaded in %.2fs (backend=%s)", self.load_seconds, self.backend.name)

    def model_card(self) -> dict:
        return {
            "classifier": f"DenseNet-121 ({self.backend.weights_name})",
            "backend": self.backend.name,
            "source": "torchxrayvision (Cohen et al., MIDL 2022)",
            "input": "1x224x224 grayscale, normalised to [-1024, 1024]",
            "pathologies": self.pathologies,
            "flag_threshold": FLAG_THRESHOLD,
            "ood_check": self.settings.enable_ood_check,
            "ood_threshold": self.settings.ood_threshold,
            "max_colorfulness": self.settings.max_colorfulness,
            "load_seconds": round(self.load_seconds, 2),
        }

    def analyze(self, data: bytes) -> Analysis:
        digest = hashlib.sha256(data).hexdigest()
        with self._cache_lock:
            hit = self._cache.get_item(digest)
        if hit is not None:
            return Analysis(**{**hit.__dict__, "cached": True})

        timings: dict[str, float] = {}
        t = time.perf_counter()
        img = prepare(data)
        timings["preprocess"] = (time.perf_counter() - t) * 1000

        if img.colorfulness > self.settings.max_colorfulness:
            raise NotAChestXRayError("it is a colour image; radiographs are greyscale", img.colorfulness)

        ood = None
        if self.settings.enable_ood_check:
            t = time.perf_counter()
            ood = self.backend.reconstruction(img.array)
            timings["ood_check"] = (time.perf_counter() - t) * 1000
            if ood > self.settings.ood_threshold:
                raise NotAChestXRayError(f"reconstruction error {ood:.1f} > {self.settings.ood_threshold:.0f}", ood)

        t = time.perf_counter()
        out, feats = self.backend.classify(img.array)
        timings["inference"] = (time.perf_counter() - t) * 1000

        scores = {p: float(s) for p, s in zip(self.backend.pathologies, out, strict=True) if p and s == s}
        decision = triage(scores)

        ranked = sorted(scores, key=lambda p: -scores[p])
        # Explain every flagged finding (capped at top-k); if none is flagged, still explain the top one.
        explain = [p for p in ranked if scores[p] >= FLAG_THRESHOLD][: self.settings.gradcam_top_k] or ranked[:1]
        t = time.perf_counter()
        idx = {p: self.backend.pathologies.index(p) for p in explain}
        cams = self.backend.cams(feats, list(idx.values()))
        heatmaps = {p: overlay_png_b64(img.display, cams[i]) for p, i in idx.items()}
        timings["gradcam"] = (time.perf_counter() - t) * 1000
        timings["total"] = sum(timings.values())

        result = Analysis(
            sha256=digest,
            priority=decision.priority.value,
            reason=decision.reason,
            findings=[Finding(p, round(scores[p], 4), scores[p] >= FLAG_THRESHOLD, heatmaps.get(p)) for p in ranked],
            ood_score=None if ood is None else round(ood, 2),
            image_png=encode_png_b64(
                cv2.resize(img.display, (OVERLAY_SIZE, OVERLAY_SIZE), interpolation=cv2.INTER_CUBIC)
            ),
            source_format=img.source_format,
            original_size=img.original_size,
            timings_ms={k: round(v, 1) for k, v in timings.items()},
        )
        with self._cache_lock:
            self._cache.put(digest, result)
        return result
