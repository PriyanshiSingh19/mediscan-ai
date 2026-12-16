"""Runtime configuration, read once from environment variables.

Every knob has a safe default so `uvicorn app.main:app` works with no setup.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(f"MEDISCAN_{name}", default)


@dataclass(frozen=True)
class Settings:
    # Model. backend: "onnx" (torch-free serving), "torch", or "auto" (onnx if exported models exist)
    backend: str = field(default_factory=lambda: _env("BACKEND", "auto"))
    model_dir: Path = field(default_factory=lambda: Path(_env("MODEL_DIR", str(ROOT / "models"))))
    classifier_weights: str = field(default_factory=lambda: _env("WEIGHTS", "densenet121-res224-all"))
    # Mean absolute reconstruction error above which an upload is rejected as
    # "not a chest X-ray". Calibrated on sample X-rays (~42-54) vs natural
    # photos / noise (87+). See INTERVIEW_NOTES.md.
    ood_threshold: float = field(default_factory=lambda: float(_env("OOD_THRESHOLD", "75")))
    # Second, independent guard: radiographs are greyscale. Colour photos are rejected before the
    # autoencoder, which (like all reconstruction-based detectors) under-scores smooth, simple images.
    max_colorfulness: float = field(default_factory=lambda: float(_env("MAX_COLORFULNESS", "8")))
    enable_ood_check: bool = field(default_factory=lambda: _env("OOD_CHECK", "1") == "1")
    gradcam_top_k: int = field(default_factory=lambda: int(_env("GRADCAM_TOP_K", "3")))
    torch_threads: int = field(default_factory=lambda: int(_env("TORCH_THREADS", "0")))  # 0 = torch default

    # Service limits
    max_upload_bytes: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_MB", "15")) * 1024 * 1024)
    max_concurrent_inferences: int = field(default_factory=lambda: int(_env("MAX_CONCURRENCY", "2")))
    result_cache_size: int = field(default_factory=lambda: int(_env("CACHE_SIZE", "64")))

    # Storage
    db_path: Path = field(default_factory=lambda: Path(_env("DB_PATH", str(ROOT / "data" / "mediscan.db"))))
    frontend_dir: Path = ROOT / "frontend"
    samples_dir: Path = ROOT / "samples"


settings = Settings()
