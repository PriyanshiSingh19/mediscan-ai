"""Pydantic response models — these also generate the OpenAPI docs at /docs."""

from __future__ import annotations

from pydantic import BaseModel, Field


class FindingOut(BaseModel):
    pathology: str
    score: float = Field(description="Calibrated score; 0.5 is the model's operating point")
    flagged: bool
    heatmap_png: str | None = Field(None, description="Base64 PNG Grad-CAM overlay (top findings only)")


class AnalysisOut(BaseModel):
    scan_id: str
    sha256: str
    priority: str = Field(description="HIGH | MEDIUM | LOW worklist priority")
    reason: str
    findings: list[FindingOut]
    ood_score: float | None = Field(None, description="Autoencoder reconstruction error (lower = more X-ray-like)")
    image_png: str = Field(description="Base64 PNG of the pre-processed image the model saw")
    source_format: str
    original_size: tuple[int, int]
    timings_ms: dict[str, float]
    cached: bool
    disclaimer: str = "Research prototype. Not a medical device; not for clinical diagnosis."


class ScanOut(BaseModel):
    id: str
    created_at: str
    filename: str | None
    sha256: str
    priority: str
    reason: str
    top_finding: str | None
    top_score: float | None
    flagged: list[str]
    scores: dict[str, float]
    ood_score: float | None
    latency_ms: float


class ScanPage(BaseModel):
    items: list[ScanOut]
    total: int
    limit: int
    offset: int


class ErrorOut(BaseModel):
    error: str
    detail: str
    request_id: str | None = None
