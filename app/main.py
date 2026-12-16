"""MediScan AI — FastAPI application.

Run locally:  uvicorn app.main:app --reload
API docs:     http://localhost:8000/docs
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from .analyzer import NotAChestXRayError, XRayAnalyzer
from .config import Settings
from .config import settings as default_settings
from .db import ScanStore
from .preprocessing import InvalidImageError
from .schemas import AnalysisOut, ErrorOut, ScanOut, ScanPage


# ------------------------------------------------------------------ logging
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "extra_fields", {}))
        return json.dumps(payload)


_handler = logging.StreamHandler()
_handler.setFormatter(JsonFormatter())
logging.basicConfig(level=logging.INFO, handlers=[_handler], force=True)
log = logging.getLogger("mediscan.api")

# ------------------------------------------------------------------ metrics
REQUESTS = Counter("mediscan_http_requests_total", "HTTP requests", ["method", "route", "status"])
ANALYSES = Counter("mediscan_analyses_total", "Completed analyses", ["priority"])
REJECTIONS = Counter("mediscan_rejections_total", "Rejected uploads", ["reason"])
LATENCY = Histogram(
    "mediscan_analysis_seconds",
    "End-to-end analysis latency",
    buckets=(0.25, 0.5, 1, 1.5, 2, 3, 5, 8, 13),
)

ALLOWED_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "application/dicom",
    "application/octet-stream",  # browsers often send this for .dcm
}


def create_app(cfg: Settings = default_settings) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.analyzer = await run_in_threadpool(XRayAnalyzer, cfg)
        app.state.store = ScanStore(cfg.db_path)
        app.state.gate = asyncio.Semaphore(cfg.max_concurrent_inferences)
        log.info("ready")
        yield
        app.state.store.close()

    app = FastAPI(
        title="MediScan AI",
        version="2.0.0",
        description="Chest X-ray triage with explainable deep learning (DenseNet-121 + Grad-CAM).",
        lifespan=lifespan,
        responses={400: {"model": ErrorOut}, 413: {"model": ErrorOut}, 422: {"model": ErrorOut}},
    )

    # -------------------------------------------------------------- middleware
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.request_id = rid
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - start) * 1000
        route = request.scope.get("route")
        route_path = getattr(route, "path", "unmatched")
        REQUESTS.labels(request.method, route_path, response.status_code).inc()
        response.headers["x-request-id"] = rid
        response.headers["x-content-type-options"] = "nosniff"
        response.headers["referrer-policy"] = "no-referrer"
        if route_path.startswith("/api"):
            log.info(
                "request",
                extra={
                    "extra_fields": {
                        "request_id": rid,
                        "method": request.method,
                        "path": route_path,
                        "status": response.status_code,
                        "ms": round(elapsed, 1),
                    }
                },
            )
        return response

    def error(request: Request, status: int, code: str, detail: str) -> JSONResponse:
        return JSONResponse(
            status_code=status,
            content={"error": code, "detail": detail, "request_id": getattr(request.state, "request_id", None)},
        )

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return error(request, exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        rid = getattr(request.state, "request_id", None)
        log.exception("unhandled error", extra={"extra_fields": {"request_id": rid}})
        return error(request, 500, "internal_error", "Something went wrong; the error has been logged.")

    # -------------------------------------------------------------- routes
    @app.post("/api/v1/analyze", response_model=AnalysisOut, tags=["analysis"])
    async def analyze(request: Request, file: UploadFile = File(..., description="PNG, JPEG or DICOM chest X-ray")):
        if file.content_type and file.content_type.lower() not in ALLOWED_TYPES:
            REJECTIONS.labels("content_type").inc()
            return error(request, 415, "unsupported_media_type", f"Unsupported content type {file.content_type}")

        # Read at most limit+1 bytes so an oversized upload never sits fully in memory.
        data = await file.read(cfg.max_upload_bytes + 1)
        if len(data) > cfg.max_upload_bytes:
            REJECTIONS.labels("too_large").inc()
            return error(request, 413, "file_too_large", f"Max upload size is {cfg.max_upload_bytes // 2**20} MB")

        analyzer: XRayAnalyzer = request.app.state.analyzer
        start = time.perf_counter()
        try:
            # CPU-bound inference runs in a worker thread so the event loop keeps
            # serving other requests; the semaphore bounds memory/CPU pressure.
            async with request.app.state.gate:
                result = await run_in_threadpool(analyzer.analyze, data)
        except InvalidImageError as exc:
            REJECTIONS.labels("invalid_image").inc()
            return error(request, 400, "invalid_image", str(exc))
        except NotAChestXRayError as exc:
            REJECTIONS.labels("not_chest_xray").inc()
            return error(request, 422, "not_a_chest_xray", str(exc))
        LATENCY.observe(time.perf_counter() - start)
        ANALYSES.labels(result.priority).inc()

        row = request.app.state.store.add(filename=file.filename, analysis=result)
        return AnalysisOut(
            scan_id=row["id"],
            sha256=result.sha256,
            priority=result.priority,
            reason=result.reason,
            findings=[f.__dict__ for f in result.findings],
            ood_score=result.ood_score,
            image_png=result.image_png,
            source_format=result.source_format,
            original_size=result.original_size,
            timings_ms=result.timings_ms,
            cached=result.cached,
        )

    @app.get("/api/v1/scans", response_model=ScanPage, tags=["history"])
    async def list_scans(
        request: Request,
        limit: int = Query(20, ge=1, le=100),
        offset: int = Query(0, ge=0),
        priority: str | None = Query(None, pattern="^(HIGH|MEDIUM|LOW)$"),
    ):
        items, total = request.app.state.store.list(limit, offset, priority)
        return ScanPage(items=items, total=total, limit=limit, offset=offset)

    @app.get("/api/v1/scans/{scan_id}", response_model=ScanOut, tags=["history"])
    async def get_scan(request: Request, scan_id: str):
        row = request.app.state.store.get(scan_id)
        if not row:
            raise HTTPException(404, "Scan not found")
        return row

    @app.delete("/api/v1/scans/{scan_id}", status_code=204, tags=["history"])
    async def delete_scan(request: Request, scan_id: str):
        if not request.app.state.store.delete(scan_id):
            raise HTTPException(404, "Scan not found")
        return Response(status_code=204)

    @app.get("/api/v1/stats", tags=["history"])
    async def stats(request: Request):
        return request.app.state.store.stats()

    @app.get("/api/v1/model", tags=["meta"])
    async def model_card(request: Request):
        return request.app.state.analyzer.model_card()

    @app.get("/api/v1/health", tags=["meta"])
    async def health():
        return {"status": "ok"}

    @app.get("/api/v1/ready", tags=["meta"])
    async def ready(request: Request):
        ok = getattr(request.app.state, "analyzer", None) is not None
        return JSONResponse({"ready": ok}, status_code=200 if ok else 503)

    @app.get("/metrics", include_in_schema=False)
    async def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/api/v1/samples", tags=["meta"])
    async def samples():
        exts = {".png", ".jpg", ".jpeg", ".dcm"}
        return sorted(p.name for p in cfg.samples_dir.glob("*") if p.suffix.lower() in exts)

    # -------------------------------------------------------------- frontend
    app.mount("/samples", StaticFiles(directory=cfg.samples_dir), name="samples")
    app.mount("/static", StaticFiles(directory=cfg.frontend_dir), name="static")

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(cfg.frontend_dir / "index.html")

    return app


app = create_app()
