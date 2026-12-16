# MediScan AI — Explainable Chest X-ray Triage

[![CI](https://github.com/PriyanshiSingh19/mediscan-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/PriyanshiSingh19/mediscan-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![PyTorch](https://img.shields.io/badge/PyTorch-DenseNet--121-ee4c2c)
![ONNX](https://img.shields.io/badge/serving-ONNX%20Runtime%20(no%20PyTorch)-005CED)
![Tests](https://img.shields.io/badge/tests-58%20passing-brightgreen)

A web service that reads a chest X-ray, scores **18 pathologies** with a pretrained DenseNet-121, turns those scores into a **worklist priority** (HIGH / MEDIUM / LOW), and shows **where the model looked** with Grad-CAM heat maps. It refuses images that are not chest X-rays instead of producing confident nonsense.

![MediScan dashboard](docs/screenshot.png)

> Research prototype. Not a medical device and not for clinical use.

## What it does

| Stage | How | Why it matters |
|---|---|---|
| **Decode** | PNG / JPEG (8- and 16-bit) and **DICOM** (rescale slope/intercept, MONOCHROME1 inversion) | Hospitals use DICOM; 16-bit PNGs keep detector dynamic range |
| **Guard** | Two independent checks: colour (radiographs are greyscale) + convolutional autoencoder reconstruction error | A classifier always outputs *something*; this stops a selfie being "diagnosed" |
| **Classify** | DenseNet-121 trained on 7 public datasets (NIH, CheXpert, MIMIC-CXR, PadChest, OpenI, Google, RSNA/Kaggle) | Multi-label: one X-ray can show several findings at once |
| **Calibrate** | Per-pathology operating points mapped to 0.5 | One threshold works across 18 findings whose raw thresholds differ by up to ~90× |
| **Triage** | Small explicit rule set, fully unit-tested | The reason a study was escalated must be explainable |
| **Explain** | Grad-CAM computed in closed form from the feature map (no autograd at serving time) | Clinicians need to see *why*, not just *what* |

Sanity check built into the tests: NIH ChestX-ray14 image `00000001_000.png` is labelled **Cardiomegaly** in the dataset; the model ranks Cardiomegaly first and its Grad-CAM peak falls over the heart.

## Architecture

```mermaid
flowchart LR
    U[Browser dashboard] -- multipart upload --> API[FastAPI /api/v1/analyze]
    API -->|size + type checks| T[Thread pool<br/>bounded by semaphore]
    T --> P[Preprocess · NumPy<br/>decode · normalise · crop 224²]
    P --> K{Colour guard}
    K -- colour photo --> E[422 not_a_chest_xray]
    K -- greyscale --> O{Autoencoder<br/>OOD guard · ONNX}
    O -- not an X-ray --> E
    O -- ok --> C[DenseNet-121 · ONNX<br/>18 calibrated scores + features]
    C --> R[Triage rules]
    C --> G[Grad-CAM top-k<br/>closed form, NumPy]
    R & G --> API
    API --> DB[(SQLite · WAL<br/>metadata only)]
    API --> L[LRU cache<br/>keyed by SHA-256]
    API --> M[/metrics Prometheus/]
```

**Engineering details**
- **No PyTorch in production:** both networks are exported to ONNX and served with ONNX Runtime; preprocessing, calibration and Grad-CAM are NumPy. Parity with the PyTorch reference is enforced by tests (scores within 1e-4). See [docs/PERFORMANCE.md](docs/PERFORMANCE.md).
- CPU-bound inference runs in a worker thread (`run_in_threadpool`) so the async event loop keeps serving; an `asyncio.Semaphore` caps concurrent inferences to protect memory and CPU.
- Results are cached in an O(1) LRU keyed by the file's SHA-256, so a re-uploaded study returns instantly.
- Uploads are read with a hard byte cap (`limit + 1`), so a huge file is rejected without being buffered whole; PIL's decompression-bomb guard is on.
- Structured JSON logs with a per-request `x-request-id`; Prometheus counters and latency histograms at `/metrics`.
- **Privacy by design:** images are processed in memory and never written to disk; history keeps only scores and a hash.

## Quick start

```bash
git clone https://github.com/PriyanshiSingh19/mediscan-ai && cd mediscan-ai
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision   # CPU build, only needed to export
make install          # serving + export + dev dependencies
make export           # downloads the pretrained weights once and writes models/*.onnx
make dev              # http://localhost:8000   (API docs at /docs)
```

Or with Docker:

```bash
docker compose up --build      # http://localhost:8000
```

### Deploy a free live demo

**Hugging Face Spaces** (free CPU Space, HTTPS, deploys on every push):
1. Create a [Hugging Face](https://huggingface.co) account, then an access token with **write** permission (Settings → Access Tokens).
2. In this GitHub repo open **Settings → Secrets and variables → Actions** and add the secret `HF_TOKEN` (the token) and the variable `HF_SPACE` = `<your-hf-username>/mediscan-ai`.
3. Push to `main`, or run the **Deploy to Hugging Face Spaces** workflow from the Actions tab. The Space is created and the Docker image is built automatically (first build takes several minutes).

MediScan needs about 600 MB of RAM, so use Spaces rather than a 512 MB free tier. The Dockerfile's first stage exports the ONNX models during the build, so no model files live in git.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/analyze` | Upload a study (`file`), returns priority, 18 scores, heat maps, timings |
| `GET` | `/api/v1/scans?limit=&offset=&priority=` | Paginated worklist history |
| `GET` / `DELETE` | `/api/v1/scans/{id}` | Fetch or delete one record |
| `GET` | `/api/v1/stats` | Counts by priority, p50/p95 latency, most-flagged findings |
| `GET` | `/api/v1/model` | Model card: pathologies, thresholds, OOD settings |
| `GET` | `/api/v1/health`, `/api/v1/ready` | Liveness / readiness probes |
| `GET` | `/metrics` | Prometheus metrics |

Errors share one shape: `{"error": "not_a_chest_xray", "detail": "...", "request_id": "..."}` with status 400 / 413 / 415 / 422.

```bash
curl -F "file=@samples/nih_00000001_000.png;type=image/png" localhost:8000/api/v1/analyze | jq '.priority, .findings[0]'
```

## Performance

Moving serving from PyTorch to ONNX Runtime, measured end to end through the API on a **2-vCPU VM, no GPU** (30 requests, concurrency 2, cache bypassed):

| | PyTorch | ONNX Runtime | Change |
|---|---|---|---|
| p50 latency | 1,417 ms | **594 ms** | **2.4× faster** |
| Throughput | 1.41 req/s | **3.32 req/s** | 2.4× |
| Memory (RSS) | 1,174 MB | **580 MB** | −51% |
| Cold start | 3.5 s | **0.4 s** | 8.7× faster |

Same outputs: scores match PyTorch to within 1e-4, and the NumPy Grad-CAM matches autograd. INT8 quantisation was also tried: 6× faster, but it changed the top finding in 55% of cases, so it was **rejected**. The full log is in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Testing

```bash
make test     # 58 tests, ~15 s, runs the real networks (ONNX) and checks parity with PyTorch
make lint     # ruff
```

The suite covers ONNX-vs-PyTorch parity (scores, features, autoencoder), analytic-vs-autograd Grad-CAM, NumPy-vs-library preprocessing, the triage rules (boundaries at the operating point), decoding of 8/16-bit PNG, RGB, non-square images and synthetic DICOM (including MONOCHROME1 inversion), corrupt and tiny files, SQLite CRUD, pagination and stats, Grad-CAM shape, range and determinism, rejection of colour photos (colour guard) and greyscale non-X-rays (autoencoder), a documented known failure (`xfail`), and every API error path (400/404/413/415/422). CI runs lint, tests and a Docker build plus smoke test on every push.

## Configuration

| Env var | Default | Meaning |
|---|---|---|
| `MEDISCAN_BACKEND` | `auto` | `onnx` (serving), `torch` (reference), `auto` = ONNX if exported |
| `MEDISCAN_OOD_THRESHOLD` | `75` | Reconstruction-error cut-off for the X-ray guard |
| `MEDISCAN_MAX_COLORFULNESS` | `8` | Colour guard: mean channel deviation above which an image is rejected |
| `MEDISCAN_OOD_CHECK` | `1` | Set `0` to disable the guard |
| `MEDISCAN_GRADCAM_TOP_K` | `3` | Heat maps per study |
| `MEDISCAN_MAX_UPLOAD_MB` | `15` | Upload size limit |
| `MEDISCAN_MAX_CONCURRENCY` | `2` | Concurrent inferences |
| `MEDISCAN_DB_PATH` | `data/mediscan.db` | SQLite file |

## Limitations (stated honestly)

- The classifier is **pretrained** (torchxrayvision); this project is the service, calibration-aware triage, explainability, safety guard and tooling around it, not a new model. Fine-tuning is on the roadmap.
- The OOD guard accepts smooth greyscale non-X-rays (e.g. a photo of the moon): a known bias of reconstruction-based detectors, documented by an `xfail` test. Thresholds were calibrated on a small image set and need re-tuning on a large held-out set before real use.
- Scores are model outputs, not diagnoses. Datasets behind the model have known label noise and demographic biases.

## Roadmap

- INT8 that keeps fidelity: real calibration radiographs, mixed precision, or quantisation-aware fine-tuning.
- Complexity-normalised OOD score (Serrà et al., 2020) to close the smooth-image gap.
- Evaluate AUROC per pathology on a held-out split; publish a proper model card.
- Fine-tune on an Indian hospital dataset; measure distribution shift.
- Async job queue (Redis + worker) for batch studies; DICOMweb (STOW-RS) ingestion.

## Credits

Model weights and preprocessing conventions: [torchxrayvision](https://github.com/mlmed/torchxrayvision) (Cohen et al., *TorchXRayVision: A library of chest X-ray datasets and models*, MIDL 2022, Apache-2.0). Sample images from the torchxrayvision repository (NIH ChestX-ray14, public domain).

MIT licensed.
