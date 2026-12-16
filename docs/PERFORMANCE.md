# Performance engineering log

All numbers: 2-vCPU cloud VM, no GPU, 2 inference threads. Reproduce with `make compare` (model level) and `make bench` against a running server (end to end, cache bypassed).

## 1. PyTorch → ONNX Runtime (shipped)

The serving path no longer imports PyTorch. `scripts/export_onnx.py` exports two graphs:

- `classifier.onnx`: x → (logits, last feature map)
- `autoencoder.onnx`: x → reconstruction error

Everything else became NumPy:
- Calibration (`op_norm`) and preprocessing.
- **Grad-CAM**: the DenseNet head is ReLU → global-average-pool → linear, so the gradient of a logit with respect to the feature map has a closed form (W_c / hw, masked by the ReLU). Grad-CAM therefore needs no autograd at serving time.

**Fidelity** (tests enforce these on every CI run):

| Check | Result |
|---|---|
| ONNX vs PyTorch calibrated scores | max abs difference < 1e-4 |
| NumPy Grad-CAM vs autograd Grad-CAM (all 18 classes) | max abs difference < 1e-4 |
| NumPy preprocessing vs torchxrayvision pipeline (5 image shapes) | max abs difference < 1e-3 |

**Model-level latency** (median of 15, batch 1):

| Model | PyTorch | ONNX FP32 | Speed-up |
|---|---|---|---|
| DenseNet-121 classifier | 230 ms | 160 ms | 1.4× |
| ResNet autoencoder (OOD guard) | 614 ms | 171 ms | **3.6×** |

**End to end through the API** (`scripts/benchmark.py`, 30 requests, concurrency 2):

| | PyTorch backend | ONNX backend | Change |
|---|---|---|---|
| p50 latency | 1,417 ms | **594 ms** | **2.4× faster** |
| p95 latency | 1,483 ms | 657 ms | 2.3× faster |
| Throughput | 1.41 req/s | **3.32 req/s** | 2.4× |
| Process memory (RSS) | 1,174 MB | **580 MB** | −51% |
| Cold start (model load) | 3.5 s | **0.4 s** | 8.7× faster |
| Main runtime dependency | torch (1.2 GB installed) | onnxruntime (66 MB) | |

The Docker build is multi-stage: PyTorch exists only in the export stage; the served image contains onnxruntime and NumPy.

## 2. Static INT8 quantisation (tried, rejected)

Static QDQ quantisation (per-channel weights, MinMax calibration on 48 augmented views of the bundled samples):

| Classifier | Max score Δ | Top-1 agreement | Top-3 overlap | Flag agreement | Latency |
|---|---|---|---|---|---|
| ONNX FP32 | 0.0000 | 100% | 100% | 100% | 160 ms |
| ONNX INT8 | 0.6526 | **45%** | 33% | 64% | **27 ms** |

INT8 is about 6× faster but changes the top finding more than half the time. For a medical triage tool that is unacceptable, so it is **not shipped**. The autoencoder's INT8 version also blurred the X-ray vs non-X-ray separation.

Likely causes and next steps:
- Calibration data: two base images is far too little.
- Activation ranges: DenseNet's concatenated feature maps have very different ranges.
- Fix with a few hundred real calibration radiographs, percentile/entropy calibration, keeping the first convolution and the classifier in FP32, or quantisation-aware fine-tuning.

## 3. Input guard: a finding from testing

The reconstruction-error guard rejected most non-X-rays, but probing it with more images showed two failures. A photo of a rocket (41.8) and the moon (27.6) scored *below* real X-rays. This is the known **input-complexity bias** of reconstruction-based out-of-distribution detectors (Serrà et al., ICLR 2020): smooth, simple images are easy to reconstruct whatever the training data was.

The fix shipped is a second, independent guard. Radiographs are greyscale, so colour images (mean channel deviation > 8) are rejected before the autoencoder runs. That catches the rocket and every colour photo tested. The smooth greyscale moon is still accepted and is kept as an `xfail` test documenting the limitation; a complexity-normalised score (as the paper proposes) is the next step.
