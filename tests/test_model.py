"""Tests that exercise the real networks (serving backend), plus parity with the PyTorch reference."""

import io

import numpy as np
import pytest
import skimage.data
from PIL import Image

from app.analyzer import NotAChestXRayError
from app.backends import gradcam_from_features, op_norm
from app.preprocessing import prepare

from .conftest import ROOT

SAMPLES = sorted((ROOT / "samples").glob("*"))


def png(arr) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


# ------------------------------------------------------------------ behaviour
def test_known_label_is_top_ranked(analyzer, sample_bytes):
    # NIH ChestX-ray14 image 00000001_000.png carries the label "Cardiomegaly".
    r = analyzer.analyze(sample_bytes)
    assert r.findings[0].pathology == "Cardiomegaly"
    assert r.findings[0].flagged


def test_findings_sorted_and_complete(analyzer, sample_bytes):
    r = analyzer.analyze(sample_bytes)
    scores = [f.score for f in r.findings]
    assert scores == sorted(scores, reverse=True)
    assert len(r.findings) == len(analyzer.pathologies) == 18


def test_heatmaps_only_for_top_findings(analyzer, sample_bytes):
    r = analyzer.analyze(sample_bytes)
    with_maps = [f for f in r.findings if f.heatmap_png]
    assert 1 <= len(with_maps) <= analyzer.settings.gradcam_top_k
    assert with_maps == r.findings[: len(with_maps)]


def test_cardiomegaly_cam_focuses_on_the_heart(analyzer, sample_bytes):
    x = prepare(sample_bytes).array
    _, feats = analyzer.backend.classify(x)
    idx = analyzer.backend.pathologies.index("Cardiomegaly")
    cam = analyzer.backend.cams(feats, [idx])[idx]
    assert cam.shape == (224, 224) and cam.min() >= 0 and cam.max() == pytest.approx(1.0)
    cy, cx = np.unravel_index(cam.argmax(), cam.shape)
    assert 50 < cy < 200 and 60 < cx < 180  # central / lower-central chest, not the border


def test_repeat_upload_is_cached(analyzer, sample_bytes):
    analyzer.analyze(sample_bytes)
    assert analyzer.analyze(sample_bytes).cached is True


# ------------------------------------------------------------------ input guards
@pytest.mark.parametrize("name", ["astronaut", "coffee", "chelsea", "rocket"])
def test_colour_photos_rejected_by_colour_guard(analyzer, name):
    with pytest.raises(NotAChestXRayError, match="colour"):
        analyzer.analyze(png(getattr(skimage.data, name)()))


@pytest.mark.parametrize("name", ["camera", "page", "text", "brick", "grass"])
def test_greyscale_non_xrays_rejected_by_autoencoder(analyzer, name):
    with pytest.raises(NotAChestXRayError, match="reconstruction"):
        analyzer.analyze(png(getattr(skimage.data, name)()))


@pytest.mark.xfail(
    strict=True,
    reason="Known limitation: smooth greyscale images reconstruct well "
    "(input-complexity bias of reconstruction-based OOD, Serra et al. ICLR 2020)",
)
def test_smooth_greyscale_moon_is_rejected(analyzer):
    with pytest.raises(NotAChestXRayError):
        analyzer.analyze(png(skimage.data.moon()))


# ------------------------------------------------------------------ parity with the PyTorch reference
@pytest.fixture(scope="session")
def torch_backend():
    pytest.importorskip("torch")
    from app.backends import TorchBackend

    return TorchBackend("densenet121-res224-all")


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name)
def test_onnx_scores_match_pytorch(analyzer, torch_backend, path):
    if analyzer.backend.name != "onnx":
        pytest.skip("ONNX models not exported")
    x = prepare(path.read_bytes()).array
    s_onnx, f_onnx = analyzer.backend.classify(x)
    s_torch, f_torch = torch_backend.classify(x)
    assert np.abs(s_onnx - s_torch).max() < 1e-4
    assert np.abs(f_onnx - f_torch).max() < 1e-3
    assert analyzer.backend.reconstruction(x) == pytest.approx(torch_backend.reconstruction(x), rel=1e-4)


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name)
def test_numpy_gradcam_equals_autograd(torch_backend, path):
    x = prepare(path.read_bytes()).array
    _, feats = torch_backend.classify(x)
    idx = list(range(len(torch_backend.pathologies)))
    autograd = torch_backend.cams(feats, idx)
    analytic = gradcam_from_features(feats, torch_backend.model.classifier.weight.numpy(), idx)
    for i in idx:
        assert np.abs(autograd[i] - analytic[i]).max() < 1e-4


def test_op_norm_matches_library():
    torch = pytest.importorskip("torch")
    from torchxrayvision.models import op_norm as xrv_op_norm

    rng = np.random.default_rng(0)
    probs = rng.random((1, 18))
    th = rng.uniform(0.01, 0.4, 18)
    th[[3, 7]] = np.nan
    ref = xrv_op_norm(torch.tensor(probs, dtype=torch.float32), torch.tensor(th, dtype=torch.float32)).numpy()[0]
    assert np.allclose(op_norm(probs[0], th), ref, atol=1e-6)
