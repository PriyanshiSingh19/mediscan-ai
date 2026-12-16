"""Export the PyTorch models to ONNX (and optionally INT8) for a torch-free serving path.

    python scripts/export_onnx.py                 # writes models/*.onnx + models/head.npz
    python scripts/export_onnx.py --quantize      # also writes INT8 variants

Graphs exported:
  classifier.onnx   x[B,1,224,224] -> logits[B,18], features[B,1024,7,7]
  autoencoder.onnx  x[B,1,224,224] -> recon_error[B]   (mean |recon - x|, the OOD score)

The DenseNet head (ReLU -> global average pool -> linear) is also saved as
plain arrays so Grad-CAM can be computed in NumPy from `features` without
autograd: d(logit_c)/d(feature) = W_c / (h*w) masked by the ReLU.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchxrayvision as xrv

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models"
sys.path.insert(0, str(ROOT))  # so `app.preprocessing` is importable when run as a script


class ClassifierGraph(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.features, self.classifier = m.features, m.classifier

    def forward(self, x):
        feats = self.features(x)
        logits = self.classifier(F.adaptive_avg_pool2d(F.relu(feats), 1).flatten(1))
        return logits, feats


class AutoencoderGraph(torch.nn.Module):
    def __init__(self, ae):
        super().__init__()
        self.ae = ae

    def forward(self, x):
        recon = self.ae(x)["out"]
        return (recon - x).abs().mean(dim=(1, 2, 3))


def export(module, path: Path, outputs: list[str]) -> None:
    dummy = torch.zeros(1, 1, 224, 224)
    dyn = {"x": {0: "batch"}, **{o: {0: "batch"} for o in outputs}}
    torch.onnx.export(
        module,
        (dummy,),
        str(path),
        input_names=["x"],
        output_names=outputs,
        dynamic_axes=dyn,
        opset_version=17,
        dynamo=False,
    )
    print(f"wrote {path.name} ({path.stat().st_size / 2**20:.1f} MB)")


def calibration_inputs(n: int = 48):
    """Calibration data for static quantisation: the bundled samples plus mild
    augmentations (shift, scale, contrast), all inside the training distribution."""
    import cv2

    from app.preprocessing import prepare

    samples = sorted((OUT.parent / "samples").glob("*"))
    base = [prepare(p.read_bytes()).tensor.numpy() for p in samples]
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        img = base[i % len(base)][0, 0]
        m = cv2.getRotationMatrix2D((112, 112), rng.uniform(-10, 10), rng.uniform(0.9, 1.1))
        m[:, 2] += rng.uniform(-12, 12, 2)
        img = cv2.warpAffine(img, m, (224, 224), borderMode=cv2.BORDER_REFLECT)
        img = np.clip(img * rng.uniform(0.85, 1.15) + rng.uniform(-60, 60), -1024, 1024)
        out.append(img[None, None].astype(np.float32))
    return out


def quantize(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"x": x} for x in calibration_inputs()])

        def get_next(self):
            return next(self.it, None)

    prep = dst.with_suffix(".prep.onnx")
    quant_pre_process(str(src), str(prep))
    quantize_static(
        str(prep),
        str(dst),
        Reader(),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    prep.unlink()
    print(f"wrote {dst.name} ({dst.stat().st_size / 2**20:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="densenet121-res224-all")
    ap.add_argument("--quantize", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    clf = xrv.models.DenseNet(weights=args.weights).eval()
    ae = xrv.autoencoders.ResNetAE(weights="101-elastic").eval()
    with torch.no_grad():
        export(ClassifierGraph(clf), OUT / "classifier.onnx", ["logits", "features"])
        export(AutoencoderGraph(ae), OUT / "autoencoder.onnx", ["recon_error"])

    np.savez(
        OUT / "head.npz",
        weight=clf.classifier.weight.detach().numpy(),
        bias=clf.classifier.bias.detach().numpy(),
        op_threshs=clf.op_threshs.numpy(),
    )
    (OUT / "model.json").write_text(
        json.dumps(
            {
                "weights": args.weights,
                "pathologies": list(clf.pathologies),
                "input": [1, 224, 224],
                "source": "torchxrayvision (Cohen et al., MIDL 2022)",
            },
            indent=2,
        )
    )

    if args.quantize:
        quantize(OUT / "classifier.onnx", OUT / "classifier.int8.onnx")
        quantize(OUT / "autoencoder.onnx", OUT / "autoencoder.int8.onnx")


if __name__ == "__main__":
    main()
