import io

import numpy as np
import pytest
from PIL import Image

from app.preprocessing import InvalidImageError, decode, prepare

from .conftest import png_bytes


def test_sample_prepares_to_model_layout(sample_bytes):
    img = prepare(sample_bytes)
    assert tuple(img.array.shape) == (1, 1, 224, 224)
    assert img.array.min() >= -1024 and img.array.max() <= 1024
    assert img.display.dtype == np.uint8 and img.display.shape == (224, 224)
    assert img.source_format == "png"


def test_rgb_is_converted_to_grayscale():
    rgb = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
    arr, maxval, _, color = decode(png_bytes(rgb))
    assert arr.ndim == 2 and maxval == 255 and color > 20


def test_16_bit_png_uses_full_range():
    arr16 = (np.linspace(0, 65535, 256 * 256).reshape(256, 256)).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(arr16).save(buf, "PNG")
    arr, maxval, _, _ = decode(buf.getvalue())
    assert maxval == 65535
    t = prepare(buf.getvalue()).array
    assert t.max() > 900 and t.min() < -900  # dynamic range preserved


def test_non_square_is_centre_cropped():
    img = prepare(png_bytes(np.random.randint(0, 255, (200, 500), dtype=np.uint8)))
    assert img.original_size == (500, 200)
    assert tuple(img.array.shape[-2:]) == (224, 224)


@pytest.mark.parametrize("payload", [b"", b"not an image at all", b"\x89PNG\r\n\x1a\n" + b"\x00" * 50])
def test_garbage_is_rejected(payload):
    with pytest.raises(InvalidImageError):
        prepare(payload)


def test_tiny_image_is_rejected():
    with pytest.raises(InvalidImageError, match="too small"):
        prepare(png_bytes(np.zeros((20, 20), dtype=np.uint8)))


def _dicom_bytes(pixels: np.ndarray, photometric: str) -> bytes:
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.1"  # Digital X-Ray
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)
    return buf.getvalue()


def test_dicom_is_decoded():
    px = np.tile(np.arange(128, dtype=np.uint16) * 30, (128, 1))
    img = prepare(_dicom_bytes(px, "MONOCHROME2"))
    assert img.source_format == "dicom"
    assert tuple(img.array.shape) == (1, 1, 224, 224)


def test_dicom_monochrome1_is_inverted():
    px = np.tile(np.arange(128, dtype=np.uint16) * 30, (128, 1))  # dark -> bright, left to right
    m2, *_ = decode(_dicom_bytes(px, "MONOCHROME2"))
    m1, *_ = decode(_dicom_bytes(px, "MONOCHROME1"))
    assert m2[0, 0] < m2[0, -1]
    assert m1[0, 0] > m1[0, -1]


def test_greyscale_saved_as_rgb_has_zero_colorfulness():
    grey = np.random.randint(0, 255, (300, 300), dtype=np.uint8)
    assert prepare(png_bytes(np.stack([grey] * 3, axis=-1))).colorfulness == 0


@pytest.mark.parametrize("shape", [(512, 512), (885, 1036), (301, 640), (640, 301), (257, 258)])
def test_numpy_pipeline_matches_torchxrayvision(shape):
    """The torch-free preprocessing must equal the library's reference pipeline exactly."""
    xrv = pytest.importorskip("torchxrayvision")
    rng = np.random.default_rng(sum(shape))
    raw = rng.integers(0, 256, shape, dtype=np.uint8)
    ref = xrv.utils.normalize(raw.astype(np.float32), 255)
    ref = xrv.datasets.XRayCenterCrop()(ref[None])
    ref = xrv.datasets.XRayResizer(224, engine="cv2")(ref)
    ours = prepare(png_bytes(raw)).array[0]
    assert np.allclose(ours, ref, atol=1e-3)
