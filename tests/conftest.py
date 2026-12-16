import io
import warnings
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "samples" / "nih_00000001_000.png"


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(scope="session")
def sample_bytes() -> bytes:
    return SAMPLE.read_bytes()


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    from app.config import Settings
    from app.main import create_app

    cfg = Settings(db_path=tmp_path_factory.mktemp("db") / "test.db")
    with TestClient(create_app(cfg)) as c:  # runs lifespan: loads the real model once
        yield c


@pytest.fixture(scope="session")
def analyzer(client):
    return client.app.state.analyzer
