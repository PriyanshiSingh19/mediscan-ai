import io

import numpy as np
import skimage.data
from PIL import Image


def upload(client, data, name="x.png", ctype="image/png"):
    return client.post("/api/v1/analyze", files={"file": (name, data, ctype)})


def test_health_and_ready(client):
    assert client.get("/api/v1/health").json() == {"status": "ok"}
    assert client.get("/api/v1/ready").json() == {"ready": True}


def test_model_card(client):
    card = client.get("/api/v1/model").json()
    assert len(card["pathologies"]) == 18 and card["flag_threshold"] == 0.5


def test_analyze_happy_path(client, sample_bytes):
    r = upload(client, sample_bytes, "nih.png")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["priority"] in {"HIGH", "MEDIUM", "LOW"}
    assert len(body["findings"]) == 18
    assert body["image_png"] and body["timings_ms"]["total"] > 0
    assert r.headers["x-request-id"]


def test_scan_history_crud(client, sample_bytes):
    scan_id = upload(client, sample_bytes, "history.png").json()["scan_id"]
    assert client.get(f"/api/v1/scans/{scan_id}").json()["filename"] == "history.png"
    page = client.get("/api/v1/scans", params={"limit": 5}).json()
    assert page["total"] >= 1 and any(s["id"] == scan_id for s in page["items"])
    assert client.delete(f"/api/v1/scans/{scan_id}").status_code == 204
    assert client.get(f"/api/v1/scans/{scan_id}").status_code == 404
    assert client.delete(f"/api/v1/scans/{scan_id}").status_code == 404


def test_scan_filter_validation(client):
    assert client.get("/api/v1/scans", params={"priority": "URGENT"}).status_code == 422
    assert client.get("/api/v1/scans", params={"limit": 1000}).status_code == 422


def test_stats(client, sample_bytes):
    upload(client, sample_bytes)
    st = client.get("/api/v1/stats").json()
    assert st["total_scans"] >= 1 and st["latency_ms"]["p95"] is not None


def test_not_an_xray_returns_422(client):
    buf = io.BytesIO()
    Image.fromarray(skimage.data.astronaut()).save(buf, "PNG")
    r = upload(client, buf.getvalue(), "selfie.png")
    assert r.status_code == 422 and r.json()["error"] == "not_a_chest_xray"


def test_corrupt_file_returns_400(client):
    r = upload(client, b"definitely not a png", "bad.png")
    assert r.status_code == 400 and r.json()["error"] == "invalid_image"


def test_wrong_content_type_returns_415(client):
    assert upload(client, b"hello", "a.txt", "text/plain").status_code == 415


def test_oversized_upload_returns_413(client):
    big = np.zeros(16 * 1024 * 1024, dtype=np.uint8).tobytes()
    assert upload(client, big, "big.png").status_code == 413


def test_request_id_is_propagated(client):
    r = client.get("/api/v1/health", headers={"x-request-id": "abc123"})
    assert r.headers["x-request-id"] == "abc123"


def test_metrics_exposed(client, sample_bytes):
    upload(client, sample_bytes)
    text = client.get("/metrics").text
    assert "mediscan_analyses_total" in text and "mediscan_analysis_seconds_bucket" in text


def test_frontend_and_samples_served(client):
    assert "MediScan" in client.get("/").text
    names = client.get("/api/v1/samples").json()
    assert names and client.get(f"/samples/{names[0]}").status_code == 200
