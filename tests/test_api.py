"""HTTP-level tests using FastAPI's TestClient (real worker thread)."""

from __future__ import annotations

import io
import time

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app


def _png(array: np.ndarray, mode: str = "L") -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, mode=mode).save(buffer, format="PNG")
    return buffer.getvalue()


def _client(pixel_limit: int) -> TestClient:
    app = create_app(Settings(pixel_limit=pixel_limit))
    return TestClient(app)


def _wait(client: TestClient, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/jobs/{job_id}")
        assert response.status_code == 200
        body = response.json()
        if body["status"] == "done":
            return body
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish; last={body}")


def _submit(client: TestClient, arrays, names=None, job_id=None):
    files = []
    for i, array in enumerate(arrays):
        name = (names or [f"img{i}.png"] * len(arrays))[i]
        files.append(("images", (name, _png(array), "image/png")))
    data = {"job_id": job_id} if job_id else {}
    return client.post("/jobs", files=files, data=data)


def test_health():
    with _client(1_000_000) as client:
        body = client.get("/health").json()
        assert body == {"status": "ok", "pixel_limit": 1_000_000}


def test_simple_job_returns_scores_in_order():
    with _client(10_000_000) as client:
        arrays = [
            np.full((20, 30), 10, dtype=np.uint8),
            np.full((40, 10), 200, dtype=np.uint8),
            np.arange(15 * 15, dtype=np.uint8).reshape(15, 15),
        ]
        response = _submit(client, arrays, ["a.png", "b.png", "c.png"])
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        body = _wait(client, job_id)
        assert [r["id"] for r in body["results"]] == ["a.png", "b.png", "c.png"]
        assert [r["index"] for r in body["results"]] == [0, 1, 2]
        assert all(r["status"] == "ok" for r in body["results"])
        assert all(0.0 <= r["score"] <= 1.0 for r in body["results"])
        assert body["errors"] == 0


def test_duplicate_filenames_are_made_unique():
    with _client(10_000_000) as client:
        arrays = [np.zeros((10, 10), dtype=np.uint8) for _ in range(3)]
        response = _submit(client, arrays, ["crop.png"] * 3)
        body = _wait(client, response.json()["job_id"])
        assert [r["id"] for r in body["results"]] == [
            "crop.png",
            "crop.png#2",
            "crop.png#3",
        ]


def test_oversized_job_splits_and_reports_per_image_scores():
    # Whole job 4*100*100 = 40000 > 30000; halves fit.
    with _client(30_000) as client:
        arrays = [np.full((100, 100), i * 20, dtype=np.uint8) for i in range(4)]
        response = _submit(client, arrays, [f"c{i}.png" for i in range(4)])
        body = _wait(client, response.json()["job_id"])
        assert [r["status"] for r in body["results"]] == ["ok"] * 4
        assert body["errors"] == 0


def test_single_oversized_image_is_reported_as_error_others_scored():
    with _client(50_000) as client:
        arrays = [
            np.zeros((80, 80), dtype=np.uint8),     # 6400 px
            np.zeros((300, 300), dtype=np.uint8),  # 90000 px, never fits
            np.ones((50, 50), dtype=np.uint8),     # 2500 px
        ]
        response = _submit(client, arrays, ["ok1.png", "huge.png", "ok2.png"])
        body = _wait(client, response.json()["job_id"])
        statuses = [r["status"] for r in body["results"]]
        assert statuses == ["ok", "error", "ok"]
        assert "too large" in body["results"][1]["error"]
        assert body["errors"] == 1


def test_grayscale_conversion_of_rgb_upload():
    with _client(10_000_000) as client:
        rgb = np.zeros((20, 20, 3), dtype=np.uint8)
        rgb[..., 0] = 255  # pure red -> grayscale ~76
        files = [("images", ("color.png", _png(rgb, mode="RGB"), "image/png"))]
        body = _wait(client, client.post("/jobs", files=files).json()["job_id"])
        assert body["results"][0]["status"] == "ok"


def test_rejects_empty_request():
    with _client(10_000_000) as client:
        response = client.post("/jobs", files=[])
        assert response.status_code == 400


def test_rejects_undecodable_image():
    with _client(10_000_000) as client:
        files = [("images", ("junk.png", b"not an image", "image/png"))]
        response = client.post("/jobs", files=files)
        assert response.status_code == 400
        assert "junk.png" in response.json()["detail"]


def test_unknown_job_404():
    with _client(10_000_000) as client:
        assert client.get("/jobs/nope").status_code == 404


def test_duplicate_job_id_conflict():
    with _client(10_000_000) as client:
        arrays = [np.zeros((5, 5), dtype=np.uint8)]
        first = _submit(client, arrays, job_id="fixed")
        assert first.status_code == 202
        _wait(client, "fixed")
        second = _submit(client, arrays, job_id="fixed")
        assert second.status_code == 409


def test_batched_scores_match_single_image_job():
    """A score from a multi-image job equals the same image scored alone."""
    with _client(10_000_000) as client:
        arrays = [
            np.arange(30 * 20, dtype=np.uint8).reshape(30, 20),
            np.full((10, 50), 99, dtype=np.uint8),
        ]
        together = _wait(
            client, _submit(client, arrays, ["x.png", "y.png"]).json()["job_id"]
        )
        alone0 = _wait(
            client, _submit(client, [arrays[0]], ["x.png"]).json()["job_id"]
        )
        alone1 = _wait(
            client, _submit(client, [arrays[1]], ["y.png"]).json()["job_id"]
        )
        assert together["results"][0]["score"] == alone0["results"][0]["score"]
        assert together["results"][1]["score"] == alone1["results"][0]["score"]


def test_list_jobs():
    with _client(10_000_000) as client:
        job_id = _submit(
            client, [np.zeros((5, 5), dtype=np.uint8)], job_id="listed"
        ).json()["job_id"]
        _wait(client, job_id)
        body = client.get("/jobs").json()
        assert any(job["job_id"] == "listed" for job in body)
