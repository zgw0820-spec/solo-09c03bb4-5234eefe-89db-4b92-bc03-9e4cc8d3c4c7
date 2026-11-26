"""Service-level tests: queue integration and the yield rule end to end.

These use the real worker thread and waiting queue.  Because execution order
is nondeterministic under threads, the assertions check *properties* of the
recorded execution log rather than an exact ordering.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from app.model import Card
from app.scheduler import Job, Status
from app.service import JobService


def _image(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (size, size), dtype=np.uint8)


def _wait_for(predicate, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


def test_large_job_scores_all_images_end_to_end():
    card = Card(pixel_limit=30_000)
    with JobService(card) as service:
        images = [_image(100, i) for i in range(4)]
        job = Job("big", images, [f"i{i}" for i in range(4)])
        service.submit(job)
        _wait_for(lambda: service.get("big").status.value == "done")
        state = service.get("big")
        assert [r["status"] for r in state.results] == ["ok"] * 4
        assert [r["score"] for r in state.results] == [
            card.run([image])[0] for image in images
        ]


def test_waiting_jobs_get_a_trial_during_retry(caplog):
    """A second job submitted while a failing job is active is trial-run."""
    card = Card(pixel_limit=30_000)
    caplog.set_level(logging.INFO, logger="app.executions")
    service = JobService(card)
    job_a = Job("A", [_image(100, i) for i in range(6)], [f"a{i}" for i in range(6)])
    job_b = Job("B", [_image(20, i) for i in range(2)], [f"b{i}" for i in range(2)])
    # Queue both jobs *before* the worker starts so B is guaranteed to be a
    # waiting job when A's first batch fails (no timing race).
    service.submit(job_a)
    service.submit(job_b)
    service.start()
    try:
        _wait_for(
            lambda: service.get("A").status.value == "done"
            and service.get("B").status.value == "done"
        )
        trace = service.trace
        # A's whole job failed and split.
        assert trace[0]["job_id"] == "A" and trace[0]["status"] == Status.OOM.value
        # B appears at least once as a courtesy trial.
        courtesy_b = [r for r in trace if r["job_id"] == "B" and r["courtesy"]]
        assert courtesy_b, trace
        # No score was computed twice for the same image within a job.
        for job_id in ("A", "B"):
            scored = [
                index
                for run in trace
                if run["job_id"] == job_id and run["status"] == Status.OK.value
                for index in run["indices"]
            ]
            assert len(scored) == len(set(scored))
        # Final scores still match single inference.
        for job in (job_a, job_b):
            state = service.get(job.job_id)
            for image, result in zip(job.images, state.results, strict=True):
                if result["status"] == "ok":
                    assert result["score"] == card.run([image])[0]
    finally:
        service.stop()


def test_queue_order_preserved_for_fitting_jobs():
    card = Card(pixel_limit=10_000_000)
    with JobService(card) as service:
        jobs = []
        for k in range(5):
            job = Job(f"j{k}", [_image(10, k)], [f"j{k}-i0"])
            jobs.append(job)
            service.submit(job)
        _wait_for(lambda: all(service.get(j.job_id).status.value == "done" for j in jobs))
        order = [
            run["job_id"] for run in service.trace
            if run["status"] == Status.OK.value
        ]
        assert order == ["j0", "j1", "j2", "j3", "j4"]


def test_duplicate_submission_rejected():
    card = Card(pixel_limit=10_000_000)
    with JobService(card) as service:
        job = Job("dup", [_image(5, 0)], ["i0"])
        service.submit(job)
        try:
            service.submit(Job("dup", [_image(5, 1)], ["i0"]))
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("duplicate job id should raise")
        _wait_for(lambda: service.get("dup").status.value == "done")
