"""Scheduler semantics: whole-batch trial, splitting, singles, and yielding."""

from __future__ import annotations

import numpy as np
import pytest

from app.model import Card
from app.scheduler import Job, Scheduler, Status
from tests.conftest import make_image


class Holder:
    """Stand-in for the waiting queue used by the scheduler's yield rule."""

    def __init__(self) -> None:
        self.items: list[Job] = []

    def drain(self) -> list[Job]:
        items, self.items = self.items, []
        return items

    def append(self, job: Job) -> None:
        self.items.append(job)


def _job(job_id: str, images: list[np.ndarray], prefix: str = "i") -> Job:
    return Job(job_id, images, [f"{prefix}{k}" for k in range(len(images))])


def _scores(job: Job) -> list[float]:
    return [r["score"] for r in job.ordered_results()]


def _runs(sched: Scheduler, job_id: str | None = None) -> list[dict]:
    return [t for t in sched.trace if job_id is None or t["job_id"] == job_id]


def test_whole_batch_tried_first_when_it_fits(card: Card):
    sched = Scheduler(card, Holder())
    job = _job("j", [make_image(20, 20, seed=i) for i in range(3)])
    sched.process(job)
    runs = _runs(sched)
    assert len(runs) == 1
    assert runs[0]["size"] == 3
    assert runs[0]["status"] == Status.OK.value
    assert [r["status"] for r in job.ordered_results()] == ["ok"] * 3


def test_split_halves_and_no_rescoring_of_scored_images():
    # Whole job 4*100*100 = 40000 px > 30000; each half 20000 fits.
    card = Card(pixel_limit=30_000)
    sched = Scheduler(card, Holder())
    images = [make_image(100, 100, seed=i) for i in range(4)]
    job = _job("j", images)
    sched.process(job)

    runs = _runs(sched)
    assert runs[0]["indices"] == [0, 1, 2, 3]
    assert runs[0]["status"] == Status.OOM.value
    # Two halves, each tried once, no index appears twice.
    assert [r["indices"] for r in runs[1:]] == [[0, 1], [2, 3]]
    seen = [i for run in runs[1:] for i in run["indices"]]
    assert sorted(seen) == [0, 1, 2, 3]
    # Results still bitwise-equal to single inference.
    assert _scores(job) == [card.run([image])[0] for image in images]


def test_single_image_that_still_does_not_fit_becomes_error():
    card = Card(pixel_limit=10_000)
    sched = Scheduler(card, Holder())
    images = [
        make_image(50, 50, seed=0),  # 2500 px, fits alone
        make_image(200, 200, seed=1),  # 40000 px, never fits
        make_image(40, 40, seed=2),  # 1600 px, fits alone
    ]
    job = _job("j", images)
    sched.process(job)

    results = job.ordered_results()
    assert results[0]["status"] == "ok"
    assert results[1]["status"] == "error"
    assert "too large" in results[1]["error"]
    assert results[2]["status"] == "ok"
    # The oversized image must have been attempted alone exactly once.
    alone = [r for r in _runs(sched) if r["indices"] == [1]]
    assert len(alone) == 1 and alone[0]["status"] == Status.OOM.value
    # Fitting images equal single inference.
    assert results[0]["score"] == card.run([images[0]])[0]
    assert results[2]["score"] == card.run([images[2]])[0]


def test_results_preserve_original_order_after_uneven_split():
    # 3 images: whole batch fails, halves are [0,1] and [2].
    card = Card(pixel_limit=2 * 81 * 81)
    sched = Scheduler(card, Holder())
    images = [make_image(81, 81, seed=i) for i in range(3)]
    images[2] = make_image(5, 5, seed=2)  # tiny, but padded to 81x81 in batch
    job = _job("j", images)
    sched.process(job)
    results = job.ordered_results()
    assert [r["index"] for r in results] == [0, 1, 2]
    assert [r["id"] for r in results] == ["i0", "i1", "i2"]
    assert all(r["status"] == "ok" for r in results)


def test_non_memory_failure_reports_images_without_splitting():
    class Boom(Card):
        def run(self, images):  # type: ignore[override]
            raise RuntimeError("simulated kernel crash")

    sched = Scheduler(Boom(pixel_limit=10_000_000), Holder())
    job = _job("j", [make_image(10, 10, seed=i) for i in range(2)])
    sched.process(job)
    assert len(_runs(sched)) == 1
    for result in job.ordered_results():
        assert result["status"] == "error"
        assert "internal" in result["error"] or "kernel crash" in result["error"]


def test_yield_rule_runs_each_waiting_job_once_before_retry():
    # Job A: 4 x 100x100 = 40000 > 30000, so it must split and retry.
    card = Card(pixel_limit=30_000)
    holder = Holder()
    sched = Scheduler(card, holder)

    job_a = _job("A", [make_image(100, 100, seed=i) for i in range(4)], prefix="a")
    job_b = _job("B", [make_image(20, 20, seed=i) for i in range(2)], prefix="b")
    job_c = _job("C", [make_image(20, 20, seed=i + 10) for i in range(2)], prefix="c")
    holder.append(job_b)
    holder.append(job_c)

    sched.process(job_a)

    order = [(r["job_id"], r["indices"], r["status"], r["courtesy"]) for r in _runs(sched)]
    # A whole job fails -> B and C each get exactly one courtesy trial ->
    # then A retries its halves.
    assert order[0] == ("A", [0, 1, 2, 3], Status.OOM.value, False)
    assert order[1][0] == "B" and order[1][3] is True
    assert order[2][0] == "C" and order[2][3] is True
    assert order[3][0] == "A" and order[3][3] is False
    # Each waiting job got exactly one trial.
    assert sum(1 for r in _runs(sched) if r["job_id"] == "B") == 1
    assert sum(1 for r in _runs(sched) if r["job_id"] == "C") == 1
    # B and C already completed, so they are not left in the waiting queue.
    assert holder.items == []


def test_yielded_job_is_completed_if_its_trial_fits():
    card = Card(pixel_limit=30_000)
    holder = Holder()
    sched = Scheduler(card, holder)
    job_a = _job("A", [make_image(100, 100, seed=i) for i in range(4)], prefix="a")
    job_b = _job("B", [make_image(20, 20, seed=i) for i in range(2)], prefix="b")
    holder.append(job_b)
    done = []
    job_b.on_done = done.append

    sched.process(job_a)

    assert [r["status"] for r in job_b.ordered_results()] == ["ok", "ok"]
    assert done == [job_b]


def test_yielded_job_that_also_needs_splitting_is_queued_back():
    # A and B both exceed the limit as whole jobs.
    card = Card(pixel_limit=30_000)
    holder = Holder()
    sched = Scheduler(card, holder)
    job_a = _job("A", [make_image(100, 100, seed=i) for i in range(4)], prefix="a")
    job_b = _job("B", [make_image(100, 100, seed=i) for i in range(4)], prefix="b")
    holder.append(job_b)

    sched.process(job_a)

    runs_b = _runs(sched, "B")
    # B's courtesy trial fails and is split, but it is NOT retried inside A's
    # yield round; it goes back to the waiting queue.
    assert len(runs_b) == 1
    assert runs_b[0]["status"] == Status.OOM.value
    assert holder.items == [job_b]
    assert not job_b.finished()

    # Draining the queue later lets B finish.
    sched.process(holder.drain()[0])
    assert [r["status"] for r in job_b.ordered_results()] == ["ok"] * 4
    assert _scores(job_b) == [
        card.run([job_b.images[i]])[0] for i in range(4)
    ]


def test_single_image_job_too_large_reports_error_without_split():
    card = Card(pixel_limit=100)
    sched = Scheduler(card, Holder())
    job = _job("j", [make_image(50, 50)])
    sched.process(job)
    runs = _runs(sched)
    assert len(runs) == 1 and runs[0]["padded_pixels"] == 2500
    result = job.ordered_results()[0]
    assert result["status"] == "error" and "too large" in result["error"]


def test_empty_job_finishes_without_runs(card: Card):
    sched = Scheduler(card, Holder())
    job = Job("empty", [], [])
    sched.process(job)
    assert _runs(sched) == []
    assert job.ordered_results() == []


@pytest.mark.parametrize("limit", [40_000, 30_000, 20_000, 10_000])
def test_split_scores_always_match_single(limit: int):
    card = Card(pixel_limit=limit)
    sched = Scheduler(card, Holder())
    images = [make_image(60, 60, seed=i) for i in range(8)]
    job = _job("j", images)
    sched.process(job)
    scores = _scores(job)
    expected = [card.run([image])[0] for image in images]
    # Any image that fits alone must have exactly the single-image score.
    for _image, score, want in zip(images, scores, expected, strict=True):
        assert score == want
