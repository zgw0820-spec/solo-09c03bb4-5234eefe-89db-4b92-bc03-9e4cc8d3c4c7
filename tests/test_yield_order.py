"""Regression tests for the yield-order / late-enqueue rule (让行顺序).

Rule under test:

* At each multi-image over-limit judgment, the jobs already waiting *at that
  moment* each run exactly one batch in queue order, then the failed job's own
  split batch is retried.
* A job enqueued after the batch's eligibility snapshot (which covers the
  over-limit judgment and its card/log callbacks) does **not** join that round
  and therefore cannot jump ahead of the original batch's retry.
* An over-limit courtesy trial is split and queued back; it is not retried in
  the same round.
* A later over-limit judgment takes a fresh snapshot and decides the order
  again from the queue as it stands then.

These are deterministic unit tests plus a threaded non-blocking-submission
check; no real GPU and no wall-clock sleeps beyond event waits.
"""

from __future__ import annotations

import itertools
import threading
import time

from app.model import Card
from app.scheduler import Job, Scheduler, Status
from app.service import JobService
from tests.conftest import make_image

LIMIT = 30_000  # 4*100*100=40000 OOM; a 2-image 100x100 half is 20000 and fits.

_SEED = itertools.count(1000)


class Holder:
    """Same queue fake used by tests/test_scheduler.py."""

    def __init__(self) -> None:
        self.items: list[Job] = []

    def drain(self) -> list[Job]:
        items, self.items = self.items, []
        return items

    def append(self, job: Job) -> None:
        self.items.append(job)


def _job(job_id: str, count: int = 4, size: int = 100) -> Job:
    return Job(
        job_id,
        [make_image(size, size, seed=next(_SEED)) for _ in range(count)],
        [f"{job_id}-{i}" for i in range(count)],
    )


def _order(sched: Scheduler) -> list[tuple]:
    return [(r["job_id"], tuple(r["indices"]), r["status"], r["courtesy"]) for r in sched.trace]


class _LateAfterOom(Scheduler):
    """Enqueues ``late`` immediately after A's whole batch is judged OOM."""

    def __init__(self, *args, late: Job, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._late = late

    def _run_batch(self, job, indices, depth, courtesy):
        outcome, run = super()._run_batch(job, indices, depth, courtesy)
        if (
            not courtesy
            and job.job_id == "A"
            and indices == list(range(4))
            and outcome.status is Status.OOM
        ):
            self.waiting.append(self._late)
        return outcome, run


def test_late_job_after_oom_does_not_jump_before_original_retry():
    holder = Holder()
    holder.append(_job("B", count=2, size=20))
    late = _job("L", count=1, size=10)
    sched = _LateAfterOom(Card(LIMIT), holder, late=late)

    sched.process(_job("A"))

    order = _order(sched)
    ids = [row[0] for row in order]
    # A whole OOM -> B's single courtesy trial -> A retries its first half.
    assert order[0][:3] == ("A", (0, 1, 2, 3), Status.OOM.value)
    assert order[1][0] == "B" and order[1][3] is True
    assert order[2][0] == "A" and order[2][3] is False and order[2][1] == (0, 1)
    # The late job never appears in A's processing and stays queued.
    assert "L" not in ids
    assert [j.job_id for j in holder.items] == ["L"]

    # It is not lost: claiming the queue afterwards runs it normally.
    leftover = holder.drain()
    assert [j.job_id for j in leftover] == ["L"]
    sched.process(leftover[0])
    assert late.finished()
    assert [r["status"] for r in late.ordered_results()] == ["ok"]


def test_late_job_enqueued_by_cost_hook_still_misses_round():
    class CostHookCard(Card):
        def __init__(self, *args, on_first_cost, **kwargs):
            super().__init__(*args, **kwargs)
            self._on_first_cost = on_first_cost
            self._calls = 0

        def batch_cost(self, images):
            self._calls += 1
            if self._calls == 1:
                self._on_first_cost()
            return super().batch_cost(images)

    holder = Holder()
    holder.append(_job("B", count=2, size=20))
    late = _job("L", count=1, size=10)
    card = CostHookCard(LIMIT, on_first_cost=lambda: holder.append(late))
    sched = Scheduler(card, holder)

    sched.process(_job("A"))

    ids = [r["job_id"] for r in sched.trace]
    assert ids[:3] == ["A", "B", "A"]
    assert "L" not in ids
    assert [j.job_id for j in holder.items] == ["L"]


def test_queue_order_is_b_then_c_for_waiting_jobs():
    holder = Holder()
    holder.append(_job("B", count=2, size=20))
    holder.append(_job("C", count=3, size=15))
    sched = Scheduler(Card(LIMIT), holder)

    sched.process(_job("A"))

    first_trials = [r for r in sched.trace if r["courtesy"]]
    assert [r["job_id"] for r in first_trials[:2]] == ["B", "C"]
    assert all(len([r for r in sched.trace if r["job_id"] == jid]) == 1 for jid in "BC")
    assert holder.items == []


def test_each_oom_redecides_yield_set_from_current_queue():
    # A has 8 images: whole [0..7] OOMs then the [0..3] half OOMs again.
    holder = Holder()
    holder.append(_job("B", count=2, size=20))
    late = _job("L", count=1, size=10)
    sched = _LateAfterOom8(Card(LIMIT), holder, late=late)

    sched.process(_job("A", count=8))

    order = _order(sched)
    ids = [row[0] for row in order]
    # Judgment #1: only B in the queue -> B courtesy, then A retries [0..3].
    assert ids[0:2] == ["A", "B"]
    assert order[2][0:3] == ("A", (0, 1, 2, 3), Status.OOM.value)
    # Judgment #2: L is queued by now -> fresh decision gives L one trial
    # before A retries the [0,1] split.
    assert order[3][0] == "L" and order[3][3] is True
    assert order[4][0] == "A" and order[4][1] == (0, 1) and order[4][3] is False
    assert ids.count("L") == 1


class _LateAfterOom8(Scheduler):
    def __init__(self, *args, late: Job, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._late = late

    def _run_batch(self, job, indices, depth, courtesy):
        outcome, run = super()._run_batch(job, indices, depth, courtesy)
        if (
            not courtesy
            and job.job_id == "A"
            and indices == list(range(8))
            and outcome.status is Status.OOM
        ):
            self.waiting.append(self._late)
        return outcome, run


def test_job_enqueued_during_courtesy_trial_is_not_tried_in_that_round():
    holder = Holder()
    late = _job("L", count=1, size=10)

    class AppendDuringBCard(Card):
        def run(self, images):
            # B's courtesy batch fits, so run() is invoked; enqueue L now.
            if len(images) == 2 and not getattr(self, "_fired", False):
                self._fired = True
                holder.append(late)
            return super().run(images)

    holder.append(_job("B", count=2, size=20))
    sched = Scheduler(AppendDuringBCard(LIMIT), holder)
    sched.process(_job("A"))

    ids = [r["job_id"] for r in sched.trace]
    # Round iterates the fixed [B]; L is not tried before A's retry.
    assert ids[:3] == ["A", "B", "A"]
    assert "L" not in ids
    # B finished and is gone; L remains queued.
    assert [j.job_id for j in holder.items] == ["L"]


def test_courtesy_oom_is_split_and_queued_back_for_later_only():
    holder = Holder()
    big_b = _job("B", count=4, size=100)
    holder.append(big_b)
    sched = Scheduler(Card(LIMIT), holder)

    sched.process(_job("A"))

    b_runs = [r for r in sched.trace if r["job_id"] == "B"]
    assert len(b_runs) == 1
    assert b_runs[0]["status"] == Status.OOM.value
    assert holder.items == [big_b]
    assert not big_b.finished()

    sched.process(holder.drain()[0])
    assert [r["status"] for r in big_b.ordered_results()] == ["ok"] * 4


# --------------------------------------------------------------------------- #
# Threaded service: submission must never wait for the card / a yield round.
# --------------------------------------------------------------------------- #


def _wait_for(predicate, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


def test_submit_returns_immediately_while_card_is_blocked():
    entered = threading.Event()
    release = threading.Event()

    class GatedCard(Card):
        def run(self, images):  # type: ignore[override]
            entered.set()
            release.wait(5)
            return super().run(images)

    service = JobService(GatedCard(10_000_000))
    try:
        service.start()
        service.submit(_job("G", count=1, size=20))
        assert entered.wait(5), "gated batch never started"

        started = time.monotonic()
        service.submit(_job("Q", count=1, size=10))
        elapsed = time.monotonic() - started
        assert elapsed < 1.0, f"submit blocked for {elapsed:.3f}s"
    finally:
        release.set()
        service.stop()


def test_threaded_service_late_job_keeps_original_retry_first():
    service = JobService(Card(LIMIT))
    late = _job("L", count=1, size=10)

    class HookedScheduler(Scheduler):
        def _run_batch(self, job, indices, depth, courtesy):
            outcome, run = super()._run_batch(job, indices, depth, courtesy)
            if (
                not courtesy
                and job.job_id == "A"
                and indices == [0, 1, 2, 3]
                and outcome.status is Status.OOM
            ):
                service.submit(late)
            return outcome, run

    service._scheduler = HookedScheduler(service.card, service.queue)
    job_a = _job("A")
    job_b = _job("B", count=2, size=20)
    service.submit(job_a)
    service.submit(job_b)
    service.start()
    try:
        _wait_for(lambda: service.get("A").status.value == "done")
        _wait_for(lambda: service.get("B").status.value == "done")
        _wait_for(lambda: service.get("L").status.value == "done")

        ids = [r["job_id"] for r in service.trace]
        assert ids[0] == "A"
        assert ids[1] == "B"  # only the pre-queued waiter in round 1
        assert ids[2] == "A" and service.trace[2]["indices"] == [0, 1]
        assert "L" not in ids[:3]
        # L still runs exactly once, afterwards, and keeps its result.
        assert ids.count("L") == 1
        assert [r["status"] for r in service.get("A").results] == ["ok"] * 4
        assert [r["status"] for r in service.get("L").results] == ["ok"]
    finally:
        service.stop()
