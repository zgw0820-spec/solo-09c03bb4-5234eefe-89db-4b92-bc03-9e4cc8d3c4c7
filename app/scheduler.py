"""Batch scheduling for the simulated single card.

The scheduler is pure orchestration: it decides *which* images run together and
in what order, and delegates inference to a callback.  That keeps the tricky
semantics (splitting, yielding, ordering) testable without HTTP or threads.

Required semantics
------------------
1. Every job is first tried as one whole batch.  The batch is padded to
   ``n * max_h * max_w`` pixels; if that padded count exceeds the card limit
   the *whole batch* fails with out-of-memory before any image is scored.
2. A failed batch is split in half and retried.  Images that already have a
   score are never inferred again.
3. Only an image that has been tried *alone* and still does not fit is
   reported as an error.
4. When a multi-image batch is judged over limit, the jobs that were already
   waiting for *that judgment* each get exactly one trial run, in queue
   order; then the failed job retries its own split batch.  The waiting set
   is snapshotted before the batch is judged, so a job enqueued after the
   over-limit judgment (including from a card/logging callback) cannot join
   the round it missed.  Every later over-limit judgment takes a fresh
   snapshot and decides the order again.  (The "yield" rule.)
5. Each job yields per-image results in the original image order.
6. A batched score is bitwise identical to single-image inference (guaranteed
   by :class:`app.model.Card`, and asserted by the tests).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

import numpy as np

from .model import Card, OutOfMemoryError

logger = logging.getLogger("app.executions")


class Status(StrEnum):
    OK = "ok"
    OOM = "out_of_memory"
    ERROR = "error"


@dataclass
class Execution:
    """Outcome of one batch attempt."""

    status: Status
    scores: list[float] | None = None
    error: str | None = None


@dataclass
class ImageResult:
    """Final per-image outcome."""

    index: int
    image_id: str
    status: Status
    score: float | None = None
    error: str | None = None

    def as_dict(self) -> dict:
        if self.status is Status.OK:
            return {
                "index": self.index,
                "id": self.image_id,
                "status": "ok",
                "score": self.score,
            }
        return {
            "index": self.index,
            "id": self.image_id,
            "status": "error",
            "error": self.error,
        }


@dataclass
class Job:
    """An ordered list of grayscale images plus accumulated results."""

    job_id: str
    images: Sequence[np.ndarray]
    image_ids: Sequence[str]
    on_done: Callable[[Job], None] | None = field(default=None, repr=False)
    results: dict[int, ImageResult] = field(default_factory=dict)
    _stack: list[tuple[list[int], int]] = field(default_factory=list, repr=False)
    _done: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.images) != len(self.image_ids):
            raise ValueError("images and image_ids must have equal length")
        if not self._stack:
            # LIFO stack of (indices, depth).  The whole job is tried first.
            self._stack.append((list(range(len(self.images))), 1))

    # -- scheduling primitives -----------------------------------------
    def next_batch(self) -> tuple[list[int], int] | None:
        while self._stack:
            indices, depth = self._stack.pop()
            indices = [i for i in indices if i not in self.results]
            if indices:
                return indices, depth
        return None

    def push_batches(self, batches: Iterable[list[int]], depth: int) -> None:
        # Reverse so the first half is attempted first (stable ordering).
        for batch in reversed(list(batches)):
            self._stack.append((list(batch), depth))

    # -- results --------------------------------------------------------
    def record_scores(self, indices: Sequence[int], scores: Sequence[float]) -> None:
        if len(indices) != len(scores):
            raise ValueError("index/score length mismatch")
        for idx, score in zip(indices, scores, strict=True):
            self.results[idx] = ImageResult(
                index=idx,
                image_id=self.image_ids[idx],
                status=Status.OK,
                score=float(score),
            )

    def record_error(self, index: int, error: str, status: Status = Status.ERROR) -> None:
        self.results[index] = ImageResult(
            index=index,
            image_id=self.image_ids[index],
            status=status,
            error=error,
        )

    def ordered_results(self) -> list[dict]:
        return [self.results[i].as_dict() for i in range(len(self.images))]

    def pending_indices(self) -> list[int]:
        return [i for i in range(len(self.images)) if i not in self.results]

    def finished(self) -> bool:
        return len(self.results) == len(self.images)


@dataclass(frozen=True)
class Run:
    """A concrete batch the card is asked to execute."""

    job_id: str
    indices: tuple[int, ...]
    image_ids: tuple[str, ...]
    images: tuple[np.ndarray, ...]
    padded_pixels: int
    depth: int
    courtesy: bool = False

    @property
    def size(self) -> int:
        return len(self.indices)


class WaitingQueue(Protocol):
    """Jobs that are queued but not yet started."""

    def drain(self) -> list[Job]:
        """Atomically remove and return every currently waiting job, FIFO."""
        ...

    def append(self, job: Job) -> None: ...

    # Queues may additionally implement a non-destructive ``snapshot()`` that
    # returns the currently queued jobs without removing them.  The scheduler
    # uses it when available to pin the yield set before judging a batch.


def _halves(indices: Sequence[int]) -> list[list[int]]:
    """Split a failed batch in half; a single image cannot be split."""
    if len(indices) <= 1:
        return [list(indices)]
    mid = len(indices) // 2
    return [list(indices[:mid]), list(indices[mid:])]


def _oom_message(padded: int, limit: int) -> str:
    return f"out of memory: padded batch needs {padded} px, card limit is {limit} px"


class Scheduler:
    """Runs jobs on one simulated card, honouring the yield rule."""

    def __init__(self, card: Card, waiting: WaitingQueue) -> None:
        self.card = card
        self.waiting = waiting
        # Execution trace in actual execution order (useful for tests/debug).
        self.trace: list[dict] = []

    # -- one batch attempt (no scheduling side effects) ----------------
    def _run_batch(
        self, job: Job, indices: list[int], depth: int, courtesy: bool
    ) -> tuple[Execution, Run]:
        images = tuple(job.images[i] for i in indices)
        run = Run(
            job_id=job.job_id,
            indices=tuple(indices),
            image_ids=tuple(job.image_ids[i] for i in indices),
            images=images,
            padded_pixels=self.card.batch_cost(images),
            depth=depth,
            courtesy=courtesy,
        )
        if run.padded_pixels > self.card.pixel_limit:
            outcome = Execution(
                status=Status.OOM,
                error=_oom_message(run.padded_pixels, self.card.pixel_limit),
            )
        else:
            try:
                outcome = Execution(status=Status.OK, scores=self.card.run(images))
            except OutOfMemoryError as exc:  # defensive; checked above
                outcome = Execution(status=Status.OOM, error=str(exc))
            except Exception as exc:
                outcome = Execution(status=Status.ERROR, error=f"inference failed: {exc}")

        record = {
            "job_id": run.job_id,
            "image_ids": list(run.image_ids),
            "indices": list(run.indices),
            "size": run.size,
            "padded_pixels": run.padded_pixels,
            "depth": depth,
            "courtesy": courtesy,
            "status": outcome.status.value,
            "error": outcome.error,
            "scores": outcome.scores,
        }
        self.trace.append(record)
        logger.info(
            "batch job=%s images=%s size=%d padded_px=%d depth=%d courtesy=%s "
            "result=%s%s",
            run.job_id,
            ",".join(run.image_ids),
            run.size,
            run.padded_pixels,
            depth,
            courtesy,
            outcome.status.value,
            f" error={outcome.error}" if outcome.error else "",
        )
        return outcome, run

    def _apply(self, job: Job, indices: list[int], run: Run, outcome: Execution) -> bool:
        """Record an outcome. Return True if the batch was split for retry."""
        if outcome.status is Status.OK:
            job.record_scores(indices, outcome.scores or [])
            return False
        if outcome.status is Status.OOM and len(indices) > 1:
            job.push_batches(_halves(indices), depth=run.depth + 1)
            return True
        if outcome.status is Status.OOM:
            idx = indices[0]
            job.record_error(
                idx,
                f"image too large: padded batch needs "
                f"{run.padded_pixels} px, card limit is {self.card.pixel_limit} px",
                status=Status.OOM,
            )
            return False
        # Non-memory failure poisons every image in the batch; splitting will
        # not help, so report them all.
        message = outcome.error or "inference failed"
        for idx in indices:
            job.record_error(idx, message)
        return False

    # -- yield rule -----------------------------------------------------
    def _waiting_identities(self) -> set[int] | None:
        """Identity set of the jobs currently waiting, without removing them.

        Returns ``None`` when the queue cannot be inspected non-destructively;
        in that case the list returned by the next :meth:`drain` is treated as
        authoritative.  Object identity (not dataclass equality) is used
        because jobs contain NumPy arrays whose ``==`` is ambiguous.
        """
        queue = self.waiting
        try:
            # The test-fake convention is a plain ``.items`` list; accept the
            # other concrete containers too.  An ``items()`` *method* (mapping
            # style) is deliberately not called: it is not the job list.
            items = getattr(queue, "items", None)
            if isinstance(items, (list, tuple, set, frozenset)):
                return {id(job) for job in items}
            snapshot = getattr(queue, "snapshot", None)
            if callable(snapshot):
                return {id(job) for job in snapshot()}
        except Exception:  # pragma: no cover - defensive against custom fakes
            logger.debug("waiting queue snapshot unavailable", exc_info=True)
        return None

    def _claim_yield_set(
        self, eligible: set[int] | None
    ) -> tuple[list[Job], list[Job]]:
        """Atomically claim the queue at an over-limit judgment.

        Returns ``(yield_jobs, late_jobs)``.  ``yield_jobs`` are exactly the
        jobs that had already been queued when the batch attempt started (or
        every drained job when no snapshot is available); ``late_jobs`` were
        enqueued afterwards and are immediately put back so they are not lost
        and do not take part in this round.
        """
        claimed = self.waiting.drain()
        if eligible is None:
            return claimed, []
        yield_jobs = [job for job in claimed if id(job) in eligible]
        late_jobs = [job for job in claimed if id(job) not in eligible]
        for job in late_jobs:
            self.waiting.append(job)
        return yield_jobs, late_jobs

    def _yield_round(self, waiters: Sequence[Job] | None = None) -> None:
        """Give each job in this round exactly one trial run.

        When ``waiters`` is omitted the whole current queue is claimed, which
        keeps this helper usable on its own.  Courtesy runs never yield
        recursively and never run more than one batch per job here; an
        over-limit courtesy batch is split and queued back for later.
        """
        others = list(waiters) if waiters is not None else self.waiting.drain()
        for other in others:
            if other.finished():
                continue
            item = other.next_batch()
            if item is None:
                continue
            indices, depth = item
            outcome, run = self._run_batch(other, indices, depth, courtesy=True)
            # Courtesy runs never yield recursively; just record/split.
            self._apply(other, indices, run, outcome)
        for other in others:
            if other.finished():
                self._finish(other)
            else:
                self.waiting.append(other)

    def _finish(self, job: Job) -> None:
        if job._done:
            return
        job._done = True
        if job.on_done is not None:
            job.on_done(job)

    # -- active job -----------------------------------------------------
    def process(self, job: Job) -> None:
        """Drive one active job to completion (yielding to waiting jobs)."""
        while True:
            item = job.next_batch()
            if item is None:
                break
            indices, depth = item
            # Pin the set of jobs allowed in this batch's yield round before
            # judging/running it.  Anything enqueued after this point (the
            # over-limit judgment and its card/log callbacks) is "late" for
            # this round and cannot jump ahead of the batch's retry.
            eligible = self._waiting_identities()
            outcome, run = self._run_batch(job, indices, depth, courtesy=False)
            split = self._apply(job, indices, run, outcome)
            if split:
                yield_jobs, _late = self._claim_yield_set(eligible)
                self._yield_round(yield_jobs)
        self._finish(job)
