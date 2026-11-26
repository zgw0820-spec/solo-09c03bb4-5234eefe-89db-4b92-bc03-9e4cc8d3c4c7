"""Threaded job service: queue, store, and the single-card worker.

One worker thread owns the simulated card, so jobs never run concurrently.
The scheduler's yield rule ("give queued jobs one trial run while a split batch
is being retried") is backed by :class:`JobQueue`, the same structure that
holds submitted-but-not-started jobs.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from enum import StrEnum

from .model import Card
from .scheduler import Job, Scheduler

logger = logging.getLogger("app.service")


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"


@dataclass
class JobState:
    """Public, thread-safe snapshot of a job."""

    job_id: str
    image_ids: list[str]
    status: JobStatus = JobStatus.QUEUED
    results: list[dict] | None = None
    completed: int = 0
    total: int = 0
    submitted_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def as_dict(self) -> dict:
        payload = {
            "job_id": self.job_id,
            "status": self.status.value,
            "total": self.total,
            "completed": self.completed,
            "results": self.results,
            "submitted_at": self.submitted_at,
            "finished_at": self.finished_at,
        }
        if self.results is not None:
            payload["errors"] = sum(1 for r in self.results if r["status"] == "error")
        return payload


class JobQueue:
    """Thread-safe FIFO used both for submissions and courtesy trials.

    Implements the ``WaitingQueue`` protocol expected by the scheduler
    (``drain`` / ``append``).
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._items: deque[Job] = deque()
        self._closed = False

    def append(self, job: Job) -> None:
        with self._cond:
            self._items.append(job)
            self._cond.notify()

    def drain(self) -> list[Job]:
        with self._cond:
            items = list(self._items)
            self._items.clear()
            return items

    def snapshot(self) -> list[Job]:
        """Non-destructive, FIFO-ordered copy of the currently queued jobs."""
        with self._cond:
            return list(self._items)

    def get(self, timeout: float | None = None) -> Job | None:
        """Block until a job is available or the queue is closed."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while not self._items and not self._closed:
                remaining = None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                self._cond.wait(remaining)
            if self._closed and not self._items:
                return None
            if self._items:
                return self._items.popleft()
            return None

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)


class JobService:
    """Owns the card, the queue, the store, and the worker thread."""

    def __init__(self, card: Card) -> None:
        self.card = card
        self.queue = JobQueue()
        self._store: dict[str, JobState] = {}
        self._lock = threading.Lock()
        self._scheduler = Scheduler(card, self.queue)
        self._worker = threading.Thread(
            target=self._run, name="card-worker", daemon=True
        )
        self._started = False

    # -- lifecycle ------------------------------------------------------
    def start(self) -> None:
        if not self._started:
            self._started = True
            self._worker.start()

    def stop(self) -> None:
        self.queue.close()
        if self._started:
            self._worker.join(timeout=5)

    def __enter__(self) -> JobService:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- public API -----------------------------------------------------
    def submit(self, job: Job) -> JobState:
        state = JobState(
            job_id=job.job_id,
            image_ids=list(job.image_ids),
            total=len(job.image_ids),
        )
        with self._lock:
            if job.job_id in self._store:
                raise ValueError(f"duplicate job_id {job.job_id!r}")
            self._store[job.job_id] = state
            # Return a stable accepted snapshot: the worker may mark the live
            # state RUNNING at any moment afterwards, but acceptance itself
            # neither waits for nor observes card execution.
            accepted = replace(state)
        job.on_done = self._on_job_done
        self.queue.append(job)
        logger.info(
            "job %s queued with %d image(s): %s",
            job.job_id,
            len(job.image_ids),
            ",".join(job.image_ids),
        )
        return accepted

    def get(self, job_id: str) -> JobState | None:
        # Return a snapshot so callers never observe a half-updated job while
        # the worker thread is mutating it.
        with self._lock:
            state = self._store.get(job_id)
            return replace(state) if state is not None else None

    def list_jobs(self) -> list[JobState]:
        with self._lock:
            return [replace(state) for state in self._store.values()]

    @property
    def trace(self) -> list[dict]:
        """Execution trace in actual batch order (read-only diagnostic view)."""
        return list(self._scheduler.trace)

    # -- worker ---------------------------------------------------------
    def _run(self) -> None:
        while True:
            job = self.queue.get()
            if job is None:
                return
            self._mark_running(job)
            try:
                self._scheduler.process(job)
            except Exception:
                logger.exception("job %s failed unexpectedly", job.job_id)
                for idx in job.pending_indices():
                    job.record_error(idx, "internal scheduler error")
                self._finish(job)

    def _mark_running(self, job: Job) -> None:
        with self._lock:
            state = self._store.get(job.job_id)
            if state is not None:
                state.status = JobStatus.RUNNING
                state.completed = len(job.results)

    def _on_job_done(self, job: Job) -> None:
        self._finish(job)

    def _finish(self, job: Job) -> None:
        with self._lock:
            state = self._store.get(job.job_id)
            if state is None:
                return
            state.results = job.ordered_results()
            state.completed = len(state.results)
            state.status = JobStatus.DONE
            state.finished_at = time.time()
        logger.info(
            "job %s done: %d image(s), %d error(s)",
            job.job_id,
            state.completed,
            sum(1 for r in state.results if r["status"] == "error"),
        )
