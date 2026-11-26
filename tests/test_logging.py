"""Execution log must record job id, image ids and batch result, in order."""

from __future__ import annotations

import logging

from app.model import Card
from app.scheduler import Job, Scheduler
from tests.conftest import make_image


class Holder:
    def __init__(self):
        self.items = []

    def drain(self):
        items, self.items = self.items, []
        return items

    def append(self, job):
        self.items.append(job)


def test_execution_log_records_job_images_and_result_in_order(caplog):
    card = Card(pixel_limit=30_000)
    sched = Scheduler(card, Holder())
    job = Job(
        "J-42",
        [make_image(100, 100, seed=i) for i in range(4)],
        [f"img{i}" for i in range(4)],
    )

    caplog.set_level(logging.INFO, logger="app.executions")
    sched.process(job)

    records = [r for r in caplog.records if r.name == "app.executions"]
    assert len(records) == 3  # whole batch, then two halves
    first = records[0].getMessage()
    assert "job=J-42" in first
    assert "img0,img1,img2,img3" in first
    assert "result=out_of_memory" in first
    # The halves follow in execution order.
    assert "img0,img1" in records[1].getMessage()
    assert "result=ok" in records[1].getMessage()
    assert "img2,img3" in records[2].getMessage()
    assert "result=ok" in records[2].getMessage()
    # Log order matches the recorded execution trace.
    assert [r.getMessage().split("job=")[1].split()[0] for r in records] == [
        t["job_id"] for t in sched.trace
    ]
