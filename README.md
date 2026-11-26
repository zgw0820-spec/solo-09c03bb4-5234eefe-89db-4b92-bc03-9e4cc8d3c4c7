# Grayscale crop re-scoring service

A small FastAPI service that re-scores batches of grayscale crops on a
**simulated single card**. NumPy implements a fixed-weight convolutional model
locally; there is no GPU. The interesting part is the scheduling: a job that
does not fit in one inference is split and retried, images already scored are
never inferred twice, and a queued job gets a courtesy trial while another job
is waiting to retry.

## Behaviour (matches the spec)

1. **Whole-batch trial.** Each job is first tried as a single batch. The batch
   is padded to `n_images × max_height × max_width` pixels. If the padded
   count exceeds the configurable limit (`PIXEL_LIMIT`), the whole batch fails
   with *out of memory* before any image in it is scored.
2. **Split and retry.** A failed batch is split in half and retried. Images
   that already have a score are never re-inferred.
3. **Per-image error only when alone.** An image is reported as an error only
   after it has been tried *on its own* and still exceeds the limit.
4. **Yield rule (让行).** Whenever a multi-image batch is judged over limit,
   the jobs that were already waiting *for that judgment* each get exactly
   one trial run, in queue order; then the failed job retries its own split
   batch. The yield set is pinned before the batch is judged, so a job
   enqueued afterwards (even from a card/logging callback during the OOM
   report) does **not** join that round and cannot jump ahead of the original
   retry; it stays queued. An over-limit courtesy trial is split as usual and
   queued back for later — it is not retried inside the same round. Each later
   over-limit judgment takes a fresh snapshot and re-decides the order from
   the queue as it stands then. `POST /jobs` only takes short locks, so
   accepting a job never blocks on inference or on a yield round.
5. **Original order.** Results are returned per image, in submission order.
   Each entry is either `{"status":"ok","score":...}` or
   `{"status":"error","error":...}`.
6. **Score equality.** A batched score is **bitwise identical** to scoring the
   same image alone. This is enforced by construction (see *Model* below) and
   asserted by tests.
7. **Execution log.** Every batch that actually runs is logged, in execution
   order, with the job id, the image ids, batch size, padded pixels, depth,
   courtesy flag, and result.

## Requirements

- Docker and Docker Compose (to run as shipped), **or**
- Python 3.11+ to run locally.

## Run with Docker Compose

```bash
docker compose up --build
# service listens on http://localhost:8000
```

`PIXEL_LIMIT` is the simulated card budget in padded pixels. Lower it to force
splitting; the Compose default is `4000000`.

## Run locally

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## API

| Method | Path            | Purpose                                   |
|--------|-----------------|-------------------------------------------|
| GET    | `/health`       | Liveness and configured pixel limit       |
| POST   | `/jobs`         | Submit a job (multipart) — `202 Accepted` |
| GET    | `/jobs/{id}`    | Poll one job's per-image results          |
| GET    | `/jobs`         | List all jobs                             |

Submit a job as `multipart/form-data` with one or more `images` file parts and
an optional `job_id`. Filenames become image ids; duplicate filenames are made
unique (`crop.png`, `crop.png#2`, ...). Images are converted to 8-bit
grayscale. Interactive docs are at `/docs`.

### Quick sample

```bash
# 1. Generate sample crops (PNGs of varied sizes)
python samples/make_crops.py samples/crops --count 6

# 2. Submit them as one job and poll until done
BASE_URL=http://localhost:8000 samples/call_api.sh samples/crops
```

`curl` equivalent:

```bash
curl -sS -X POST http://localhost:8000/jobs \
  -F job_id=demo \
  -F images=@samples/crops/crop_000.png \
  -F images=@samples/crops/crop_001.png
# {"job_id":"demo","status":"queued","total":2,"poll_url":"/jobs/demo"}

curl -sS http://localhost:8000/jobs/demo
```

A finished job looks like:

```json
{
  "job_id": "demo",
  "status": "done",
  "total": 3,
  "completed": 3,
  "errors": 1,
  "results": [
    {"index": 0, "id": "crop_000.png", "status": "ok", "score": 0.4320, "error": null},
    {"index": 1, "id": "crop_001.png", "status": "error", "score": null,
     "error": "image too large: padded batch needs 810000 px, card limit is 400000 px"},
    {"index": 2, "id": "crop_002.png", "status": "ok", "score": 0.4411, "error": null}
  ]
}
```

## Model

`app/model.py` builds fixed weights from a seed at start-up and runs two 3×3
convolutions, global-average pooling over each image's own region, a small MLP,
and a sigmoid. Scores are deterministic and lie in `(0, 1)`.

Batched and single-image scores are bitwise equal because:

- the convolution uses `einsum(optimize=False)` with a fixed tap order, so
  batched and single runs share the same floating-point reduction order
  (a BLAS matmul could pick different kernels per shape);
- activations outside each image's own `h × w` region are zeroed between
  layers, so padding and neighbouring batch rows cannot influence a score.

`tests/test_model.py` checks equality exactly (not approximately) across random
batch groupings and orderings.

## Scheduling internals

- `app/scheduler.py` is pure orchestration. `Scheduler` owns the split/yield
  state machine and records an execution `trace`. Before each active batch it
  pins the identities of the currently queued jobs; on a multi-image OOM it
  atomically claims the queue (`drain`) and keeps only those pinned jobs as
  that judgment's fixed yield round, putting any later arrivals back.
- `app/service.py` owns one worker thread (the single card), the FIFO
  submission queue, and the in-memory job store. The same FIFO is the
  scheduler's waiting queue, which is what makes the yield rule work.
  `JobQueue.snapshot()` is a non-destructive, locked copy used to pin the
  yield set; locks are never held while the card runs, so submissions stay
  immediate.
- Jobs are best-effort held in memory; there is no persistence (see
  *Not done*).

## Tests

```bash
pip install pytest httpx2
pytest
```

The suite covers: exact batch/single score equality, split behaviour, ordering,
per-image errors for oversized images, the yield rule (unit and end-to-end
through the worker thread), log ordering, and HTTP-level behaviour including
grayscale conversion and request validation.

`tests/test_yield_order.py` is the focused regression suite for the corrected
让行顺序: a job enqueued after an OOM judgment (via a scheduler, card-cost, or
logging seam) cannot join that round or jump the original retry; queue order is
B then C; an over-limit courtesy trial is split and requeued once; a later OOM
re-decides from the then-current queue; and `submit()` returns immediately
while the card is blocked.

### Watch the yield order over HTTP

Run a low-budget instance so ordinary crops split, then submit a big job and
immediately a small one and query both:

```bash
PIXEL_LIMIT=30000 uvicorn app.main:app --port 8001
# terminal 2:
curl -sS -X POST http://localhost:8001/jobs -F job_id=big \
  -F images=@samples/crops/crop_000.png   # repeat -F images=@... for many images
curl -sS -X POST http://localhost:8001/jobs -F job_id=small \
  -F images=@path/a.png -F images=@path/b.png
curl -sS http://localhost:8001/jobs/big
curl -sS http://localhost:8001/jobs/small
```

The server's batch log shows the rule in execution order, e.g.:

```text
batch job=big   size=24 ... courtesy=False result=out_of_memory
...
batch job=big   size=6  ... courtesy=False result=out_of_memory
batch job=small size=2  ... courtesy=True  result=ok
batch job=big   size=3  ... courtesy=False result=ok
```

`courtesy=True` marks the one trial granted to a waiting job; the original job
then continues its split retries. The exact late-enqueue ordering is timing
independent only in the pytest regression suite.

## Not done / limitations

- **No Docker daemon in the delivery environment**, so `docker compose up
  --build` could not actually be launched here (no `docker` socket/runtime and
  unprivileged nesting). `docker-compose.yml` was validated with the real
  Compose v2 parser (`docker compose config`), and the image's exact runtime
  command was run and exercised locally with
  `PIXEL_LIMIT=... python -m uvicorn app.main:app --host 0.0.0.0 --port 8000`
  plus the curl/`samples/call_api.sh` flows. A real `up --build` on a host
  with Docker remains an unrun check.
- Job state is in-memory; restarting the service loses submitted jobs.
- No authentication, rate limiting, or request cancellation.
- The model is a deterministic stand-in for a real network, not a trained or
  accurate classifier; scores are not meaningful predictions.
- A single image larger than `PIXEL_LIMIT` is always reported as an error by
  design; there is no per-image down-scaling fallback.
