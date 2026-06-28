# Distributed AI Inference Engine

A production-style backend system: users submit AI inference tasks, jobs are
queued in Redis, a pool of worker processes runs the actual model inference
in parallel, and results are persisted in PostgreSQL and retrievable by job
ID. Built to demonstrate distributed systems, concurrency/multiprocessing,
and ML serving — not just calling a model in a script.

## Architecture

```
                 ┌─────────────┐
   POST /submit  │   FastAPI   │  GET /result/{id}
  ──────────────▶│  (main.py)  │◀──────────────────
                 └──────┬──────┘
                         │ 1. write job row (status=pending)
                         │ 2. push job_id
                         ▼
                 ┌─────────────┐        ┌──────────────┐
                 │    Redis    │        │  PostgreSQL  │
                 │ (job queue) │        │ (jobs table) │
                 └──────┬──────┘        └──────▲───────┘
                         │ BRPOP                │ status/result
           ┌─────────────┼─────────────┐        │ updates
           ▼             ▼             ▼        │
       ┌────────┐   ┌────────┐    ┌────────┐    │
       │worker 0│   │worker 1│ …  │worker N│────┘
       └────────┘   └────────┘    └────────┘
       (separate OS processes, each with its own
        warm copy of whichever HF models it's used)

       ┌──────────┐
       │  reaper  │  scans for jobs stuck in "processing"
       └──────────┘  (crashed worker) → requeues them

       ┌─────────────┐
       │ supervisor  │  (run_workers.py) restarts any worker
       └─────────────┘  process that dies
```

**Key design decision**: the API process and the worker pool are fully
decoupled. `main.py` never imports a single HF model — its only jobs are
validate input, write to Postgres, push to Redis, and return. That's why
`/submit` responds in milliseconds regardless of how long the actual
inference takes. All GPU/CPU-heavy work lives in `worker.py`, which can be
scaled (more processes) completely independently of the API server.

## Request lifecycle

1. `POST /submit {task_type, input}` → server creates a job row
   (`status=pending`) in Postgres, pushes `job_id` onto a Redis list, and
   returns immediately.
2. A worker process (blocked on `BRPOP`) picks up the `job_id`, looks up the
   job in Postgres, sets `status=processing`, and runs inference.
3. On success → `status=completed` + result written to Postgres. On
   exception → retried up to 3 times (requeued), then `status=failed`.
4. If the worker process dies outright mid-job (crash, OOM, `kill -9`), the
   job is left in `processing`. A separate **reaper** loop detects jobs
   stuck in `processing` for >30s and requeues them. A separate
   **supervisor** loop detects the dead worker process and restarts it.
5. `GET /result/{job_id}` → reads current state from Postgres.

## The 4 models

| Task | Model |
|---|---|
| Sentiment analysis | `distilbert-base-uncased-finetuned-sst-2-english` |
| Text summarization | `facebook/bart-large-cnn` |
| Image classification | `google/vit-base-patch16-224` |
| Object detection | `facebook/detr-resnet-50` |

## Files

| File | Role |
|---|---|
| `main.py` | FastAPI server — `/submit`, `/result/{id}`, `/stats`, `/workers`, `/ui` |
| `database.py` | SQLAlchemy engine/session + `Job` model (Postgres) |
| `models.py` | Loads HF pipelines, runs inference for all 4 task types |
| `queue_manager.py` | Redis queue (push/pop) + worker heartbeat tracking |
| `worker.py` | Single worker process: pull job → infer → write result, with retry-on-failure |
| `reaper.py` | Detects jobs stuck in `processing` (crashed worker) and requeues them |
| `run_workers.py` | Supervisor: spawns N worker processes + the reaper, restarts dead ones |
| `benchmark.py` | asyncio/httpx load-test script: throughput + latency under concurrent load |
| `static/index.html` | No-build browser UI: submit jobs, see results, live queue/worker dashboard |

## Running it

Requires Postgres and Redis running locally (see `database.py` /
`queue_manager.py` for connection settings — defaults assume a local
Postgres role `inference_app` / db `inference_engine`, and Redis on
`localhost:6379`).

```bash
python3.13 -m venv venv
./venv/bin/pip install -r requirements.txt

# terminal 1 — API server
./venv/bin/uvicorn main:app --port 8000

# terminal 2 — worker pool (N worker processes + reaper + supervisor)
./venv/bin/python run_workers.py 8
```

Open **http://localhost:8000/ui/** — submit a task, watch the live
dashboard show queue depth and worker status (green = idle, orange = busy,
grey = dead).

Run the benchmark:
```bash
./venv/bin/python benchmark.py --requests 500 --task sentiment
```

## Benchmark results & what they actually taught me

I set out to reproduce the classic "N workers = N× speedup" story. Getting
there required debugging three separate, real bottlenecks — which ended up
being more useful than the clean number I originally wanted.

**Attempt 1**: 1 worker vs 8 workers, sentiment task, 500 requests — *no
difference in throughput*. Investigation showed three independent caps,
each masking the next:

1. **PyTorch's intra-op threading.** By default a single inference call
   spreads itself across all CPU cores. One worker process was already
   saturating all 12 cores by itself — adding 7 more processes had nothing
   left to parallelize across. Fixed with `torch.set_num_threads(1)` in
   each worker, so each process claims exactly one core.
2. **Starlette's default thread pool (40 threads).** `/submit` and
   `/result` are sync endpoints, run via a thread pool since the DB driver
   (psycopg2) is blocking. With hundreds of concurrent benchmark clients
   polling `/result`, the *API process* — not the workers — became the
   bottleneck. Fixed by raising the thread pool limit and the SQLAlchemy
   connection pool size.
3. **The benchmark's own poll interval.** Sentiment inference finishes in
   ~6ms. A 100ms poll interval was measuring how fast my benchmark client
   could poll, not how fast the system processed jobs. Fixed by polling
   every 10ms.

After these fixes, isolating raw processing (bypassing benchmark polling
overhead entirely) showed the worker pool draining 300–500 sentiment jobs
in **under 1 second** — meaning at that load the system was never actually
CPU-bound, so 1 vs 8 workers correctly show no difference: there's nothing
queued to parallelize.

**Attempt 2**: switched to summarization (BART-large, ~1.24s per call —
genuinely CPU-bound, unlike sentiment), 40 requests:

| | 1 worker | 8 workers |
|---|---|---|
| Wall time | 34.97s | 21.66s |
| Throughput | 1.14 req/sec | 1.85 req/sec |
| Avg latency | 18.9s | 13.4s |

A real ~1.6× speedup — but nowhere near 8×. Checked `sysctl` and found this
Mac has **8 performance + 4 efficiency cores**, not 12 uniform cores, and
`top` showed **23GB of 24GB RAM in use** with active memory compression once
8 processes each loaded their own ~1.6GB copy of BART-large. The bottleneck
had shifted from CPU availability to memory bandwidth/pressure on a single
machine.

**Takeaway**: multiprocessing speedup on one laptop is bounded by that
laptop's core count and shared memory bandwidth — it is not the same as
horizontal scaling across separate machines/containers, where each worker
would get its own dedicated cores and memory and scaling would be much
closer to linear. This distinction (single-node multiprocessing vs.
true distributed scaling) is the actual point of the project.

## Reliability: retry + crash recovery

Verified live by submitting a job, identifying which worker picked it up
(via `/workers`), and `kill -9`-ing that process mid-inference:

1. Job left stuck in `status=processing`.
2. Reaper detected it as stale (~6s in the test, 30s in production config)
   and requeued it (`retry_count` incremented).
3. A different, healthy worker picked it up and completed it.
4. The supervisor independently noticed the dead process and spawned a
   replacement — pool back to full strength with no manual intervention.

Two distinct failure modes, two distinct fixes: an inference-level
exception (model throws but process survives) is retried inside
`worker.py` itself; a process-level death (the process is gone) is
recovered externally by the reaper (recovers the job) + supervisor
(recovers the worker slot).
