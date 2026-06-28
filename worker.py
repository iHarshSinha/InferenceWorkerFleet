"""
A single worker process's main loop.

Design notes (interview-relevant):
- Each worker process calls models.get_pipeline() lazily on its first job
  of a given task_type, so each of the N worker processes ends up holding
  its own warm copy of whichever models it actually handles. This costs
  more memory than sharing one model across workers would, but avoids the
  much harder problem of sharing a loaded PyTorch model (especially on
  MPS) across process boundaries -- multiprocessing.Process gives each
  worker its own memory space, so there's nothing to share anyway.
- Each worker opens its OWN SQLAlchemy session (SessionLocal) rather than
  reusing one created in the parent. DB connections are not safe to share
  across a fork/spawn boundary.
- Retry logic: if run_inference() raises, we don't immediately give up.
  We increment retry_count and push the job back onto the Redis queue
  (status -> "pending") as long as retry_count is under MAX_RETRIES. Only
  after exhausting retries do we mark the job permanently "failed". This
  is what gets us from "a flaky model call kills the job" to "99.9%+ task
  completion" -- most transient failures (e.g. a momentary OOM, a model
  warm-up race) succeed on retry.
- Heartbeats: every loop iteration (whether we got a job or just timed
  out waiting) we write a small heartbeat to Redis via set_heartbeat().
  This is what lets a separate process (the reaper, or the /workers API)
  tell "alive and idle" apart from "crashed" -- a dead worker simply stops
  writing heartbeats and goes stale.
- torch.set_num_threads(1): by default PyTorch uses intra-op threading
  to spread a SINGLE inference call across all available CPU cores. That
  is exactly the wrong thing for our use case -- it means even ONE worker
  process saturates all 12 cores by itself, leaving nothing for the other
  7 worker processes to parallelize across, so adding more workers does
  nothing (we measured this directly: 1 worker and 8 workers had
  identical throughput until this fix). Capping each worker to 1 thread
  makes each process use exactly 1 core, so N worker processes now
  legitimately get N-way parallelism across N cores.
"""

import os
import sys

import torch
torch.set_num_threads(1)

from database import SessionLocal, Job
from queue_manager import pop_job, push_job, set_heartbeat
from models import run_inference

MAX_RETRIES = 3


def process_job(worker_id: int, job_id: str):
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None:
            print(f"[worker {worker_id}] job {job_id} not found in DB, skipping")
            return

        job.status = "processing"
        db.commit()

        try:
            result = run_inference(job.task_type, job.input_data)
            job.status = "completed"
            job.result = result
            db.commit()
            print(f"[worker {worker_id}] completed job {job_id} ({job.task_type})")
        except Exception as e:
            if job.retry_count < MAX_RETRIES:
                job.retry_count += 1
                job.status = "pending"
                job.error = f"retry {job.retry_count}/{MAX_RETRIES}: {e}"
                db.commit()
                push_job(job_id)
                print(f"[worker {worker_id}] job {job_id} failed ({e}), "
                      f"requeued (retry {job.retry_count}/{MAX_RETRIES})")
            else:
                job.status = "failed"
                job.error = str(e)
                db.commit()
                print(f"[worker {worker_id}] job {job_id} permanently FAILED "
                      f"after {MAX_RETRIES} retries: {e}")
    finally:
        db.close()


def run_worker(worker_id: int):
    pid = os.getpid()
    print(f"[worker {worker_id}] starting, pid={pid}")
    while True:
        set_heartbeat(worker_id, status="idle", current_job=None, pid=pid)
        job_id = pop_job(timeout=5)
        if job_id is None:
            continue  # no job within timeout window, just loop and block again

        set_heartbeat(worker_id, status="busy", current_job=job_id, pid=pid)
        process_job(worker_id, job_id)


if __name__ == "__main__":
    # Allows running a single worker standalone: `python worker.py 0`
    worker_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    run_worker(worker_id)
