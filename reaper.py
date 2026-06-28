"""
Stale-job reaper.

The problem this solves: worker.py's retry logic (see worker.py) only
handles failures where the worker process is still alive to catch the
exception. If a worker process is killed outright (OOM, `kill -9`, a
host-level crash) while it's in the middle of a job, that job is left
sitting in Postgres with status="processing" forever -- no one will ever
mark it failed or retry it, because the process that would have done that
no longer exists.

The reaper is a separate loop that periodically scans Postgres for jobs
stuck in "processing" whose `updated_at` is older than STALE_AFTER_SECONDS.
That's the signal that the worker handling it is presumed dead. It then
requeues the job (same retry_count/MAX_RETRIES bookkeeping as worker.py)
so another (alive) worker can pick it up.

STALE_AFTER_SECONDS must be longer than the slowest single inference call
we expect (BART summarization is our slowest model), or the reaper will
falsely requeue jobs that are simply still legitimately running.
"""

import os
import time

from sqlalchemy import select

from database import SessionLocal, Job
from queue_manager import push_job

STALE_AFTER_SECONDS = int(os.environ.get("STALE_AFTER_SECONDS", 30))
MAX_RETRIES = 3
POLL_INTERVAL_SECONDS = 5


def reap_stale_jobs() -> int:
    db = SessionLocal()
    reaped = 0
    try:
        stale_jobs = db.execute(
            select(Job).where(Job.status == "processing")
        ).scalars().all()

        now = time.time()
        for job in stale_jobs:
            age = now - job.updated_at.timestamp()
            if age < STALE_AFTER_SECONDS:
                continue

            if job.retry_count < MAX_RETRIES:
                job.retry_count += 1
                job.status = "pending"
                job.error = f"reaped after {int(age)}s stuck in processing (worker presumed dead), retry {job.retry_count}/{MAX_RETRIES}"
                db.commit()
                push_job(job.job_id)
                print(f"[reaper] requeued stale job {job.job_id} "
                      f"(stuck {int(age)}s, retry {job.retry_count}/{MAX_RETRIES})")
            else:
                job.status = "failed"
                job.error = f"reaped after {int(age)}s stuck in processing, exhausted {MAX_RETRIES} retries"
                db.commit()
                print(f"[reaper] permanently failed stale job {job.job_id}")

            reaped += 1
    finally:
        db.close()
    return reaped


def run_reaper():
    print("[reaper] starting")
    while True:
        reap_stale_jobs()
        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    run_reaper()
