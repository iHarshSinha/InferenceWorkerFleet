"""
Phase 2 FastAPI server.

Lifecycle now:
  POST /submit -> create job row (status=pending) -> push job_id onto
                  Redis queue -> return immediately (does NOT wait for
                  inference)
  (separate worker processes, see worker.py, pull job_id off Redis, run
   inference, update the job row to completed/failed)
  GET /result/{job_id} -> read job row, return current status/result

Key change from Phase 1: this process no longer imports/loads any HF
models at all. The API server's only jobs are (1) validate input, (2)
write to Postgres, (3) push to Redis. That's why /submit now returns in
milliseconds instead of seconds -- the expensive GPU work moved entirely
into the worker pool, which can scale independently of the API server.

Note: /submit and /result are defined as plain `def` (sync), so FastAPI
runs them in a thread pool rather than on the asyncio event loop (since
psycopg2/SQLAlchemy calls here are blocking). Starlette's default thread
pool only allows 40 concurrent threads, which becomes the bottleneck once
hundreds of benchmark clients poll /result concurrently -- so we raise it
at startup. This is a server-capacity concern, unrelated to how many
inference workers exist; it's worth knowing because it can fool you into
thinking "more workers" isn't helping when actually the API process itself
is the thing that's saturated.
"""

import uuid

import anyio
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.orm import Session

from database import init_db, SessionLocal, Job
from queue_manager import push_job, queue_depth, get_all_heartbeats
from models import MODEL_IDS

app = FastAPI(title="Distributed AI Inference Engine - Phase 3")
app.mount("/ui", StaticFiles(directory="static", html=True), name="ui")


@app.on_event("startup")
def startup():
    init_db()
    anyio.to_thread.current_default_thread_limiter().total_tokens = 500


class SubmitRequest(BaseModel):
    task_type: str
    input: dict


class SubmitResponse(BaseModel):
    job_id: str
    status: str


@app.post("/submit", response_model=SubmitResponse)
def submit_job(req: SubmitRequest):
    if req.task_type not in MODEL_IDS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown task_type '{req.task_type}'. Must be one of: {list(MODEL_IDS)}",
        )

    job_id = str(uuid.uuid4())
    db: Session = SessionLocal()
    try:
        job = Job(job_id=job_id, task_type=req.task_type, input_data=req.input, status="pending")
        db.add(job)
        db.commit()
    finally:
        db.close()

    push_job(job_id)
    return SubmitResponse(job_id=job_id, status="pending")


@app.get("/result/{job_id}")
def get_result(job_id: str):
    db: Session = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return {
            "job_id": job.job_id,
            "task_type": job.task_type,
            "status": job.status,
            "result": job.result,
            "error": job.error,
            "created_at": job.created_at,
            "updated_at": job.updated_at,
        }
    finally:
        db.close()


@app.get("/")
def health():
    return {"status": "ok", "supported_tasks": list(MODEL_IDS)}


@app.get("/stats")
def stats():
    return {"queue_depth": queue_depth()}


@app.get("/workers")
def workers():
    heartbeats = get_all_heartbeats()
    return {
        "workers": heartbeats,
        "alive_count": sum(1 for h in heartbeats if h["alive"]),
        "total_count": len(heartbeats),
    }
