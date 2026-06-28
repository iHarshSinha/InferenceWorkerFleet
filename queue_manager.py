"""
Thin wrapper around a Redis list used as the job queue.

Design notes (interview-relevant):
- We use a plain Redis LIST with LPUSH/BRPOP instead of Redis Streams or
  pub/sub. This gives us exactly the semantics we want for a work queue:
  each job_id is delivered to exactly ONE worker (BRPOP pops and removes
  it), not broadcast to all of them like pub/sub would. Streams/consumer
  groups would add features we don't need yet (multiple named consumer
  groups, replay) -- a list is the simplest thing that is correct here.
- BRPOP blocks the calling worker process until a job arrives, instead of
  busy-polling with sleep(). That means idle workers cost ~0 CPU, which
  matters once we have 8 of them sitting around waiting for work.
- Only job_id (a small string) goes through Redis -- not the input payload
  or result. Postgres remains the single source of truth for job state;
  Redis is purely the "who should pick this up next" signal. This avoids
  ever having two systems disagree about what the input/result actually
  was.
"""

import json
import time

import redis

REDIS_HOST = "localhost"
REDIS_PORT = 6379
QUEUE_KEY = "inference_jobs"
HEARTBEAT_KEY = "worker_heartbeats"  # Redis hash: worker_id -> json(status info)

_client = None


def get_redis():
    global _client
    if _client is None:
        _client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
    return _client


def push_job(job_id: str):
    get_redis().lpush(QUEUE_KEY, job_id)


def pop_job(timeout: int = 5):
    """Blocking pop. Returns job_id or None if timeout elapses with no job.
    The timeout (rather than block forever) lets workers periodically wake
    up to check for a shutdown signal -- see worker.py."""
    result = get_redis().brpop(QUEUE_KEY, timeout=timeout)
    if result is None:
        return None
    _, job_id = result
    return job_id


def queue_depth() -> int:
    return get_redis().llen(QUEUE_KEY)


def set_heartbeat(worker_id: int, status: str, current_job: str | None, pid: int):
    """Workers call this on every loop iteration (idle or busy) so we have a
    live picture of the pool. Stored in Redis (not Postgres) because this is
    ephemeral, fast-changing state -- not something we need durability or
    transactional guarantees for."""
    payload = {
        "worker_id": worker_id,
        "pid": pid,
        "status": status,           # "idle" | "busy"
        "current_job": current_job,
        "last_heartbeat": time.time(),
    }
    get_redis().hset(HEARTBEAT_KEY, str(worker_id), json.dumps(payload))


def get_all_heartbeats() -> list[dict]:
    raw = get_redis().hgetall(HEARTBEAT_KEY)
    heartbeats = [json.loads(v) for v in raw.values()]

    now = time.time()
    for hb in heartbeats:
        # If we haven't heard from a worker in >15s, it's almost certainly
        # dead (crashed, OOM-killed, etc) rather than just between jobs --
        # the loop heartbeats every ~5s at most.
        hb["alive"] = (now - hb["last_heartbeat"]) < 15

    return sorted(heartbeats, key=lambda h: h["worker_id"])
