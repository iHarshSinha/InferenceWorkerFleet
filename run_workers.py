"""
Supervisor: spawns a pool of worker processes + the reaper, and restarts
any worker process that dies.

Design notes (interview-relevant):
- We use multiprocessing.Process (true OS processes), not threading.Thread
  or asyncio tasks. Model inference is CPU/GPU-bound and PyTorch/HF code
  holds Python's GIL during big chunks of computation, so threads would
  not actually run inference in parallel on CPU. Separate processes give
  each worker its own Python interpreter and its own GIL -- this is the
  real source of the parallelism this project is meant to demonstrate.
- start method is explicitly "spawn": each worker starts as a fresh
  interpreter that imports worker.py from scratch, rather than forking a
  copy of this already-running process's memory (which could include
  half-initialized Metal/MPS GPU runtime state in the parent -- forking
  after that is unsafe). Each worker loads its own models cleanly after
  spawning.
- This script is the "supervisor" half of crash recovery: if a worker
  process dies (crash, OOM, `kill -9`), `is_alive()` goes False and we
  start a fresh replacement with the same worker_id. The "data" half of
  crash recovery -- making sure whatever job that dead worker was holding
  doesn't get lost -- is handled separately by reaper.py, since the
  in-flight job lives in Postgres, not in this process.
- Usage: `python run_workers.py 8` runs 8 worker processes + 1 reaper.
  Ctrl+C stops everything.
"""

import multiprocessing
import sys
import time

from worker import run_worker
from reaper import run_reaper

CHECK_INTERVAL_SECONDS = 2


def spawn_worker(worker_id: int) -> multiprocessing.Process:
    p = multiprocessing.Process(target=run_worker, args=(worker_id,), daemon=True)
    p.start()
    return p


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)

    num_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    print(f"[supervisor] starting {num_workers} worker process(es) + reaper")

    workers = {i: spawn_worker(i) for i in range(num_workers)}
    reaper = multiprocessing.Process(target=run_reaper, daemon=True)
    reaper.start()

    try:
        while True:
            time.sleep(CHECK_INTERVAL_SECONDS)

            for worker_id, p in list(workers.items()):
                if not p.is_alive():
                    print(f"[supervisor] worker {worker_id} died (exitcode={p.exitcode}), restarting")
                    workers[worker_id] = spawn_worker(worker_id)

            if not reaper.is_alive():
                print("[supervisor] reaper died, restarting")
                reaper = multiprocessing.Process(target=run_reaper, daemon=True)
                reaper.start()
    except KeyboardInterrupt:
        print("\n[supervisor] shutting down...")
        for p in workers.values():
            p.terminate()
        reaper.terminate()
        for p in workers.values():
            p.join()
        reaper.join()
