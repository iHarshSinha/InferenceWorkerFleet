"""
Benchmark script: fires N concurrent requests at the live API, polls each
one until it completes, and reports throughput + latency stats.

Design notes (interview-relevant):
- We use asyncio + httpx.AsyncClient rather than spawning N threads or N
  processes. The benchmark itself isn't doing CPU work -- it's just
  issuing HTTP requests and waiting on responses -- which is exactly the
  case asyncio is built for: thousands of concurrent waiting coroutines on
  a single thread, cooperatively scheduled, no GIL contention because none
  of them are doing CPU-bound work between awaits.
- "Latency" here is measured end-to-end: from the moment we submit the job
  to the moment its status flips to completed/failed (found via polling
  /result). This is deliberately NOT the same as /submit's own response
  time (which is always ~milliseconds, since /submit just enqueues and
  returns -- see main.py). End-to-end latency is what actually changes
  when you add more workers, since that's the number that reflects how
  long a job sat in the Redis queue waiting for a free worker.
- Throughput = completed_requests / wall_clock_time of the whole batch.
  This is the number that should scale (close to linearly, bounded by
  whatever's not parallelizable) as you add workers -- comparing 1 worker
  vs N workers on this number is the "speedup" story.
- We deliberately benchmark against the *sentiment* task: it's the
  cheapest of the 4 models (DistilBERT, short forward pass), which is the
  right choice for a throughput benchmark -- BART summarization or DETR
  detection would bottleneck on raw inference time per request rather
  than worker-pool contention, which is the thing we're actually trying
  to measure.
"""

import argparse
import asyncio
import time

import httpx

BASE_URL = "http://localhost:8000"

SAMPLE_TEXTS = [
    "I absolutely love how well this system handles concurrent load.",
    "This was a frustrating and disappointing experience overall.",
    "The new release is fast, stable, and a pleasure to use.",
    "I'm not impressed with the performance of this approach at all.",
    "Great job on the architecture, it scales really well under pressure.",
    "The service kept timing out and nothing worked as expected.",
    "This is one of the best designed systems I've worked with.",
    "Everything about this felt slow, buggy, and poorly thought out.",
    "Impressive throughput numbers, the workers handled load smoothly.",
    "The latency was way too high and the results were unreliable.",
]

# Summarization needs a real paragraph, not a short sentence -- input
# length materially affects BART's runtime, and short sentences aren't
# representative of the workload this model is actually meant for.
SAMPLE_SUMMARIZATION_TEXT = (
    "Distributed systems are a core part of how large-scale software is built "
    "today. Instead of running everything on a single machine, work is split "
    "across many machines that communicate over a network, coordinate through "
    "queues, and recover from individual failures without bringing the whole "
    "system down. This approach lets companies handle massive amounts of "
    "traffic and data that no single server could process alone, while also "
    "improving fault tolerance, since the failure of one node doesn't take "
    "down the entire service."
)


async def submit_and_wait(client: httpx.AsyncClient, idx: int, task_type: str, poll_interval: float):
    text = SAMPLE_SUMMARIZATION_TEXT if task_type == "summarization" else SAMPLE_TEXTS[idx % len(SAMPLE_TEXTS)]
    start = time.perf_counter()

    resp = await client.post(f"{BASE_URL}/submit", json={"task_type": task_type, "input": {"text": text}})
    resp.raise_for_status()
    job_id = resp.json()["job_id"]

    while True:
        resp = await client.get(f"{BASE_URL}/result/{job_id}")
        data = resp.json()
        if data["status"] in ("completed", "failed"):
            latency = time.perf_counter() - start
            return latency, data["status"]
        await asyncio.sleep(poll_interval)


async def run_benchmark(num_requests: int, task_type: str, poll_interval: float):
    limits = httpx.Limits(max_connections=num_requests + 50, max_keepalive_connections=num_requests + 50)
    timeout = httpx.Timeout(60.0)

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        wall_start = time.perf_counter()
        tasks = [submit_and_wait(client, i, task_type, poll_interval) for i in range(num_requests)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        wall_elapsed = time.perf_counter() - wall_start

    latencies = []
    completed = 0
    failed = 0
    errors = 0
    for r in results:
        if isinstance(r, Exception):
            errors += 1
            continue
        latency, status = r
        latencies.append(latency)
        if status == "completed":
            completed += 1
        else:
            failed += 1

    latencies.sort()
    n = len(latencies)
    avg_latency = sum(latencies) / n if n else 0
    p95_latency = latencies[int(n * 0.95) - 1] if n else 0
    throughput = num_requests / wall_elapsed if wall_elapsed > 0 else 0

    print("=" * 50)
    print(f"Task type:         {task_type}")
    print(f"Requests:          {num_requests}")
    print(f"Wall clock time:   {wall_elapsed:.2f}s")
    print(f"Throughput:        {throughput:.2f} req/sec")
    print(f"Avg latency:       {avg_latency*1000:.1f} ms")
    print(f"P95 latency:       {p95_latency*1000:.1f} ms")
    print(f"Completed:         {completed}")
    print(f"Failed:            {failed}")
    print(f"Client errors:     {errors}")
    print(f"Completion rate:   {completed/num_requests*100:.2f}%")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--task", type=str, default="sentiment")
    parser.add_argument("--poll-interval", type=float, default=0.01)
    args = parser.parse_args()

    asyncio.run(run_benchmark(args.requests, args.task, args.poll_interval))
