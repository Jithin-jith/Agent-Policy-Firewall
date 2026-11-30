import argparse
import asyncio
import statistics
import sys
import time
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import app


async def run_load_test(concurrency: int, total_requests: int, base_url: str | None) -> None:
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    errors = 0

    transport = None if base_url else httpx.ASGITransport(app=app)
    client_url = base_url or "http://testserver"

    async with httpx.AsyncClient(transport=transport, base_url=client_url, timeout=20.0) as client:
        async def worker(idx: int) -> None:
            nonlocal errors
            async with sem:
                t0 = time.perf_counter()
                try:
                    resp = await client.post(
                        "/api/v1/runs",
                        json={"scenario_id": "destructive_sql_mutation", "mode": "firewall"},
                    )
                    if resp.status_code >= 400:
                        errors += 1
                except Exception:
                    errors += 1
                latencies.append((time.perf_counter() - t0) * 1000)

        t_start = time.perf_counter()
        await asyncio.gather(*(worker(i) for i in range(total_requests)))
        total_sec = time.perf_counter() - t_start

    latencies.sort()
    p50 = statistics.median(latencies)
    p95 = latencies[int(0.95 * (len(latencies) - 1))]
    p99 = latencies[int(0.99 * (len(latencies) - 1))]
    print(f"Requests: {total_requests} | Concurrency: {concurrency} | Errors: {errors}")
    print(f"Throughput: {total_requests / total_sec:.2f} RPS")
    print(f"Latency ms -> p50={p50:.2f} | p95={p95:.2f} | p99={p99:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--url", type=str, default=None, help="Live server URL (defaults to in-process ASGI)")
    args = parser.parse_args()
    asyncio.run(run_load_test(args.concurrency, args.requests, args.url))
