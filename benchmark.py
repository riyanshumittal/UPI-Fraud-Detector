"""Concurrent latency benchmark for the UPI scoring API."""

import asyncio
import time

import httpx
import numpy as np

BASE_URL = "http://localhost:8000"
SCORE_URL = f"{BASE_URL}/score"
TOTAL_REQUESTS = 500
TARGET_MS = 20_000.0

SAMPLE_PAYLOAD = {
    "user_id": "BENCH-0000",
    "payee": "swiggy@okaxis",
    "amount": 1499.50,
    "hour": 14,
    "is_new_device": 0,
    "is_vpn": 0,
    "is_active_call": 0,
    "is_vpa_pasted": 0,
    "app_switches": 0,
    "pause_sec": 14.0,
    "txn_count_10m": 1,
    "amt_zscore": -0.21,
    "is_new_payee": 0,
    "wave": "benchmark",
}


async def send_request(
    client: httpx.AsyncClient,
    index: int,
) -> tuple[float, bool]:
    payload = {**SAMPLE_PAYLOAD, "user_id": f"BENCH-{index:04d}"}
    started_at = time.perf_counter()

    try:
        response = await client.post(SCORE_URL, json=payload)
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0

        if response.status_code != 200:
            return elapsed_ms, False

        body = response.json()
        if not isinstance(body, dict) or "decision" not in body:
            return elapsed_ms, False

        return elapsed_ms, True
    except Exception:
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        return elapsed_ms, False


async def run_benchmark() -> tuple[list[float], int]:
    limits = httpx.Limits(
        max_connections=TOTAL_REQUESTS,
        max_keepalive_connections=TOTAL_REQUESTS,
    )
    timeout = httpx.Timeout(60.0, connect=5.0)
    transport = httpx.AsyncHTTPTransport(limits=limits, retries=5)

    async with httpx.AsyncClient(
        transport=transport,
        timeout=timeout,
        trust_env=False,
    ) as client:
        tasks = [
            send_request(client, index) for index in range(TOTAL_REQUESTS)
        ]
        results = await asyncio.gather(*tasks)

    latencies_ms = [latency for latency, _ in results]
    errors = sum(1 for _, ok in results if not ok)
    return latencies_ms, errors


def main() -> None:
    wall_started_at = time.perf_counter()
    latencies_ms, errors = asyncio.run(run_benchmark())
    wall_seconds = time.perf_counter() - wall_started_at

    p50_ms, p95_ms, p99_ms = (
        float(value) for value in np.percentile(latencies_ms, [50, 95, 99])
    )
    total_requests = len(latencies_ms)
    tps = total_requests / wall_seconds if wall_seconds > 0 else 0.0
    error_rate = (
        (errors / total_requests) * 100.0 if total_requests else 100.0
    )
    passed = errors == 0 and p99_ms < TARGET_MS

    print(f"Requests: {total_requests}")
    print(f"p50: {p50_ms:.2f} ms")
    print(f"p95: {p95_ms:.2f} ms")
    print(f"p99: {p99_ms:.2f} ms")
    print(f"Total TPS: {tps:.2f}")
    print(f"Error rate: {error_rate:.2f}%")
    print(f"Target: p99 < {TARGET_MS:.0f} ms")
    print(f"PASS/FAIL: {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
