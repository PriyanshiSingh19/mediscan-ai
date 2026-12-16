"""Latency / throughput benchmark against a running MediScan server.

    python scripts/benchmark.py --url http://localhost:8000 -n 40 -c 4

Each request uploads the sample with a few random trailing bytes appended so
the SHA-256 cache never hits and every request does real inference.
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "nih_00000001_000.png"


def one(client: httpx.Client, url: str, payload: bytes) -> float:
    data = payload + os.urandom(8)  # PNG decoders ignore bytes after IEND
    t = time.perf_counter()
    r = client.post(f"{url}/api/v1/analyze", files={"file": ("bench.png", data, "image/png")})
    r.raise_for_status()
    return (time.perf_counter() - t) * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("-n", type=int, default=20, help="total requests")
    ap.add_argument("-c", type=int, default=2, help="concurrent clients")
    args = ap.parse_args()

    payload = SAMPLE.read_bytes()
    with httpx.Client(timeout=120) as client:
        one(client, args.url, payload)  # warm-up
        t0 = time.perf_counter()
        with ThreadPoolExecutor(args.c) as pool:
            lat = sorted(pool.map(lambda _: one(client, args.url, payload), range(args.n)))
        wall = time.perf_counter() - t0

    def pct(q: float) -> float:
        return lat[min(len(lat) - 1, int(q * len(lat)))]

    print(f"requests={args.n} concurrency={args.c} wall={wall:.1f}s throughput={args.n / wall:.2f} req/s")
    print(f"latency ms: mean={statistics.mean(lat):.0f} p50={pct(0.5):.0f} p95={pct(0.95):.0f} max={lat[-1]:.0f}")


if __name__ == "__main__":
    main()
