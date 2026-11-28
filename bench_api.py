"""Load-test a running slimsql server: throughput and latency at each concurrency.

Run it twice, against a server started with SLIMSQL_MAX_BATCH_SIZE=1 and with
the default (8), to measure what dynamic batching buys:

    SLIMSQL_MAX_BATCH_SIZE=1 uv run fastapi run slimsql/api.py --port 8000 &
    uv run python bench_api.py --url http://localhost:8000 --label no-batching
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx

from slimsql.data import load_jsonl


async def one(client: httpx.AsyncClient, url: str, ex) -> tuple[float, int, int]:
    t0 = time.perf_counter()
    r = await client.post(f"{url}/v1/sql", json={"question": ex.question, "schema": ex.schema})
    batch = r.json().get("batch_size", 0) if r.status_code == 200 else 0
    return time.perf_counter() - t0, r.status_code, batch


async def level(url: str, rows, concurrency: int, total: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=300) as client:
        async def guarded(i):
            async with sem:
                return await one(client, url, rows[i % len(rows)])
        t0 = time.perf_counter()
        res = await asyncio.gather(*[guarded(i) for i in range(total)])
        wall = time.perf_counter() - t0
    lat = sorted(r[0] for r in res if r[1] == 200)
    ok = len(lat)
    return {"concurrency": concurrency, "requests": total, "ok": ok,
            "req_per_s": round(ok / wall, 2),
            "p50_s": round(statistics.median(lat), 2) if lat else None,
            "p95_s": round(lat[int(0.95 * (ok - 1))], 2) if lat else None,
            "mean_batch": round(statistics.mean(r[2] for r in res if r[1] == 200), 2) if lat else None}


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--data", default="data/eval.jsonl")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--per-level", type=int, default=16, help="requests per concurrency level")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default="runs/bench")
    args = ap.parse_args()

    rows = load_jsonl(args.data, 64)
    results = []
    for c in args.levels:
        r = await level(args.url, rows, c, max(args.per_level, c))
        print(json.dumps(r), flush=True)
        results.append(r)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.label}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
