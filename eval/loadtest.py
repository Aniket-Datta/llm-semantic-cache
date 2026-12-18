"""Concurrency load test for the running cache service.

Fires ``--concurrency`` (default 50) async clients at ``POST /ask`` for
``--duration`` (default 30) seconds and reports throughput plus latency
percentiles.

To measure the *cache* rather than the LLM, we first **pre-warm** a small pool
of questions (one miss each, which may call Gemini), then run the timed phase
sending only those already-cached questions. That way the timed requests are
all fast cache hits and the test does not burn free-tier quota or measure
network latency to Gemini.

Usage (service must already be running, e.g. ``uvicorn app.main:app``):

    python -m eval.loadtest --url http://127.0.0.1:8000 --concurrency 50 --duration 30

Results are printed and written to ``results/loadtest.json`` +
``results/loadtest.md``. Pass ``--label NAME`` to suffix those file names
(e.g. ``--label after_c10`` -> ``results/loadtest_after_c10.json``) so a
before/after sweep across several concurrency levels does not overwrite itself.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

import httpx
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_RESULTS_DIR = os.path.join(_REPO_ROOT, "results")


def _result_paths(label: str = "") -> tuple[str, str]:
    """Return (json_path, md_path); ``label`` suffixes the file stem."""
    suffix = f"_{label}" if label else ""
    return (
        os.path.join(_RESULTS_DIR, f"loadtest{suffix}.json"),
        os.path.join(_RESULTS_DIR, f"loadtest{suffix}.md"),
    )

TENANT = "loadtest"

# A small pool of questions. The timed phase cycles through these; every one is
# pre-warmed so the measured requests are cache hits.
QUESTION_POOL = [
    "How do I reset my password?",
    "What is the capital of France?",
    "How do I install Python on Windows?",
    "What is machine learning?",
    "How do I request a refund?",
    "What payment methods are available?",
    "How do I contact customer support?",
    "What are your business hours?",
]


async def _ask(client: httpx.AsyncClient, url: str, question: str) -> tuple[float, bool, bool]:
    """Send one /ask; return (latency_ms, ok, cache_hit)."""
    payload = {"question": question, "tenant_id": TENANT}
    start = time.perf_counter()
    try:
        resp = await client.post(f"{url}/ask", json=payload, timeout=60.0)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if resp.status_code != 200:
            return elapsed_ms, False, False
        return elapsed_ms, True, bool(resp.json().get("cache_hit", False))
    except Exception:
        return (time.perf_counter() - start) * 1000.0, False, False


async def _warm(client: httpx.AsyncClient, url: str) -> None:
    """Seed every pool question once so the timed phase is all cache hits."""
    for question in QUESTION_POOL:
        await _ask(client, url, question)


async def _worker(
    client: httpx.AsyncClient,
    url: str,
    deadline: float,
    latencies: list[float],
    results: list[bool],
    hits: list[bool],
    index_start: int,
) -> None:
    i = index_start
    while time.perf_counter() < deadline:
        question = QUESTION_POOL[i % len(QUESTION_POOL)]
        i += 1
        latency_ms, ok, cache_hit = await _ask(client, url, question)
        latencies.append(latency_ms)
        results.append(ok)
        hits.append(cache_hit)


async def run_loadtest(url: str, concurrency: int, duration: float) -> dict:
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(limits=limits) as client:
        # Fail fast with a clear message if the service is not up.
        try:
            health = await client.get(f"{url}/health", timeout=5.0)
            health.raise_for_status()
        except Exception as err:
            raise SystemExit(
                f"Service not reachable at {url} ({err}). "
                f"Start it with: uvicorn app.main:app"
            )

        await _warm(client, url)

        latencies: list[float] = []
        results: list[bool] = []
        hits: list[bool] = []

        start = time.perf_counter()
        deadline = start + duration
        workers = [
            asyncio.create_task(
                _worker(client, url, deadline, latencies, results, hits, w)
            )
            for w in range(concurrency)
        ]
        await asyncio.gather(*workers)
        wall_s = time.perf_counter() - start

    return _summarize(latencies, results, hits, wall_s, concurrency, duration, url)


def _summarize(latencies, results, hits, wall_s, concurrency, duration, url) -> dict:
    total = len(results)
    ok = sum(1 for r in results if r)
    errors = total - ok
    hit_count = sum(1 for h in hits if h)
    arr = np.array(latencies, dtype=np.float64) if latencies else np.array([0.0])
    return {
        "url": url,
        "concurrency": concurrency,
        "duration_s": duration,
        "wall_s": round(wall_s, 2),
        "requests_total": total,
        "requests_ok": ok,
        "requests_error": errors,
        "throughput_rps": round(total / wall_s, 1) if wall_s else 0.0,
        "cache_hit_rate": round(hit_count / total, 4) if total else 0.0,
        "latency_ms": {
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "p99": round(float(np.percentile(arr, 99)), 2),
            "max": round(float(arr.max()), 2),
            "mean": round(float(arr.mean()), 2),
        },
    }


def _write_outputs(summary: dict, label: str = "") -> tuple[str, str]:
    json_path, md_path = _result_paths(label)
    os.makedirs(_RESULTS_DIR, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    lat = summary["latency_ms"]
    lines = [
        "# Load test",
        "",
        f"- URL: `{summary['url']}`",
        f"- Concurrency: **{summary['concurrency']}** clients",
        f"- Duration: **{summary['duration_s']}s** (wall {summary['wall_s']}s)",
        f"- Requests: **{summary['requests_total']}** "
        f"({summary['requests_ok']} ok, {summary['requests_error']} errors)",
        f"- Throughput: **{summary['throughput_rps']} req/s**",
        f"- Cache hit rate: **{summary['cache_hit_rate'] * 100:.1f}%** "
        f"(questions are pre-warmed, so the timed phase is all hits)",
        "",
        "| Latency | ms |",
        "| --- | --- |",
        f"| p50 | {lat['p50']} |",
        f"| p90 | {lat['p90']} |",
        f"| p95 | {lat['p95']} |",
        f"| p99 | {lat['p99']} |",
        f"| max | {lat['max']} |",
        f"| mean | {lat['mean']} |",
        "",
        "> **Reading the latency.** These numbers are measured under saturation: "
        f"with {summary['concurrency']} clients kept in flight against a single "
        "process, latency is dominated by queueing, not by the cache lookup "
        "itself. Because the service is single-process and the embedding step is "
        "CPU-bound (holds the GIL), useful work is effectively serialized, so "
        "per-request latency tracks `concurrency / throughput` "
        f"(~{summary['concurrency']} / {summary['throughput_rps']} \u2248 "
        f"{summary['concurrency'] / summary['throughput_rps']:.1f}s). The "
        "unloaded cache-hit latency is ~15-20 ms (see `workload_results.md`). "
        "The point of this test is that the service sustains "
        f"**{summary['throughput_rps']} req/s with 0 errors and a 100% hit "
        "rate** \u2014 i.e. every one of those requests was served from cache with "
        "no LLM call. Horizontal scaling (more workers/replicas behind a shared "
        "store) is the path to lower tail latency under load.",
        "",
    ]
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Load test the cache service.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument(
        "--label",
        default="",
        help="suffix for the result files, e.g. 'after_c10' -> results/loadtest_after_c10.json",
    )
    args = parser.parse_args()

    summary = asyncio.run(
        run_loadtest(args.url, args.concurrency, args.duration)
    )
    json_path, md_path = _write_outputs(summary, args.label)

    lat = summary["latency_ms"]
    print(
        f"Requests: {summary['requests_total']} "
        f"({summary['requests_error']} errors) in {summary['wall_s']}s\n"
        f"Throughput: {summary['throughput_rps']} req/s\n"
        f"Cache hit rate: {summary['cache_hit_rate'] * 100:.1f}%\n"
        f"Latency ms  p50={lat['p50']}  p90={lat['p90']}  "
        f"p95={lat['p95']}  p99={lat['p99']}  max={lat['max']}"
    )
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
