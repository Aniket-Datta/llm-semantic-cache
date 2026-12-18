# Load test

- URL: `http://127.0.0.1:8000`
- Concurrency: **1** clients
- Duration: **30.0s** (wall 30.01s)
- Requests: **1600** (1600 ok, 0 errors)
- Throughput: **53.3 req/s**
- Cache hit rate: **100.0%** (questions are pre-warmed, so the timed phase is all hits)

| Latency | ms |
| --- | --- |
| p50 | 16.45 |
| p90 | 24.25 |
| p95 | 36.21 |
| p99 | 52.85 |
| max | 87.08 |
| mean | 18.72 |

> **Reading the latency.** These numbers are measured under saturation: with 1 clients kept in flight against a single process, latency is dominated by queueing, not by the cache lookup itself. Because the service is single-process and the embedding step is CPU-bound (holds the GIL), useful work is effectively serialized, so per-request latency tracks `concurrency / throughput` (~1 / 53.3 ≈ 0.0s). The unloaded cache-hit latency is ~15-20 ms (see `workload_results.md`). The point of this test is that the service sustains **53.3 req/s with 0 errors and a 100% hit rate** — i.e. every one of those requests was served from cache with no LLM call. Horizontal scaling (more workers/replicas behind a shared store) is the path to lower tail latency under load.
