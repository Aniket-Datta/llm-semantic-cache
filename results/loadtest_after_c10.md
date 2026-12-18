# Load test

- URL: `http://127.0.0.1:8000`
- Concurrency: **10** clients
- Duration: **30.0s** (wall 30.06s)
- Requests: **2239** (2239 ok, 0 errors)
- Throughput: **74.5 req/s**
- Cache hit rate: **100.0%** (questions are pre-warmed, so the timed phase is all hits)

| Latency | ms |
| --- | --- |
| p50 | 127.57 |
| p90 | 167.38 |
| p95 | 184.47 |
| p99 | 219.32 |
| max | 300.81 |
| mean | 134.11 |

> **Reading the latency.** These numbers are measured under saturation: with 10 clients kept in flight against a single process, latency is dominated by queueing, not by the cache lookup itself. Because the service is single-process and the embedding step is CPU-bound (holds the GIL), useful work is effectively serialized, so per-request latency tracks `concurrency / throughput` (~10 / 74.5 ≈ 0.1s). The unloaded cache-hit latency is ~15-20 ms (see `workload_results.md`). The point of this test is that the service sustains **74.5 req/s with 0 errors and a 100% hit rate** — i.e. every one of those requests was served from cache with no LLM call. Horizontal scaling (more workers/replicas behind a shared store) is the path to lower tail latency under load.
