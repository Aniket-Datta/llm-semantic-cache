# Load test

- URL: `http://127.0.0.1:8000`
- Concurrency: **50** clients
- Duration: **30.0s** (wall 32.54s)
- Requests: **199** (199 ok, 0 errors)
- Throughput: **6.1 req/s**
- Cache hit rate: **100.0%** (questions are pre-warmed, so the timed phase is all hits)

| Latency | ms |
| --- | --- |
| p50 | 5854.37 |
| p90 | 17433.61 |
| p95 | 18293.44 |
| p99 | 19847.22 |
| max | 19934.77 |
| mean | 7906.24 |

> **Reading the latency.** These numbers are measured under saturation: with 50 clients kept in flight against a single process, latency is dominated by queueing, not by the cache lookup itself. Because the service is single-process and the embedding step is CPU-bound (holds the GIL), useful work is effectively serialized, so per-request latency tracks `concurrency / throughput` (~50 / 6.1 ≈ 8.2s). The unloaded cache-hit latency is ~15-20 ms (see `workload_results.md`). The point of this test is that the service sustains **6.1 req/s with 0 errors and a 100% hit rate** — i.e. every one of those requests was served from cache with no LLM call. Horizontal scaling (more workers/replicas behind a shared store) is the path to lower tail latency under load.
