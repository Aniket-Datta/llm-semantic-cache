# Load test

- URL: `http://127.0.0.1:8000`
- Concurrency: **50** clients
- Duration: **30.0s** (wall 31.87s)
- Requests: **594** (594 ok, 0 errors)
- Throughput: **18.6 req/s**
- Cache hit rate: **100.0%** (questions are pre-warmed, so the timed phase is all hits)

| Latency | ms |
| --- | --- |
| p50 | 2547.4 |
| p90 | 3266.33 |
| p95 | 3390.19 |
| p99 | 3635.86 |
| max | 4247.79 |
| mean | 2607.41 |

> **Reading the latency.** These numbers are measured under saturation: with 50 clients kept in flight against a single process, latency is dominated by queueing, not by the cache lookup itself. Because the service is single-process and the embedding step is CPU-bound (holds the GIL), useful work is effectively serialized, so per-request latency tracks `concurrency / throughput` (~50 / 18.6 ≈ 2.7s). The unloaded cache-hit latency is ~15-20 ms (see `workload_results.md`). The point of this test is that the service sustains **18.6 req/s with 0 errors and a 100% hit rate** — i.e. every one of those requests was served from cache with no LLM call. Horizontal scaling (more workers/replicas behind a shared store) is the path to lower tail latency under load.
