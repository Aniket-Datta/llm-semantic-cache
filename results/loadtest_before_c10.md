# Load test

- URL: `http://127.0.0.1:8000`
- Concurrency: **10** clients
- Duration: **30.0s** (wall 31.58s)
- Requests: **172** (172 ok, 0 errors)
- Throughput: **5.4 req/s**
- Cache hit rate: **100.0%** (questions are pre-warmed, so the timed phase is all hits)

| Latency | ms |
| --- | --- |
| p50 | 1193.52 |
| p90 | 3479.57 |
| p95 | 4773.54 |
| p99 | 7147.12 |
| max | 7446.3 |
| mean | 1811.77 |

> **Reading the latency.** These numbers are measured under saturation: with 10 clients kept in flight against a single process, latency is dominated by queueing, not by the cache lookup itself. Because the service is single-process and the embedding step is CPU-bound (holds the GIL), useful work is effectively serialized, so per-request latency tracks `concurrency / throughput` (~10 / 5.4 ≈ 1.9s). The unloaded cache-hit latency is ~15-20 ms (see `workload_results.md`). The point of this test is that the service sustains **5.4 req/s with 0 errors and a 100% hit rate** — i.e. every one of those requests was served from cache with no LLM call. Horizontal scaling (more workers/replicas behind a shared store) is the path to lower tail latency under load.
