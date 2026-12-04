# Workload evaluation results

Synthetic, curated workload run through the real `SemanticCache` (real embedder + `DiskCachedLLM(GeminiLLM)`).

- Model: `gemini-3.5-flash-lite`
- Threshold: `0.85`
- Paraphrase source: hand-written (curated, not LLM-generated)
- Size: 6 base questions, 18 paraphrases, 10 controls (34 total calls)

## Hit-rate

| Workload | Metric | Value |
| --- | --- | --- |
| Paraphrase | hit-rate | 50.00% (9/18) |
| Control | false-hit-rate | 0.00% (0/10) |

## Latency (split by hit vs miss)

| Path | count | median (ms) | p95 (ms) | avg (ms) |
| --- | --- | --- | --- | --- |
| Hit (served from cache) | 9 | 16.65 | 17.58 | 16.14 |
| Miss (live LLM call) | 25 | 3766.57 | 9511.82 | 3953.44 |

Median hit is **226.2x** faster than a median miss.

## Cache on vs off

| Quantity | Value |
| --- | --- |
| LLM calls without cache | 34 |
| LLM calls with cache | 25 |
| LLM calls saved | 9 |
| Cache-on total latency | 98981.18 ms |
| Cache-off projected latency | 128063.38 ms |
| Projected time saved | 29082.2 ms |

> Cache-off latency is a projection: every query counted as one live LLM call at the observed median miss latency. A literal cache-off rerun would be served from the on-disk LLM cache and so would not reflect real model latency.

## Separation

- Minimum paraphrase similarity: **0.4808**
- Maximum control similarity: **0.3738**

Controls sit well below the true paraphrases, so the current threshold has a wide false-hit safety margin on this workload.
