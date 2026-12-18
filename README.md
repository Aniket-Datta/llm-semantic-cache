# llm-semantic-cache

[![CI](https://github.com/Aniket-Datta/llm-semantic-cache/actions/workflows/ci.yml/badge.svg)](https://github.com/Aniket-Datta/llm-semantic-cache/actions/workflows/ci.yml)

A FastAPI service that answers repeated or paraphrased questions from a
**semantic similarity cache** instead of calling the LLM. On a cache hit it
returns a stored answer in milliseconds and makes **no LLM call**; on a miss it
calls the LLM, stores the question/embedding/answer, and returns the new answer.

- Embeddings: `sentence-transformers` (`all-MiniLM-L6-v2`, runs locally, free)
- Similarity search: NumPy (cosine == dot product on normalized vectors)
- Storage: SQLite
- LLM (on a miss): Gemini free tier via the `google-genai` SDK
- Tests: pytest · Container: Docker

### Results at a glance

| What | Result |
| --- | --- |
| Paraphrase hit-rate (threshold 0.85) | 50% (9/18) on a curated paraphrase set |
| Wrong hits on hard near-duplicates | 12% (60 of 500 QQP non-duplicate pairs match at 0.85) |
| Known failure mode | Negation ("is X allowed?" vs "is X *not* allowed?") scores ~0.97–0.99 and false-hits at every threshold |
| Hit vs. miss latency | ~17 ms (cache hit, no LLM call) vs. ~3.8 s (live LLM miss) |
| Load (fresh DB, all hits) | 53 req/s at 1 client, ~74 req/s at 10–50 clients, 0 errors |
| Tests | 16 passing, fully offline (no API key needed) |

The control set (10 unrelated questions, max similarity 0.37) has 0 false hits,
but that only shows unrelated topics don't collide; the real safety evidence is
the [false-positive analysis](#false-positives-where-the-cache-is-wrong) below.
Numbers are reproduced by the eval scripts in [`eval/`](eval/) and the load test
below; see [Evaluation](#evaluation) for how the threshold was chosen and where
the cache is deliberately wrong.

---

## Endpoint contract

### `POST /ask`

Answer a question from cache if a semantically similar one exists in the same
scope; otherwise call the LLM.

**Request body**

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `question` | string | yes | The user's question. |
| `tenant_id` | string | yes | Logical owner of the entry; scopes the cache. |
| `model` | string | no | LLM the caller wants. Defaults to `GEMINI_MODEL`. Part of the scope. |
| `system_prompt` | string | no | Instructions the answer was produced under. Defaults to `""`. Hashed into the scope. |

```json
{
  "question": "How do I reset my password?",
  "tenant_id": "acme",
  "model": "gemini-3.5-flash-lite",
  "system_prompt": "You are a concise support assistant."
}
```

**Response body**

| Field | Type | Notes |
| --- | --- | --- |
| `answer` | string | The answer (from cache on a hit, from the LLM on a miss). |
| `cache_hit` | boolean | `true` if served from cache, `false` if the LLM was called. |
| `similarity` | number | Cosine similarity of the best match (0.0–1.0). On a miss, the best score seen (may be below threshold) or `0.0` if the scope was empty. |
| `latency_ms` | number | End-to-end handler latency in milliseconds. |

```json
{
  "answer": "Go to Settings > Security > Reset password...",
  "cache_hit": true,
  "similarity": 0.93,
  "latency_ms": 12.4
}
```

### `GET /stats`

Returns counters for observability. Optional `tenant_id` query param scopes the
numbers to one tenant.

| Field | Type | Notes |
| --- | --- | --- |
| `hits` | integer | Requests served from cache. |
| `misses` | integer | Requests that triggered an LLM call. |
| `hit_rate` | number | `hits / (hits + misses)`, or `0.0` when there is no traffic. |
| `entries` | integer | Number of stored cache entries. |
| `llm_calls_saved` | integer | Equal to `hits`. |

```json
{
  "hits": 42,
  "misses": 108,
  "hit_rate": 0.28,
  "entries": 108,
  "llm_calls_saved": 42
}
```

> **Note:** `/stats` counters are kept in memory and **reset when the process
> restarts**. `entries` is read from SQLite and persists.

---

## Cache scope (the correctness rule)

A cached answer is reused **only** when a new request matches a stored entry on
**all three** of these fields — a semantic match is valid only under the same
instructions:

1. `tenant_id` — never serve one tenant's answer to another (isolation).
2. `model` — different models can give different answers.
3. `prompt_hash = sha256(system_prompt)` — the stored answer was produced under
   a specific system prompt; a different prompt must miss.

Within a single scope `(tenant_id, model, prompt_hash)`, the match is **soft**:
the incoming question's embedding is compared by cosine similarity against the
stored questions, and the best match is a hit when `similarity >= THRESHOLD`.

This is the standard pattern: **hard metadata boundaries + soft similarity.**

---

## Configuration

All config is read from environment variables (see [`.env.example`](.env.example)).
Copy it to `.env` for local dev.

| Variable | Default | Meaning |
| --- | --- | --- |
| `GEMINI_API_KEY` | — | Gemini API key (required for live LLM calls). |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Default model used on a miss. |
| `THRESHOLD` | `0.85` | Cosine threshold for a hit. See [Evaluation](#evaluation) for how this is calibrated. |
| `TTL_SECONDS` | `86400` | Entries older than this are ignored at lookup and deleted. |
| `MAX_ENTRIES` | `1000` | Max entries per tenant before LRU eviction. |
| `DB_PATH` | `cache.db` | SQLite file path. |
| `LLM_CACHE_DIR` | `.llm_cache` | Disk cache of LLM responses (free eval reruns). |
| `EMBED_CACHE_DIR` | `.embed_cache` | Disk cache of embeddings. |

---

## Setup (dev)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt   # runtime only: pip install -r requirements.txt
copy .env.example .env          # then edit .env and add GEMINI_API_KEY
uvicorn app.main:app --reload   # serves on http://127.0.0.1:8000
```

The embedding model (~90 MB) downloads once on first startup and is cached
locally. Interactive API docs are available at `/docs` once the server is up.

```bash
# Ask a question (first call for a scope is a miss -> calls the LLM)
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is a semantic cache?", "tenant_id": "demo"}'

# Inspect counters (optionally ?tenant_id=demo)
curl http://127.0.0.1:8000/stats
```

---

## Running with Docker

```bash
docker build -t llm-semantic-cache .
docker run --env-file .env -p 8000:8000 llm-semantic-cache
```

The embedding model is **baked into the image at build time**, so the container
starts without downloading anything and runs fully offline for embeddings
(`HF_HUB_OFFLINE=1`). Only the CPU build of PyTorch is installed, keeping the
image around ~670 MB.

`GEMINI_API_KEY` is **never baked into the image** — it is passed at runtime via
`--env-file .env` (or `-e GEMINI_API_KEY=...`). The service starts fine without a
key; the key is only needed when an actual cache *miss* calls Gemini.

---

## Testing

```bash
.venv\Scripts\python -m pytest        # or: python -m pytest
```

The suite has **16 tests** and makes **no API calls** (it injects an **offline
fake LLM**, so no key is needed):

- `tests/test_cache.py` (6) covers the cache's core behavior — hit after miss,
  TTL expiry, per-tenant LRU eviction, tenant isolation, scope separation by
  `system_prompt`, and persistence across a restart.
- `tests/test_api.py` (10) drives the real FastAPI app with `TestClient` —
  `/ask` miss-then-hit, `/stats` shape and per-tenant counts, request validation
  (422s), the **502** returned when the LLM backend fails, and a regression test
  that an expired entry triggers a fresh LLM call.

---

## Load test

`eval/loadtest.py` drives the running service with concurrent clients and reports
throughput and latency percentiles. It pre-warms its question pool (so the timed
phase is all cache hits and spends no quota), then hammers `POST /ask`.

```bash
# In one shell: start the server
uvicorn app.main:app

# In another: 50 concurrent clients for 30s
python -m eval.loadtest --url http://127.0.0.1:8000 --concurrency 50 --duration 30
```

Result (50 concurrent / 30 s, 100% cache hits, fresh DB →
[`results/loadtest_after_c50.md`](results/loadtest_after_c50.md)):

| Metric | Value |
| --- | --- |
| Requests | 2251 (0 errors) |
| Cache hit rate | 100% |
| Throughput | 74.3 req/s |
| Latency p50 / p95 / p99 | 677 / 780 / 889 ms |

> **Reading the latency.** The sub-second p50 here is **queueing under
> saturation, not cache-lookup cost.** This is a single process and embedding is
> CPU-bound under the GIL, so requests serialize and per-request latency ≈
> concurrency ÷ throughput (50 ÷ 74.3 ≈ 0.7 s). An *unloaded* cache hit returns in
> ~16 ms (see the 1-client row in the sweep below, or
> [`results/workload_results.md`](results/workload_results.md)). The point this
> demonstrates is sustained throughput with zero errors and zero LLM calls; lower
> tail latency comes from running more processes/replicas.

### Performance tuning

Two measured, low-risk changes on the hit path: **SQLite WAL +
`synchronous=NORMAL`** (every hit commits a `last_accessed` / `hit_count` update;
the default rollback journal fsyncs the whole DB each time, WAL turns that into a
small append) and **`torch.set_num_threads(1)` at startup** (under the request
threadpool, per-call BLAS threads oversubscribe the CPU).

Before/after on the same machine, each run against a fresh database
(concurrency × 30 s, 100% cache hits):

| Clients | Before req/s | After req/s | Before p95 | After p95 |
| --- | --- | --- | --- | --- |
| 1  | 6.8 | 53.3 | 364 ms   | 36 ms  |
| 10 | 5.4 | 74.5 | 4774 ms  | 184 ms |
| 50 | 6.1 | 74.3 | 18293 ms | 780 ms |

Source files: `results/loadtest_before_c{1,10,50}.md` and
`results/loadtest_after_c{1,10,50}.md`. "Before" is commit `b7041e2` (no WAL, no
torch pin); "after" is the current code.

The gap is this large partly because the dev machine stores the DB on a
OneDrive-synced path, where the pre-WAL per-hit `fsync` is especially expensive —
WAL + `synchronous=NORMAL` drops that commit to ~0.1 ms. On faster storage the
absolute win is smaller, but the direction holds. Past the single-process GIL +
CPU-bound embedding ceiling, horizontal scale (`uvicorn --workers N` or replicas)
is the next step — each worker holds its own in-memory index and its own
`/stats` counters.

---

## Evaluation

### How the threshold was chosen

The cosine `THRESHOLD` (**0.85**) is the result of three evaluations that pull in
different directions — read this first, then the detail below:

1. **QQP threshold sweep** says the strict precision-first winner is **0.98**, but
   recall there is only ~7%, so the cache would almost never hit. QQP is a hard,
   noisily-labelled benchmark — a conservative *lower bound*, not a usable value.
2. **Paraphrase/control workload** shows a wide separation gap (true paraphrases
   0.48–0.94 vs. top unrelated control 0.37), so anything in **0.78–0.82** would
   already capture most paraphrases with zero control collisions.
3. **Adversarial false-positive analysis** shows the real risk is not unrelated
   topics but *near-misses* (negation, swapped numbers/entities). Pushing the
   threshold lower to chase recall lets more of those through.

**0.85** is the balance point: it sits above the workload's "free recall" band for
a safety margin against near-misses, while staying far below QQP's unusable 0.98.
It is a deliberate, documented trade-off, not a tuned-to-the-data number.

### Threshold sweep (QQP)

`eval/qqp_sweep.py` calibrates the cosine threshold on the
[Quora Question Pairs](https://huggingface.co/datasets/nyu-mll/glue) (QQP)
*validation* split. It embeds ~1000 balanced pairs (500 duplicate / 500 not,
seed 42) with the same normalized `all-MiniLM-L6-v2` model the service uses,
sweeps the threshold from 0.60 to 0.98 (step 0.02), and reports precision and
recall at each point. Outputs: `results/threshold_sweep.csv` and
`results/pr_curve.png`. It makes **no API calls** and caches per-pair cosines, so
reruns are free.

```bash
python -m eval.qqp_sweep
```

Selected points from the sweep:

| threshold | precision | recall |
| --- | --- | --- |
| 0.80 | 0.80 | 0.74 |
| 0.85 | ~0.83 | ~0.60 |
| 0.90 | 0.88 | 0.42 |
| 0.92 | 0.90 | 0.32 |
| 0.96 | 0.95 | 0.15 |
| 0.98 | 0.97 | 0.07 |

**Caveat — why we do not blindly adopt the sweep's "winner."** The
precision-first rule (max recall where precision ≥ 0.95) lands on **0.98**, but
recall there is only ~7%: the cache would almost never hit. QQP is a deliberately
hard benchmark full of lexically-similar-but-not-duplicate "hard negatives" with
known-noisy labels, so precision is capped at moderate thresholds. QQP
duplicate-detection is stricter than "is this a safe paraphrase to reuse a cached
answer for," so this sweep is a **conservative lower bound**, not the production
value.

The default `THRESHOLD` is therefore **0.85** — see the paraphrase workload and
the adversarial false-positive analysis below, which are more representative of
real cache usage and are what the final value is based on.

### Workload (paraphrase + control)

`eval/workload.py` drives the **real** `SemanticCache` (real embedder +
`DiskCachedLLM(GeminiLLM)`) on a small, **synthetic, hand-written** workload
(*curated, not LLM-generated*): **6 base questions**, **18 paraphrases** that
should hit, and **10 unrelated controls** that should miss. Bases are seeded as
misses into a throwaway database, then paraphrases and controls are probed. LLM
responses are disk-cached, so only the first (cold) run spends free-tier quota.
Outputs: [`results/workload_results.md`](results/workload_results.md) and
[`results/control_results.md`](results/control_results.md) (plus `workload.csv`
/ `workload.json`).

```bash
python -m eval.workload
```

Results at the current `THRESHOLD = 0.85`:

| Metric | Value |
| --- | --- |
| Paraphrase hit-rate | 50.0% (9/18) |
| Control false-hit-rate | 0.0% (0/10) |
| Hit latency (median) | ~17 ms |
| Miss latency (median) | ~3.8 s (live LLM call) |
| Median hit speedup | ~226× |
| Min paraphrase similarity | 0.4808 |
| Max control similarity | 0.3738 |

**Separation gap.** Every true paraphrase scores **0.48–0.94** while the
closest unrelated control tops out at **0.37** — a wide margin. Lowering the
threshold toward **~0.78–0.82** would recover most of the missed paraphrases
while keeping control false-hits at zero on this set, which agrees with the
industry sweet spot and contrasts with QQP's ultra-conservative 0.98.

> **Read the 0% control false-hit-rate honestly.** The 10 controls are simply
> *unrelated* questions (max similarity 0.37), so this result only shows that
> obviously-different topics don't collide — a sanity check, not a safety proof.
> The result that actually stress-tests the cache is the **adversarial +
> QQP-harvested false-positive analysis below**, which uses *near-misses*
> (swapped numbers/entities, negation) where the questions look almost identical.
> That is what finally locks the threshold.

### False positives (where the cache is wrong)

A **false positive** is a cache *hit* that should have been a *miss*: two
questions whose similarity clears the threshold but which actually mean different
things. This is the failure mode that matters most — it returns a **wrong**
answer. `eval/false_positives.py` quantifies it two ways (embeddings only, **no
API calls**):

```bash
python -m eval.false_positives
```

**1. Harvested from QQP.** Among the 500 non-duplicate pairs, how many clear the
threshold (→ [`results/false_positives.csv`](results/false_positives.csv)):

| Threshold | False positives | FP rate | Recall (true duplicates caught) |
| --- | --- | --- | --- |
| 0.85 | 60 / 500 | 12.0% | 59.2% |
| 0.90 | 28 / 500 | 5.6% | 42.2% |
| 0.95 | 8 / 500 | 1.6% | 18.4% |

Concrete examples of those harvested QQP false positives at 0.85 — real pairs
labeled *not duplicate* whose similarity clears the threshold (→
[`results/qqp_false_positives.csv`](results/qqp_false_positives.csv)):

| Similarity | Question A | Question B |
| --- | --- | --- |
| 0.9660 | rehab center near **Johnson County** GA | rehab center near **Banks County** GA |
| 0.9603 | Sennheiser CX-275s or Sony **MDR-XB50AP**? | Sennheiser CX-275s or Sony **MDR-XB30EX**? |
| 0.9531 | innovations **Commerce Bank** is coming out with in 2016 | innovations **Associated Bank** is coming out with in 2016 |
| 0.9525 | rehab center in **Walker County** GA | rehab center in **Randolph County** GA |
| 0.9415 | Drug/Alcohol Rehab Center in **Kenai Peninsula** County AK | Drug/Alcohol Rehab Center in **Anchorage** County AK |

These are the same named-entity failure mode as the hand-written cases below:
near-identical phrasing, one swapped entity, very high cosine. (QQP labels are
also noisy, so some "false positives" here are arguably true paraphrases — which
is exactly why the QQP FP rate is a pessimistic upper bound.)

**2. Hand-written adversarial cases** — near-identical wording, different meaning
(→ [`results/adversarial_cases.csv`](results/adversarial_cases.csv)):

| Category | Pair | Similarity | Hit @0.85 / .90 / .95 |
| --- | --- | --- | --- |
| number-swap | refund within **30** vs **60** days | 0.9235 | ✗ / ✗ / ok |
| number-swap | price for **1** vs **10** users | 0.8678 | ✗ / ok / ok |
| negation | smoking **allowed** vs **not allowed** | 0.9895 | ✗ / ✗ / ✗ |
| negation | software **free** vs **not free** | 0.9703 | ✗ / ✗ / ✗ |
| named-entity | capital of **Australia** vs **Austria** | 0.7104 | ok / ok / ok |
| named-entity | visa to **Iran** vs **Iraq** | 0.7490 | ok / ok / ok |
| named-entity | CEO of **Google** vs **Apple** | 0.7382 | ok / ok / ok |

(✗ = a false hit at that threshold; `ok` = correctly misses.)

**What this tells us:**

- **Negation is the worst case.** "Is X allowed?" vs "is X *not* allowed?" scores
  0.97–0.99 and false-hits at **every** threshold, including 0.95. Raising the
  threshold does not fix it — the embedding model simply does not encode negation
  strongly. This is a genuine, documented limitation of pure similarity caching.
- **Number swaps** false-hit at 0.85–0.90 but are the one class a cheap guard can
  catch (see below).
- **Named-entity swaps already miss** — the model separates Australia/Austria,
  Iran/Iraq and Google/Apple to 0.71–0.75, safely under all thresholds.

**Optional numeric-token guard (measured, not shipped).** The script also
evaluates a guard that refuses a hit unless the numeric tokens in both questions
match. It removes both number-swap adversarials, but on QQP it is **net
negative**: at 0.85 it removes only 4 of 60 false positives while dropping recall
59.2% → 56.6% — i.e. to block **4** wrong matches it also blocks **~13** correct
ones (≈13 of 500 true duplicates). Because it trades away more good hits than bad
and adds complexity to the hit path, it is kept as a **documented eval finding,
not wired into the live cache.**

**Final threshold decision.** `THRESHOLD` is locked at **0.85**. The realistic
paraphrase workload showed **zero** false hits with a wide separation gap there,
and QQP's 12% FP rate is a pessimistic upper bound measured on deliberately hard
near-duplicates. 0.85 maximizes real hit-rate while staying safe on representative
traffic; the residual negation risk is inherent to embedding similarity at **any**
threshold and is documented rather than papered over with a higher cutoff.

> **Latency caveat (eval script only).** The ~3.8 s miss latency is only
> realistic on a *cold* run that actually calls Gemini. The **eval scripts** wrap
> the LLM in `DiskCachedLLM`, so on reruns their misses are served from the
> on-disk cache in milliseconds — the headline speedup there only reflects the
> first run. The **live service does not** wrap Gemini in `DiskCachedLLM` (see
> [Design decisions](#design-decisions)), so a genuine cache *miss* in production
> always pays the full ~seconds LLM latency; only true cache *hits* are the
> ~17 ms path.

---

## Design decisions

- **Hard scope + soft similarity.** An entry is only reusable when `tenant_id`,
  `model`, and `prompt_hash = sha256(system_prompt)` all match exactly; *within*
  that scope, reuse is decided by cosine similarity ≥ `THRESHOLD`. Hard metadata
  boundaries prevent cross-tenant/model/prompt leakage; soft similarity is what
  makes paraphrases hit.
- **Local embeddings.** `all-MiniLM-L6-v2` runs in-process — free, private, and
  no per-embedding API cost or network dependency.
- **SQLite + in-memory NumPy index.** SQLite is the durable store; a per-scope
  NumPy matrix gives fast dot-product lookup. Simple and dependency-light for a
  single-node service.
- **`DiskCachedLLM` is eval-only, not in the live service.** It has no TTL, so
  wrapping the live LLM in it would serve stale answers after an entry expired
  (fixed by calling Gemini directly). It exists purely to make eval reruns free.
- **`THRESHOLD = 0.85`.** A deliberate trade-off across three evaluations — see
  [How the threshold was chosen](#how-the-threshold-was-chosen).
- **SQLite WAL + `synchronous=NORMAL`, and a single torch thread.** Both are
  measured throughput changes — per-hit commit cost drops ~8 ms → ~0.1 ms, and
  pinning torch to one thread avoids BLAS oversubscription under the request
  threadpool. See [Performance tuning](#performance-tuning).
- **`google-genai` SDK, model `gemini-3.5-flash-lite`.** The current SDK (not the
  deprecated `google-generativeai`) and a free-tier model, both overridable by
  env var.

---

## Limitations

Known limitations: single process, in-memory similarity index, no
authentication, `/stats` counters reset on restart. Evaluation uses a synthetic
paraphrase workload and the QQP dataset (which has noisy labels).

**Semantic false positives.** Because matching is pure embedding similarity, the
cache can wrongly reuse an answer for a question that is worded almost identically
but means something different. The sharpest case is **negation** ("is X allowed?"
vs "is X *not* allowed?"), which scores ~0.97–0.99 and false-hits at every usable
threshold — raising `THRESHOLD` does not fix it. Number swaps ("30 days" vs "60
days") are catchable by a numeric-token guard (measured in `eval/false_positives.py`
but not shipped). See [Evaluation → False positives](#false-positives-where-the-cache-is-wrong).
