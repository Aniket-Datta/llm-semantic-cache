# llm-semantic-cache

A FastAPI service that answers repeated or paraphrased questions from a
**semantic similarity cache** instead of calling the LLM. On a cache hit it
returns a stored answer in milliseconds and makes **no LLM call**; on a miss it
calls the LLM, stores the question/embedding/answer, and returns the new answer.

- Embeddings: `sentence-transformers` (`all-MiniLM-L6-v2`, runs locally, free)
- Similarity search: NumPy (cosine == dot product on normalized vectors)
- Storage: SQLite
- LLM (on a miss): Gemini free tier via the `google-genai` SDK
- Tests: pytest · Container: Docker

> Status: **Phase 3 (evaluation: QQP threshold sweep + paraphrase/control workload) complete.**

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
pip install -r requirements.txt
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

## Evaluation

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

The default `THRESHOLD` is therefore kept at **0.85** pending the paraphrase
workload and the adversarial false-positive analysis, which are more
representative of real cache usage. The final recommended value is set after
those runs.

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
closest unrelated control tops out at **0.37** — a wide margin. At 0.85 the cache
is very safe (zero false hits) but leaves hits on the table: lowering the
threshold toward **~0.78–0.82** would recover most of the missed paraphrases
while keeping control false-hits at zero on this set. This agrees with the
industry sweet spot and contrasts with QQP's ultra-conservative 0.98. The
adversarial false-positive analysis (next) is what finally locks the value.

> **Latency caveat.** The ~3.8 s miss latency is only realistic on a *cold* run
> that actually calls Gemini. Reruns are served from the on-disk LLM cache and
> return in milliseconds, so the headline speedup only reflects the first run.

---

## Limitations

To be expanded as the project progresses. Known from the start: single process,
in-memory similarity index, no authentication, `/stats` counters reset on
restart. Evaluation uses a synthetic paraphrase workload and the QQP dataset
(which has noisy labels) — details in Phase 3.
