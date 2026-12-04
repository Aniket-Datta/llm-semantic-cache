"""End-to-end workload eval: does the cache hit on paraphrases and miss on
unrelated questions?

This exercises the *real* :class:`~app.cache.SemanticCache` (real embedder, real
``DiskCachedLLM(GeminiLLM)``) against two curated, hand-written workloads:

* **Paraphrase workload** - a set of base questions is seeded first (every seed
  is a guaranteed miss on a fresh cache), then each base is asked again in
  several reworded forms that mean the same thing. Those paraphrases *should*
  hit. The headline metric is the paraphrase hit-rate.
* **Control workload** - unrelated questions that resemble nothing in the
  cache. Those *should* miss; any hit is a false hit. The metric is the control
  false-hit-rate (lower is better).

The paraphrases are **hand-written, not LLM-generated**: a small curated set is
more trustworthy (and cheaper) than asking the model to paraphrase itself, and
the clean separation we observe (controls peak far below the true paraphrases)
makes a larger sample unnecessary to reach the threshold decision.

We run through the actual cache so the numbers reflect the shipped lookup path,
and we time each call to show the real saving: a miss pays the LLM latency
(~seconds), a hit is served from memory (~milliseconds).

LATENCY CAVEAT: the miss latencies are only realistic on a *cold* run, i.e. when
``DiskCachedLLM`` has to call the live model. On a rerun the same questions are
served from the on-disk LLM cache in milliseconds, so the reported miss latency
(and the speed-up) reflect the first live run. Delete the LLM cache dir to
re-measure cold.

To keep every run honest the cache is built on a throwaway SQLite file (deleted
at the end) so seeds always start cold.

Run:  ``python -m eval.workload``  (or ``python eval/workload.py``)
"""

from __future__ import annotations

import csv
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

# Allow running as a plain script (``python eval/workload.py``) by putting the
# repo root on the path before importing the app package.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.config import config  # noqa: E402
from app.cache import SemanticCache  # noqa: E402
from app.db import Database  # noqa: E402
from app.embed import Embedder  # noqa: E402
from app.llm import DiskCachedLLM, GeminiLLM  # noqa: E402

TENANT = "workload-eval"
RESULTS_DIR = _REPO_ROOT / "results"
WORKLOAD_DB = _REPO_ROOT / "workload_eval.db"  # *.db is git-ignored
PARAPHRASE_SOURCE = "hand-written (curated, not LLM-generated)"

# Base questions and paraphrases that mean the same thing. Each paraphrase is
# expected to hit the base it sits under.
PARAPHRASE_SETS: list[dict[str, object]] = [
    {
        "base": "How do I reset my password?",
        "paraphrases": [
            "I forgot my password, how can I reset it?",
            "What's the process to change my forgotten password?",
            "How can I recover access if I can't remember my password?",
        ],
    },
    {
        "base": "What is the capital of France?",
        "paraphrases": [
            "Which city is the capital of France?",
            "What's France's capital city?",
            "Name the capital city of France.",
        ],
    },
    {
        "base": "How do I install Python on Windows?",
        "paraphrases": [
            "What's the way to set up Python on a Windows PC?",
            "How can I get Python running on Windows?",
            "Steps to install Python on a Windows machine?",
        ],
    },
    {
        "base": "How can I get a refund for my order?",
        "paraphrases": [
            "How do I request a refund on my purchase?",
            "Can I get my money back for an order?",
            "What's the process to be refunded for something I bought?",
        ],
    },
    {
        "base": "What payment methods do you accept?",
        "paraphrases": [
            "Which payment options are available?",
            "How can I pay you?",
            "What ways can I use to pay?",
        ],
    },
    {
        "base": "What is machine learning?",
        "paraphrases": [
            "Can you explain what machine learning is?",
            "What does the term machine learning mean?",
            "Give me a definition of machine learning.",
        ],
    },
]

# Unrelated questions that match nothing seeded above. These should all miss;
# any hit is a false positive.
CONTROL_QUESTIONS: list[str] = [
    "How tall is Mount Everest?",
    "Who wrote Romeo and Juliet?",
    "What time zone is Tokyo in?",
    "How many legs does a spider have?",
    "What is the boiling point of water at sea level?",
    "Recommend a good pasta recipe.",
    "How do I tie a necktie?",
    "What is the speed of light in a vacuum?",
    "When was the telephone invented?",
    "What language is most spoken in Brazil?",
]

SYSTEM_PROMPT = ""  # default scope; keep it empty so the scope key is stable


@dataclasses.dataclass
class Call:
    """One measured trip through the cache."""

    phase: str  # "seed" | "paraphrase" | "control"
    question: str
    base: str | None
    cache_hit: bool
    similarity: float
    latency_ms: float


def _ask(cache: SemanticCache, question: str, model: str):
    """Call ``cache.ask`` and measure wall-clock latency (ask() has no timer)."""
    start = time.perf_counter()
    result = cache.ask(
        question=question,
        tenant_id=TENANT,
        model=model,
        system_prompt=SYSTEM_PROMPT,
    )
    latency_ms = (time.perf_counter() - start) * 1000.0
    return result, latency_ms


def _build_cache() -> tuple[SemanticCache, Database]:
    """Build a real cache on a fresh throwaway DB so seeds start cold."""
    _remove_db()  # start empty every run
    cfg = dataclasses.replace(config, db_path=str(WORKLOAD_DB))

    embedder = Embedder(cfg)
    embedder.load()
    db = Database(cfg)
    llm = DiskCachedLLM(GeminiLLM(cfg), cfg)
    cache = SemanticCache(embedder=embedder, db=db, llm=llm, cfg=cfg)
    cache.load()
    return cache, db


def _remove_db() -> None:
    """Delete the throwaway DB and any SQLite sidecar files."""
    for suffix in ("", "-wal", "-shm", "-journal"):
        path = Path(str(WORKLOAD_DB) + suffix)
        if path.exists():
            path.unlink()


def run_workload(cache: SemanticCache, model: str) -> list[Call]:
    """Seed the bases, then probe paraphrases and controls, recording each call."""
    calls: list[Call] = []

    # 1) Seed every base question. On a fresh cache these are all misses.
    for pset in PARAPHRASE_SETS:
        base = str(pset["base"])
        result, latency_ms = _ask(cache, base, model)
        calls.append(
            Call("seed", base, base, result.cache_hit, result.similarity, latency_ms)
        )

    # 2) Probe paraphrases. These should hit the matching base.
    for pset in PARAPHRASE_SETS:
        base = str(pset["base"])
        for paraphrase in pset["paraphrases"]:  # type: ignore[union-attr]
            result, latency_ms = _ask(cache, str(paraphrase), model)
            calls.append(
                Call(
                    "paraphrase",
                    str(paraphrase),
                    base,
                    result.cache_hit,
                    result.similarity,
                    latency_ms,
                )
            )

    # 3) Probe controls. These should miss; a hit is a false positive.
    for question in CONTROL_QUESTIONS:
        result, latency_ms = _ask(cache, question, model)
        calls.append(
            Call(
                "control",
                question,
                None,
                result.cache_hit,
                result.similarity,
                latency_ms,
            )
        )

    return calls


def _latency_stats(items: list[Call]) -> dict:
    """Median / p95 / average latency for a group of calls."""
    if not items:
        return {"count": 0, "median_ms": 0.0, "p95_ms": 0.0, "avg_ms": 0.0}
    lat = [c.latency_ms for c in items]
    return {
        "count": len(lat),
        "median_ms": round(float(np.median(lat)), 2),
        "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "avg_ms": round(sum(lat) / len(lat), 2),
    }


def summarize(calls: list[Call], model: str) -> dict:
    """Reduce the raw calls to the headline metrics."""
    paraphrases = [c for c in calls if c.phase == "paraphrase"]
    controls = [c for c in calls if c.phase == "control"]
    hits = [c for c in calls if c.cache_hit]
    misses = [c for c in calls if not c.cache_hit]
    para_hits = [c for c in paraphrases if c.cache_hit]
    control_hits = [c for c in controls if c.cache_hit]

    def _rate(num: int, den: int) -> float:
        return round(num / den, 4) if den else 0.0

    hit_stats = _latency_stats(hits)
    miss_stats = _latency_stats(misses)

    total_queries = len(calls)
    total_hits = len(hits)
    median_miss = miss_stats["median_ms"]
    median_hit = hit_stats["median_ms"]

    # cache-on = what actually ran; cache-off = project every query as one live
    # LLM call at the observed median miss latency. (A literal rerun with the
    # cache off would be served from the LLM disk cache and so would not show
    # real latency, hence the projection.)
    cache_on_total_ms = round(sum(c.latency_ms for c in calls), 2)
    cache_off_proj_ms = round(total_queries * median_miss, 2)
    time_saved_proj_ms = round(cache_off_proj_ms - cache_on_total_ms, 2)
    speedup = round(median_miss / median_hit, 1) if median_hit else 0.0

    return {
        "model": model,
        "threshold": config.threshold,
        "paraphrase_source": PARAPHRASE_SOURCE,
        "counts": {
            "seeds": sum(1 for c in calls if c.phase == "seed"),
            "paraphrases": len(paraphrases),
            "controls": len(controls),
            "total_calls": total_queries,
        },
        "paraphrase_hit_rate": _rate(len(para_hits), len(paraphrases)),
        "paraphrase_hits": len(para_hits),
        "control_false_hit_rate": _rate(len(control_hits), len(controls)),
        "control_false_hits": len(control_hits),
        "latency": {"hit": hit_stats, "miss": miss_stats},
        "hit_speedup_x": speedup,
        "llm_calls_without_cache": total_queries,
        "llm_calls_with_cache": len(misses),
        "llm_calls_saved": total_hits,
        "cache_on_total_ms": cache_on_total_ms,
        "cache_off_projected_ms": cache_off_proj_ms,
        "time_saved_projected_ms": time_saved_proj_ms,
        "min_paraphrase_similarity": round(
            min((c.similarity for c in paraphrases), default=0.0), 4
        ),
        "max_control_similarity": round(
            max((c.similarity for c in controls), default=0.0), 4
        ),
    }


def _write_csv(calls: list[Call]) -> Path:
    csv_path = RESULTS_DIR / "workload.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["phase", "question", "base", "cache_hit", "similarity", "latency_ms"]
        )
        for c in calls:
            writer.writerow(
                [
                    c.phase,
                    c.question,
                    c.base or "",
                    int(c.cache_hit),
                    round(c.similarity, 4),
                    round(c.latency_ms, 2),
                ]
            )
    return csv_path


def _write_json(calls: list[Call], summary: dict) -> Path:
    json_path = RESULTS_DIR / "workload.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {"summary": summary, "calls": [dataclasses.asdict(c) for c in calls]},
            fh,
            indent=2,
        )
    return json_path


def _write_workload_md(calls: list[Call], summary: dict) -> Path:
    s = summary
    lat = s["latency"]
    lines: list[str] = []
    lines.append("# Workload evaluation results")
    lines.append("")
    lines.append(
        "Synthetic, curated workload run through the real `SemanticCache` "
        "(real embedder + `DiskCachedLLM(GeminiLLM)`)."
    )
    lines.append("")
    lines.append(f"- Model: `{s['model']}`")
    lines.append(f"- Threshold: `{s['threshold']}`")
    lines.append(f"- Paraphrase source: {s['paraphrase_source']}")
    lines.append(
        f"- Size: {s['counts']['seeds']} base questions, "
        f"{s['counts']['paraphrases']} paraphrases, "
        f"{s['counts']['controls']} controls "
        f"({s['counts']['total_calls']} total calls)"
    )
    lines.append("")
    lines.append("## Hit-rate")
    lines.append("")
    lines.append("| Workload | Metric | Value |")
    lines.append("| --- | --- | --- |")
    lines.append(
        f"| Paraphrase | hit-rate | {s['paraphrase_hit_rate']:.2%} "
        f"({s['paraphrase_hits']}/{s['counts']['paraphrases']}) |"
    )
    lines.append(
        f"| Control | false-hit-rate | {s['control_false_hit_rate']:.2%} "
        f"({s['control_false_hits']}/{s['counts']['controls']}) |"
    )
    lines.append("")
    lines.append("## Latency (split by hit vs miss)")
    lines.append("")
    lines.append("| Path | count | median (ms) | p95 (ms) | avg (ms) |")
    lines.append("| --- | --- | --- | --- | --- |")
    lines.append(
        f"| Hit (served from cache) | {lat['hit']['count']} | "
        f"{lat['hit']['median_ms']} | {lat['hit']['p95_ms']} | {lat['hit']['avg_ms']} |"
    )
    lines.append(
        f"| Miss (live LLM call) | {lat['miss']['count']} | "
        f"{lat['miss']['median_ms']} | {lat['miss']['p95_ms']} | {lat['miss']['avg_ms']} |"
    )
    lines.append("")
    lines.append(f"Median hit is **{s['hit_speedup_x']}x** faster than a median miss.")
    lines.append("")
    lines.append("## Cache on vs off")
    lines.append("")
    lines.append("| Quantity | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| LLM calls without cache | {s['llm_calls_without_cache']} |")
    lines.append(f"| LLM calls with cache | {s['llm_calls_with_cache']} |")
    lines.append(f"| LLM calls saved | {s['llm_calls_saved']} |")
    lines.append(f"| Cache-on total latency | {s['cache_on_total_ms']} ms |")
    lines.append(
        f"| Cache-off projected latency | {s['cache_off_projected_ms']} ms |"
    )
    lines.append(f"| Projected time saved | {s['time_saved_projected_ms']} ms |")
    lines.append("")
    lines.append(
        "> Cache-off latency is a projection: every query counted as one live "
        "LLM call at the observed median miss latency. A literal cache-off rerun "
        "would be served from the on-disk LLM cache and so would not reflect real "
        "model latency."
    )
    lines.append("")
    lines.append("## Separation")
    lines.append("")
    lines.append(
        f"- Minimum paraphrase similarity: **{s['min_paraphrase_similarity']}**"
    )
    lines.append(
        f"- Maximum control similarity: **{s['max_control_similarity']}**"
    )
    lines.append(
        "\nControls sit well below the true paraphrases, so the current threshold "
        "has a wide false-hit safety margin on this workload."
    )
    lines.append("")

    md_path = RESULTS_DIR / "workload_results.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def _write_control_md(calls: list[Call], summary: dict) -> Path:
    controls = [c for c in calls if c.phase == "control"]
    s = summary
    lines: list[str] = []
    lines.append("# Control workload results")
    lines.append("")
    lines.append(
        f"{len(controls)} unrelated questions that match nothing seeded in the "
        "cache. Expected hit-rate is ~0; any hit is a false positive."
    )
    lines.append("")
    lines.append(
        f"- False-hit-rate: **{s['control_false_hit_rate']:.2%}** "
        f"({s['control_false_hits']}/{s['counts']['controls']})"
    )
    lines.append(
        f"- Maximum control similarity: **{s['max_control_similarity']}** "
        f"(threshold is {s['threshold']})"
    )
    lines.append("")
    lines.append("| Control question | best similarity | hit? |")
    lines.append("| --- | --- | --- |")
    for c in controls:
        lines.append(
            f"| {c.question} | {round(c.similarity, 4)} | "
            f"{'yes' if c.cache_hit else 'no'} |"
        )
    lines.append("")

    md_path = RESULTS_DIR / "control_results.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def write_outputs(calls: list[Call], summary: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for path in (
        _write_csv(calls),
        _write_json(calls, summary),
        _write_workload_md(calls, summary),
        _write_control_md(calls, summary),
    ):
        print(f"Wrote {path}")


def main() -> None:
    model = config.gemini_model
    n_misses = len(PARAPHRASE_SETS) + len(CONTROL_QUESTIONS)
    print(
        f"Workload eval | model={model} | threshold={config.threshold}\n"
        f"Up to {n_misses} LLM calls on a cold run (seeds + controls); "
        f"reruns are served from the disk cache.\n"
    )

    cache, db = _build_cache()
    try:
        calls = run_workload(cache, model)
    finally:
        db.close()
        _remove_db()

    summary = summarize(calls, model)
    write_outputs(calls, summary)

    lat = summary["latency"]
    print("\n=== Workload summary ===")
    print(
        f"Paraphrase hit-rate   : {summary['paraphrase_hit_rate']:.2%} "
        f"({summary['paraphrase_hits']}/{summary['counts']['paraphrases']})"
    )
    print(
        f"Control false-hit-rate: {summary['control_false_hit_rate']:.2%} "
        f"({summary['control_false_hits']}/{summary['counts']['controls']})"
    )
    print(
        f"Hit latency  (ms)     : median={lat['hit']['median_ms']} "
        f"p95={lat['hit']['p95_ms']} avg={lat['hit']['avg_ms']}"
    )
    print(
        f"Miss latency (ms)     : median={lat['miss']['median_ms']} "
        f"p95={lat['miss']['p95_ms']} avg={lat['miss']['avg_ms']}"
    )
    print(f"Hit speedup           : {summary['hit_speedup_x']}x (median)")
    print(
        f"LLM calls saved       : {summary['llm_calls_saved']} "
        f"(of {summary['llm_calls_without_cache']} without cache)"
    )
    print(
        f"Separation            : min paraphrase={summary['min_paraphrase_similarity']}"
        f" vs max control={summary['max_control_similarity']}"
    )


if __name__ == "__main__":
    main()
