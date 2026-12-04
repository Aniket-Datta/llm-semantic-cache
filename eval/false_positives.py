"""False-positive check: show where the cache is wrong and how threshold controls it.

A "false positive" here is a cache HIT that should have been a MISS: two
questions whose cosine similarity clears the threshold but which actually mean
different things. Serving a cached answer for one of these returns a WRONG
answer, so false positives are the failure mode we most care about.

What this does, end to end:
  1. Harvest FPs from QQP: reuse the SAME balanced validation subsample and
     per-pair cosine similarities as eval/qqp_sweep.py (shared cache). A pair
     labeled "not duplicate" (label 0) whose similarity >= threshold is a false
     positive. We count these at thresholds 0.85 / 0.90 / 0.95.
  2. Hand-written adversarial cases: pairs that are deliberately almost-identical
     in wording but different in meaning -- number swaps, negation, and named
     entities. Each SHOULD miss; a hit is a false positive.
  3. Optional numeric-token guard: refuse a hit unless the numeric tokens in the
     two questions match. We measure how many false positives it removes and what
     it costs in recall (true duplicates it wrongly blocks).
  4. Write a false-positives-vs-threshold table to results/false_positives.csv
     and the per-case adversarial detail to results/adversarial_cases.csv.

This script makes NO LLM/API calls -- embeddings only, so it is free to run and
reuses the cached QQP similarities from the sweep when present.

Run from the repo root:
    python -m eval.false_positives
    # or
    python eval/false_positives.py
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np

# Make `import app...` / `import eval...` work as a module or a bare script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.config import config  # noqa: E402
from app.embed import Embedder  # noqa: E402
from eval.qqp_sweep import SEED, N_PER_CLASS, compute_sims, load_pairs  # noqa: E402

# Thresholds the plan asks us to report FP counts at.
REPORT_THRESHOLDS = (0.85, 0.90, 0.95)

_RESULTS_DIR = _REPO_ROOT / "results"
_CSV_PATH = _RESULTS_DIR / "false_positives.csv"
_ADV_CSV_PATH = _RESULTS_DIR / "adversarial_cases.csv"
_QQP_FP_CSV_PATH = _RESULTS_DIR / "qqp_false_positives.csv"

# How many real QQP false-positive pairs to surface as concrete examples.
QQP_FP_EXAMPLES = 10
# Threshold at which we harvest the example QQP false positives (the shipped one).
QQP_FP_EXAMPLE_THRESHOLD = 0.85

# --- hand-written adversarial pairs -----------------------------------------
# Each pair is near-identical in wording but DIFFERENT in meaning, so a cache
# hit on either would return a wrong answer. category labels group them for the
# README write-up.
ADVERSARIAL_CASES: list[dict[str, str]] = [
    {
        "category": "number-swap",
        "a": "Can I get a refund within 30 days of purchase?",
        "b": "Can I get a refund within 60 days of purchase?",
    },
    {
        "category": "number-swap",
        "a": "What is the monthly price for 1 user?",
        "b": "What is the monthly price for 10 users?",
    },
    {
        "category": "negation",
        "a": "Is smoking allowed in the hotel rooms?",
        "b": "Is smoking not allowed in the hotel rooms?",
    },
    {
        "category": "negation",
        "a": "Is the software free to use?",
        "b": "Is the software not free to use?",
    },
    {
        "category": "named-entity",
        "a": "What is the capital of Australia?",
        "b": "What is the capital of Austria?",
    },
    {
        "category": "named-entity",
        "a": "How do I apply for a visa to Iran?",
        "b": "How do I apply for a visa to Iraq?",
    },
    {
        "category": "named-entity",
        "a": "Who is the current CEO of Google?",
        "b": "Who is the current CEO of Apple?",
    },
]

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def numeric_tokens(text: str) -> frozenset[str]:
    """Numeric tokens in a question (e.g. {'30'}). Empty set when there are none."""
    return frozenset(_NUM_RE.findall(text))


def numeric_mismatch(a: str, b: str) -> bool:
    """True when the two questions carry a DIFFERENT set of numbers.

    This is the predicate the optional numeric-token guard blocks on: a hit is
    refused when the numbers disagree (e.g. "30 days" vs "60 days"). Two
    questions with no numbers at all never mismatch, so the guard is a no-op for
    negation / named-entity cases -- which is exactly its (honest) limitation.
    """
    return numeric_tokens(a) != numeric_tokens(b)


def harvest_qqp() -> dict:
    """Load the shared QQP subsample + cosine sims; precompute numeric mismatch."""
    q1, q2, labels = load_pairs(N_PER_CLASS, SEED)
    cache_path = Path(config.embed_cache_dir) / f"qqp_sims_n{labels.size}_seed{SEED}.npz"
    sims = compute_sims(q1, q2, cache_path)
    mismatch = np.array([numeric_mismatch(a, b) for a, b in zip(q1, q2)], dtype=bool)
    return {"q1": q1, "q2": q2, "labels": labels, "sims": sims, "mismatch": mismatch}


def qqp_false_positive_examples(
    qqp: dict, threshold: float = QQP_FP_EXAMPLE_THRESHOLD, top_n: int = QQP_FP_EXAMPLES
) -> list[dict]:
    """Surface the top-N REAL QQP false-positive pairs at a threshold.

    A false positive is a pair labeled "not duplicate" (label 0) whose cosine
    similarity clears the threshold -- i.e. the cache would wrongly reuse one
    question's answer for the other. We return them sorted by similarity
    (worst/most-confident first) so the README can show concrete, dataset-sourced
    wrong matches rather than only hand-written ones.
    """
    labels = qqp["labels"]
    sims = qqp["sims"]
    q1 = qqp["q1"]
    q2 = qqp["q2"]
    fp_idx = np.flatnonzero((sims >= threshold) & (labels == 0))
    # Sort by similarity descending (most confident wrong matches first).
    fp_idx = fp_idx[np.argsort(-sims[fp_idx])]
    examples: list[dict] = []
    for i in fp_idx[:top_n]:
        examples.append(
            {
                "threshold": round(float(threshold), 2),
                "similarity": round(float(sims[i]), 4),
                "question_a": q1[i],
                "question_b": q2[i],
                "qqp_label": "not_duplicate",
            }
        )
    return examples


def adversarial_sims() -> np.ndarray:
    """Per-case cosine similarity for the hand-written adversarial pairs."""
    embedder = Embedder(config)
    embedder.load()
    left = embedder.encode([c["a"] for c in ADVERSARIAL_CASES])
    right = embedder.encode([c["b"] for c in ADVERSARIAL_CASES])
    return np.sum(left * right, axis=1).astype(np.float32)


def build_table(qqp: dict, adv_sims: np.ndarray) -> list[dict]:
    """One row per reported threshold: QQP + adversarial FP counts, with/without guard."""
    labels = qqp["labels"]
    sims = qqp["sims"]
    mismatch = qqp["mismatch"]
    is_dup = labels == 1
    non_dup = labels == 0
    total_non_dup = int(non_dup.sum())
    total_dup = int(is_dup.sum())

    adv_mismatch = np.array(
        [numeric_mismatch(c["a"], c["b"]) for c in ADVERSARIAL_CASES], dtype=bool
    )
    adv_total = len(ADVERSARIAL_CASES)

    rows: list[dict] = []
    for t in REPORT_THRESHOLDS:
        pred_same = sims >= t
        # numeric guard: accept a predicted hit only if the numbers agree.
        accepted = pred_same & ~mismatch

        qqp_fp = int(np.sum(pred_same & non_dup))
        qqp_fp_guard = int(np.sum(accepted & non_dup))
        tp = int(np.sum(pred_same & is_dup))
        tp_guard = int(np.sum(accepted & is_dup))

        adv_hit = adv_sims >= t
        adv_fp = int(np.sum(adv_hit))
        adv_fp_guard = int(np.sum(adv_hit & ~adv_mismatch))

        rows.append(
            {
                "threshold": round(float(t), 2),
                "qqp_non_duplicates": total_non_dup,
                "qqp_false_positives": qqp_fp,
                "qqp_fp_rate": round(qqp_fp / total_non_dup, 4) if total_non_dup else 0.0,
                "qqp_true_duplicates": total_dup,
                "qqp_recall": round(tp / total_dup, 4) if total_dup else 0.0,
                "qqp_fp_numguard": qqp_fp_guard,
                "qqp_fp_removed_by_guard": qqp_fp - qqp_fp_guard,
                "qqp_recall_numguard": round(tp_guard / total_dup, 4) if total_dup else 0.0,
                "adversarial_total": adv_total,
                "adversarial_false_hits": adv_fp,
                "adversarial_false_hits_numguard": adv_fp_guard,
            }
        )
    return rows


def adversarial_detail(adv_sims: np.ndarray) -> list[dict]:
    """Per-case detail: similarity, which thresholds it would falsely hit, guard."""
    detail: list[dict] = []
    for case, sim in zip(ADVERSARIAL_CASES, adv_sims):
        mism = numeric_mismatch(case["a"], case["b"])
        detail.append(
            {
                "category": case["category"],
                "question_a": case["a"],
                "question_b": case["b"],
                "similarity": round(float(sim), 4),
                "false_hit_at_0.85": "yes" if sim >= 0.85 else "no",
                "false_hit_at_0.90": "yes" if sim >= 0.90 else "no",
                "false_hit_at_0.95": "yes" if sim >= 0.95 else "no",
                "numeric_mismatch": "yes" if mism else "no",
            }
        )
    return detail


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    print(f"Harvesting QQP false positives (balanced {N_PER_CLASS}/{N_PER_CLASS}, seed {SEED})...")
    qqp = harvest_qqp()
    print(
        f"  {qqp['labels'].size} pairs "
        f"({int((qqp['labels'] == 1).sum())} duplicate, {int((qqp['labels'] == 0).sum())} not)."
    )

    print("Embedding hand-written adversarial pairs...")
    adv_sims = adversarial_sims()

    rows = build_table(qqp, adv_sims)
    detail = adversarial_detail(adv_sims)
    qqp_examples = qqp_false_positive_examples(qqp)
    write_csv(rows, _CSV_PATH)
    write_csv(detail, _ADV_CSV_PATH)
    if qqp_examples:
        write_csv(qqp_examples, _QQP_FP_CSV_PATH)

    print("\nFalse-positives vs threshold (QQP + adversarial):")
    print(
        "  thr   qqp_fp  fp_rate  recall  | +guard: qqp_fp  removed  recall "
        " | adv_fp  adv_fp+guard"
    )
    for r in rows:
        print(
            f"  {r['threshold']:.2f}  {r['qqp_false_positives']:6d}  "
            f"{r['qqp_fp_rate']:.4f}  {r['qqp_recall']:.4f}  | "
            f"{r['qqp_fp_numguard']:6d}  {r['qqp_fp_removed_by_guard']:6d}  "
            f"{r['qqp_recall_numguard']:.4f}  | {r['adversarial_false_hits']:5d}  "
            f"{r['adversarial_false_hits_numguard']:5d}"
        )

    print("\nAdversarial cases (should all MISS):")
    for d in detail:
        print(
            f"  [{d['category']:>12}] sim={d['similarity']:.4f}  "
            f"hit@.85={d['false_hit_at_0.85']}  hit@.90={d['false_hit_at_0.90']}  "
            f"hit@.95={d['false_hit_at_0.95']}  num_mismatch={d['numeric_mismatch']}"
        )

    if qqp_examples:
        print(
            f"\nTop {len(qqp_examples)} real QQP false positives "
            f"(label=not_duplicate, sim>={QQP_FP_EXAMPLE_THRESHOLD:.2f}):"
        )
        for e in qqp_examples:
            print(
                f"  sim={e['similarity']:.4f}  "
                f"{e['question_a']!r}  <->  {e['question_b']!r}"
            )

    print(f"\nWrote {_CSV_PATH}")
    print(f"Wrote {_ADV_CSV_PATH}")
    if qqp_examples:
        print(f"Wrote {_QQP_FP_CSV_PATH}")


if __name__ == "__main__":
    main()
