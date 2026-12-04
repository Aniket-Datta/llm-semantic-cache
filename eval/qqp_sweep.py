"""QQP threshold sweep: pick the cosine threshold for the semantic cache.

What this does, end to end:
  1. Load the QQP (Quora Question Pairs) *validation* split. We use validation,
     not test, because the test split hides its labels (label == -1).
  2. Subsample a balanced set (~500 duplicate + ~500 non-duplicate pairs) with a
     fixed seed so the result is reproducible.
  3. Embed both questions with the SAME normalized embedder the service uses, so
     cosine similarity is just a dot product (vectors are unit length).
  4. Sweep a cosine threshold from 0.60 to 0.98 (step 0.02). At each threshold a
     pair is predicted "same" when cosine >= threshold. We compute precision and
     recall against the true duplicate labels.
  5. Pick the threshold with the highest RECALL subject to PRECISION >= 0.95
     (precision-first: we would rather miss a cache hit than serve a wrong one).

Outputs:
  results/threshold_sweep.csv  - one row per threshold (precision/recall/f1/...)
  results/pr_curve.png         - precision & recall vs threshold, chosen marked

This script makes NO LLM/API calls - it only uses the local embedding model, so
it is free to run. Per-pair cosine scores are cached to EMBED_CACHE_DIR so reruns
skip the (slow) embedding step entirely.

Run from the repo root:
    python -m eval.qqp_sweep
    # or
    python eval/qqp_sweep.py
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np

# Make `import app...` work whether run as a module or as a bare script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.config import config  # noqa: E402
from app.embed import Embedder  # noqa: E402

# --- sweep parameters -------------------------------------------------------
N_PER_CLASS = 500          # ~500 duplicate + ~500 non-duplicate => ~1000 pairs
SEED = 42
THRESH_START = 0.60
THRESH_STOP = 0.98
THRESH_STEP = 0.02
PRECISION_TARGET = 0.95    # precision-first: require >= this to be eligible

_RESULTS_DIR = _REPO_ROOT / "results"
_CSV_PATH = _RESULTS_DIR / "threshold_sweep.csv"
_PNG_PATH = _RESULTS_DIR / "pr_curve.png"


def load_pairs(n_per_class: int, seed: int) -> tuple[list[str], list[str], np.ndarray]:
    """Return (q1, q2, labels) for a balanced QQP validation subsample.

    labels: int array, 1 == duplicate, 0 == not duplicate.
    """
    from datasets import load_dataset

    ds = load_dataset("nyu-mll/glue", "qqp", split="validation")
    labels = np.asarray(ds["label"], dtype=np.int64)

    dup_idx = np.where(labels == 1)[0]
    non_idx = np.where(labels == 0)[0]

    rng = np.random.default_rng(seed)
    rng.shuffle(dup_idx)
    rng.shuffle(non_idx)

    take = min(n_per_class, len(dup_idx), len(non_idx))
    picked = np.concatenate([dup_idx[:take], non_idx[:take]])
    rng.shuffle(picked)  # mix classes so batching isn't order-biased

    q1 = [ds[int(i)]["question1"] for i in picked]
    q2 = [ds[int(i)]["question2"] for i in picked]
    y = labels[picked]
    return q1, q2, y


def compute_sims(q1: list[str], q2: list[str], cache_path: Path) -> np.ndarray:
    """Per-pair cosine similarity. Cached to disk so reruns are instant.

    Because the embedder returns unit vectors (normalize_embeddings=True), the
    per-pair cosine is just the row-wise dot product of the two embeddings.
    """
    if cache_path.exists():
        return np.load(cache_path)["sims"]

    embedder = Embedder(config)
    embedder.load()
    e1 = embedder.encode(q1)            # (N, dim), unit length
    e2 = embedder.encode(q2)
    sims = np.sum(e1 * e2, axis=1).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, sims=sims)
    return sims


def thresholds() -> np.ndarray:
    # Round to 2dp to avoid float drift making 0.98 fall just outside the range.
    stop = THRESH_STOP + THRESH_STEP / 2
    return np.round(np.arange(THRESH_START, stop, THRESH_STEP), 2)


def sweep(sims: np.ndarray, labels: np.ndarray) -> list[dict]:
    """One row per threshold with precision / recall / f1 and raw counts."""
    is_dup = labels == 1
    total_dups = int(is_dup.sum())
    rows: list[dict] = []

    for t in thresholds():
        pred_same = sims >= t
        pred_pos = int(pred_same.sum())
        tp = int(np.sum(pred_same & is_dup))

        # Precision is undefined with no predicted positives -> record as NaN so
        # it can never (falsely) satisfy the precision >= target selection rule.
        precision = (tp / pred_pos) if pred_pos > 0 else float("nan")
        recall = (tp / total_dups) if total_dups > 0 else float("nan")
        if precision > 0 and recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        rows.append(
            {
                "threshold": float(t),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "predicted_positives": pred_pos,
                "true_positives": tp,
                "total_duplicates": total_dups,
                "n_pairs": int(labels.size),
            }
        )
    return rows


def pick_threshold(rows: list[dict], target: float) -> dict | None:
    """Max recall among rows with precision >= target.

    Tie-break: higher precision, then lower threshold (stricter but cheaper to
    satisfy is preferred only after recall and precision are equal).
    """
    eligible = [r for r in rows if not np.isnan(r["precision"]) and r["precision"] >= target]
    if not eligible:
        return None
    return max(eligible, key=lambda r: (r["recall"], r["precision"], -r["threshold"]))


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "threshold",
        "precision",
        "recall",
        "f1",
        "predicted_positives",
        "true_positives",
        "total_duplicates",
        "n_pairs",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def plot_pr(rows: list[dict], chosen: dict | None, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")  # headless; no display needed
    import matplotlib.pyplot as plt

    ts = [r["threshold"] for r in rows]
    precs = [r["precision"] for r in rows]
    recs = [r["recall"] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ts, precs, marker="o", label="precision")
    ax.plot(ts, recs, marker="s", label="recall")
    ax.axhline(PRECISION_TARGET, color="grey", ls="--", lw=1, label=f"precision target {PRECISION_TARGET}")

    if chosen is not None:
        ax.axvline(chosen["threshold"], color="red", ls=":", lw=1.5)
        ax.annotate(
            f"chosen = {chosen['threshold']:.2f}\nP={chosen['precision']:.3f} R={chosen['recall']:.3f}",
            xy=(chosen["threshold"], chosen["recall"]),
            xytext=(0.02, 0.15),
            textcoords="axes fraction",
            arrowprops={"arrowstyle": "->", "color": "red"},
            color="red",
        )

    ax.set_xlabel("cosine threshold")
    ax.set_ylabel("score")
    ax.set_title("QQP precision / recall vs cosine threshold")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    print(f"Loading QQP validation split (balanced {N_PER_CLASS}/{N_PER_CLASS}, seed {SEED})...")
    q1, q2, labels = load_pairs(N_PER_CLASS, SEED)
    print(f"  {labels.size} pairs ({int((labels == 1).sum())} duplicate, {int((labels == 0).sum())} not).")

    cache_path = Path(config.embed_cache_dir) / f"qqp_sims_n{labels.size}_seed{SEED}.npz"
    if cache_path.exists():
        print(f"Loading cached similarities from {cache_path} ...")
    else:
        print("Embedding question pairs (first run is slow; cached afterwards)...")
    sims = compute_sims(q1, q2, cache_path)

    rows = sweep(sims, labels)
    write_csv(rows, _CSV_PATH)
    chosen = pick_threshold(rows, PRECISION_TARGET)
    plot_pr(rows, chosen, _PNG_PATH)

    print("\nthreshold  precision  recall     f1     pred+   tp")
    for r in rows:
        print(
            f"  {r['threshold']:.2f}      "
            f"{r['precision']:.4f}    {r['recall']:.4f}  {r['f1']:.4f}  "
            f"{r['predicted_positives']:5d}  {r['true_positives']:5d}"
        )

    print(f"\nWrote {_CSV_PATH}")
    print(f"Wrote {_PNG_PATH}")
    if chosen is None:
        print(
            f"\nNo threshold reached precision >= {PRECISION_TARGET}. "
            "Consider lowering the target or inspecting the data."
        )
    else:
        print(
            f"\nCHOSEN THRESHOLD = {chosen['threshold']:.2f}  "
            f"(precision={chosen['precision']:.4f}, recall={chosen['recall']:.4f}, "
            f"rule: max recall s.t. precision >= {PRECISION_TARGET})"
        )


if __name__ == "__main__":
    main()
