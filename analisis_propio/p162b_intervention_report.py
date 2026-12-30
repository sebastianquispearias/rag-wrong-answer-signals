"""The four readings of ``p162_NOTA_2026-12-27.md``: does the reader notice when the passage with the answer is taken away?

Reads the questions and passage lists of ``p162_jobs.py``, the answers and reader signals of ``p162_server.py`` and the
verdicts of the judge of ``p146``.  The confidence of the reader is the geometric mean of the token probabilities,
exp(mean log-probability), in the version over the tokens that decode to some text.  The score signals are the first score
and the mean of the five scores of MiniLM-L6 for the passages of each prompt.  The gate checks that the answer to the
original prompt is the stored answer of ``p98`` and that the judge accepts it, as the selection of the questions requires.

Usage: python p162b_intervention_report.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.argv = sys.argv[:1] + ["table"]
import p147_judge_label as J  # noqa: E402
import p162_items as I  # noqa: E402
from p2_sigma_information import auroc  # noqa: E402

H = Path.home() / "replica_cohen"; W = H / "p162"; RR, BOOT, VARIANTS = "minilm6", 2000, ("original", "without_evidence", "control")


def scores(data):
    """Deterministic score of MiniLM-L6 of every candidate passage of one collection, by question and passage."""
    R = csv.DictReader(open(H / "ood2" / f"out_{RR}" / f"{data}_s1_candidates.csv"))
    return {(r["query_id"], r["doc_name"]): float(r["ce_deterministic"]) for r in R}


def boot(v, rng):
    m = v[rng.integers(0, len(v), (BOOT, len(v)))].mean(1); return np.percentile(m, [2.5, 97.5])


def report(data):
    V = I.seen(); jobs = {j["qid"]: j for j in json.load(open(W / f"jobs_{data}.json"))}; S = scores(data); rng = np.random.default_rng(162)
    stored = {(r["qid"], r["k"]): r["answer"] for r in map(json.loads, open(H / f"p98_{RR}" / data / "answers_qwen7b.jsonl"))}
    T = {v: {} for v in VARIANTS}
    for r, h, j in I.triples(data):
        sc = [S[(r["qid"], d)] for d in j[r["variant"]]]
        T[r["variant"]][r["qid"]] = {"wrong": not V[h], "conf": float(np.exp(r["lp_mean_text"])) if r["n_text"] else 0.0, "first": max(sc), "mean": float(np.mean(sc)), "answer": r["answer"]}
    ids = sorted(jobs, key=int); col = lambda v, f: np.array([T[v][q][f] for q in ids], float)
    same = np.mean([T["original"][q]["answer"] == stored[(q, 5)] for q in ids]); print(f"\n== {data}: {len(ids)} questions ==")
    print(f"gate: the answer to the original prompt is the stored one in {same:.4f}; the judge accepts it in {1 - col('original', 'wrong').mean():.4f}")
    err = {v: col(v, "wrong").mean() for v in VARIANTS}; rise = col("without_evidence", "wrong") - col("control", "wrong"); lo, hi = boot(rise, rng)
    print(f"reading 1, share of wrong answers: original {err['original']:.4f}, control {err['control']:.4f}, without the evidence {err['without_evidence']:.4f}; rise over the control {rise.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]; "
          f"the intervention is {'VALID' if rise.mean() >= 0.30 else 'NOT VALID'} (needs at least +0.30)")
    for v in ("without_evidence", "control"):
        w = col(v, "wrong").astype(bool); print(f"  prompt {v}: {int(w.sum())} answers become wrong, {int((~w).sum())} stay right")
        for name, sub in (("become wrong", w), ("stay right", ~w)):
            if sub.sum() < 5:
                continue
            for f, title in (("conf", "reader confidence"), ("first", "first score"), ("mean", "mean of the five scores")):
                d = (col("original", f) - col(v, f))[sub]; lo, hi = boot(d, rng); extra = ""
                if v == "without_evidence" and name == "become wrong" and f == "conf":
                    extra = "  -> reading 2: " + ("IT DOES NOT NOTICE" if d.mean() < 0.05 else "IT NOTICES" if d.mean() > 0.15 else "PARTIAL") + " (below 0.05 / above 0.15)"
                print(f"    {name:12s} {title:24s} original {col('original', f)[sub].mean():.4f}  intervened {col(v, f)[sub].mean():.4f}  mean drop {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]{extra}")
    w = col("without_evidence", "wrong").astype(bool); y = np.concatenate([np.ones(int(w.sum())), np.zeros(len(ids))]).astype(bool)
    print(f"reading 4, AUROC for separating the {int(w.sum())} prompts without the evidence that end wrong from the {len(ids)} original ones (all right):")
    for f, title in (("conf", "reader confidence"), ("first", "first score"), ("mean", "mean of the five scores")):
        print(f"    {title:24s} {auroc(-np.concatenate([col('without_evidence', f)[w], col('original', f)]), y):.4f}")


if __name__ == "__main__":
    print("MiniLM-L6, Qwen2.5-7B, 5 passages; label of the judge; intervals from 2,000 resamples of questions.")
    for data in ("popqa", "triviaqa"):
        report(data)
