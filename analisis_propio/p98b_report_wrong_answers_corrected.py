"""Does the uncertainty of the re-ranker warn of a wrong answer?  Corrected analysis (third amendment of ``p98_NOTA_2026-12-21.md``).

This file replaces ``p98_report_wrong_answers.py``, which is kept as it was run.  Three changes: the standard
deviation predicted from the mean is fitted on the passages that can be delivered (the first eleven of each
question) for every re-ranker; the ranks that replace the features are computed inside each training part;
and a control with non-linear functions of the mean is added, so that a gain of the standard deviation is
not the gain of a curve of the mean.

Original description:

For every question the script builds signals from the passages handed to the reader: the relevance scores
of the re-ranker, the mean and the standard deviation of its sampled scores under each source of
uncertainty, the standard deviation predicted from the mean (control of ``p97``), and the log-probability
that the reader gives to its own answer.  It reports how well each signal, and each combination fitted
by logistic regression with cross-validation by question, separates wrong answers from right ones.

A wrong answer is exact match equal to 0 (primary) or answer F1 below 0.5 (secondary).  A third label
needs no reader: no relevant passage among those delivered.

Usage: python p98_report_wrong_answers.py <hotpotqa|nq> [depth, default 5]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
DATA, K = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5
sys.argv = sys.argv[:1]
sys.path.insert(0, str(HERE))
import p2_sigma_information as P2  # noqa: E402
import p34_rag_answers as base  # noqa: E402
import p97_sigma_predicted_from_mean as P97  # noqa: E402

H = base.H; W = H / os.environ.get("P98_DIR", "p98") / DATA; B93 = H / "b93" / "out"
SOURCES = {"head": "head-only MC-Dropout (Cohen et al.)", "full_B": "whole-network dropout, model trained with Concrete Dropout",
           "full_D": "whole-network dropout, deterministic model", "ens": "deep ensemble of five"}
RANKER, PLAN_SCORES, PATHS = "BERT-L2 (deterministic model, seed 1)", H / "ood2" / "out" / f"{DATA}_s1_candidates.csv", {s: B93 / f"{s}_l2" / f"{DATA}_candidates.csv" for s in SOURCES}
RR = os.environ.get("P98_RR", "")
READER = os.environ.get("P98_READER", "qwen7b")
"""Short name of the reader whose answers are read: qwen7b (Qwen2.5-7B-Instruct) or phi35 (Phi-3.5-mini, ``p104``)."""
READER_NAME = {"qwen7b": "Qwen2.5-7B-Instruct", "phi35": "Phi-3.5-mini-instruct"}[READER]
if RR:
    """A public re-ranker (``p101`` and ``p99``): its own answers, its own ranking and dropout left active as the only source."""
    W = H / f"p98_{RR}" / DATA; RANKER = {"minilm6": "cross-encoder/ms-marco-MiniLM-L-6-v2", "bgem3": "BAAI/bge-reranker-v2-m3"}[RR]
    PLAN_SCORES = H / "ood2" / f"out_{RR}" / f"{DATA}_s1_candidates.csv"
    SOURCES = {"public": "dropout left active at inference, sigma predicted from the mean fitted on the eleven first passages of each query"}
    PATHS = {"public": H / "b93" / "out_public" / f"rag_{RR}" / f"{DATA}_candidates.csv"}
FOLDS, BOOT, MARGIN = 5, 2000, 0.01


def ranked(cand):
    """Per query: passages in the order of the deterministic score that defined the plan (ties by BM25 rank)."""
    out = {}
    for q, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det))
        out[q] = (g["doc_name"].to_numpy()[o], det[o], (g["rel"].to_numpy()[o] >= 1))
    return out


def fit_logistic(X, y):
    """Weights of a logistic regression with a small L2 penalty, on standardized features."""
    def loss(w):
        z = X @ w[1:] + w[0]; p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        grad = p - y
        return (np.mean(np.logaddexp(0, z) - y * z) + 1e-4 * np.sum(w[1:] ** 2),
                np.concatenate([[grad.mean()], X.T @ grad / len(y) + 2e-4 * w[1:]]))
    return minimize(loss, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B").x


def out_of_fold(X, y, fold):
    """Out-of-fold linear predictor of the logistic regression.

    Every feature is first replaced by its rank among the questions (no label is used), then standardized
    inside each training part.  The rank removes the effect of the long tail of the reader confidence
    (amendment of 22 December 2026 in the note).
    """
    X = np.asarray(X, float).reshape(len(y), -1); z = np.zeros(len(y))
    for f in range(FOLDS):
        tr = fold != f
        R = np.column_stack([np.searchsorted(np.sort(X[tr, c]), X[:, c], side="right") / tr.sum() for c in range(X.shape[1])])   # rank among the training questions
        m, s = R[tr].mean(0), R[tr].std(0) + 1e-12
        w = fit_logistic((R[tr] - m) / s, y[tr]); z[~tr] = ((R[~tr] - m) / s) @ w[1:] + w[0]
    return z


def auroc_sets(scores, y, idx):
    """AUROC of every score on the full sample and on the bootstrap samples of questions."""
    full = {n: P2.auroc(s, y) for n, s in scores.items()}
    boot = {n: np.empty(len(idx)) for n in scores}
    for b, i in enumerate(idx):
        yy = y[i]
        for n, s in scores.items():
            boot[n][b] = P2.auroc(s[i], yy)
    return full, boot


def line(name, full, boot, ref=None):
    a = f"  {name:58s} AUROC {full[name]:.4f} [{np.percentile(boot[name], 2.5):.4f}; {np.percentile(boot[name], 97.5):.4f}]"
    if ref is not None:
        d = boot[name] - boot[ref]; est, lo, hi = full[name] - full[ref], np.percentile(d, 2.5), np.percentile(d, 97.5)
        a += f" | minus '{ref}': {est:+.4f} [{lo:+.4f}; {hi:+.4f}] {P97.label(est, lo, hi, MARGIN)}"
    return a


def main():
    P = json.load(open(W / "plan.json"))["queries"]
    A = {(r["qid"], r["k"]): r for r in map(json.loads, open(W / f"answers_{READER}.jsonl"))}
    C = {(r["qid"], r["k"]): r for r in map(json.loads, open(W / f"confidence_{READER}.jsonl"))} if (W / f"confidence_{READER}.jsonl").exists() else {}
    P = [q for q in P if (q["qid"], K) in A]
    plan = ranked(pd.read_csv(PLAN_SCORES, dtype={"query_id": str, "doc_name": str}))
    assert all(list(plan[q["qid"]][0][:10]) == q["docs"] for q in P), "the ranking must reproduce the passages of the plan"
    f1 = np.array([max(base.answer_f1(A[(q["qid"], K)]["answer"], x) for x in q["gold"]) for q in P])
    em = np.array([float(any(base.norm(A[(q["qid"], K)]["answer"]) == base.norm(x) for x in q["gold"])) for q in P])
    labels = {"exact match = 0 (primary)": em == 0, "answer F1 < 0.5 (secondary)": f1 < 0.5,
              f"no relevant passage among the {K} (no reader needed)": np.array([not plan[q["qid"]][2][:K].any() for q in P])}
    print(f"{DATA}, {RANKER}, first {K} passages, reader {READER_NAME}: {len(P)} questions")
    print(f"answer F1 {f1.mean():.4f}, exact match {em.mean():.4f}; wrong by exact match {np.mean(em == 0):.4f}, by F1 below 0.5 {np.mean(f1 < 0.5):.4f}; the two labels agree in {np.mean((em == 0) == (f1 < 0.5)):.4f} of the questions")
    det = np.stack([plan[q["qid"]][1][:K + 1] for q in P])
    score = {"score of the first": det[:, 0], "mean score of the delivered": det[:, :K].mean(1), "score of the last delivered minus the next": det[:, K - 1] - det[:, K]}
    S = np.column_stack(list(score.values()))
    rng = np.random.default_rng(98); idx = rng.integers(0, len(P), (BOOT, len(P)))
    fold = np.random.RandomState(42).permutation(len(P)) % FOLDS
    conf = np.array([C.get((q["qid"], K), {}).get("lp_mean", np.nan) for q in P]) if C else None
    if conf is not None:
        print(f"reader confidence available for {int(np.isfinite(conf).sum())} of {len(P)} answers; the empty ones take the lowest value")
        conf = np.where(np.isfinite(conf), conf, np.nanmin(conf))

    feats = {}
    for src in SOURCES:
        path = PATHS[src]
        if not path.exists():
            print(f"(scores of {src} not available yet: {path})"); continue
        cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str})
        first = pd.DataFrame([(q, d) for q, (docs, _, _) in plan.items() for d in docs[:11]], columns=["query_id", "doc_name"])
        cand = cand.merge(first, on=["query_id", "doc_name"]).reset_index(drop=True)           # the passages that can be delivered
        cand["hat"] = P97.sigma_hat(cand, 50)
        look = cand.set_index(["query_id", "doc_name"])[["ce_mu", "ce_sigma", "hat"]]
        rows = look.loc[[(q["qid"], d) for q in P for d in plan[q["qid"]][0][:K + 1]]].to_numpy().reshape(len(P), K + 1, 3)
        mu, sd, hat = rows[:, :, 0], rows[:, :, 1], rows[:, :, 2]
        same = np.mean([list(ranked(cand[cand.query_id == q["qid"]])[q["qid"]][0][:K]) == q["docs"][:K] for q in P[:500]])
        centre = np.median(mu[:, 0])
        feats[src] = {"curve": np.column_stack([np.abs(mu[:, 0] - centre), np.abs(mu[:, :K].mean(1) - np.median(mu[:, :K].mean(1)))]), "mu": np.column_stack([mu[:, 0], mu[:, :K].mean(1), mu[:, K - 1] - mu[:, K]]),
                      "sigma": np.column_stack([sd[:, 0], sd[:, :K].mean(1)]), "hat": np.column_stack([hat[:, 0], hat[:, :K].mean(1)]), "same": same}

    for lname, y in labels.items():
        print(f"\n== wrong answer: {lname}; {int(y.sum())} of {len(y)} ==")
        if y.sum() < 20 or (~y).sum() < 20:
            print("  too few questions in one class"); continue
        yf = y.astype(float)
        scores = {f"single: {n} (low = wrong)": -v for n, v in score.items()}
        scores["score signals"] = out_of_fold(S, yf, fold)
        if conf is not None and "reader" not in lname:
            scores["single: reader confidence (low = wrong)"] = -conf
            scores["score signals + reader confidence"] = out_of_fold(np.column_stack([S, conf]), yf, fold)
        for src, f in feats.items():
            scores[f"{src} single: sigma of the first (high = wrong)"] = f["sigma"][:, 0]
            scores[f"{src} single: mean sigma (high = wrong)"] = f["sigma"][:, 1]
            scores[f"{src}: score + mean signals"] = out_of_fold(np.column_stack([S, f["mu"]]), yf, fold)
            scores[f"{src}: score + mean + sigma signals"] = out_of_fold(np.column_stack([S, f["mu"], f["sigma"]]), yf, fold)
            scores[f"{src}: score + mean + curve signals"] = out_of_fold(np.column_stack([S, f["mu"], f["curve"]]), yf, fold)
            scores[f"{src}: score + mean + curve + sigma signals"] = out_of_fold(np.column_stack([S, f["mu"], f["curve"], f["sigma"]]), yf, fold)
            scores[f"{src}: score + mean + predicted sigma signals"] = out_of_fold(np.column_stack([S, f["mu"], f["hat"]]), yf, fold)
            if conf is not None and "reader" not in lname:
                scores[f"{src}: score + reader confidence + mean signals"] = out_of_fold(np.column_stack([S, conf, f["mu"]]), yf, fold)
                scores[f"{src}: score + reader confidence + mean + sigma signals"] = out_of_fold(np.column_stack([S, conf, f["mu"], f["sigma"]]), yf, fold)
        full, boot = auroc_sets(scores, y, idx)
        for n in [n for n in scores if n.startswith("single:")] + ["score signals"]:
            print(line(n, full, boot))
        if "score signals + reader confidence" in scores:
            print(line("score signals + reader confidence", full, boot, "score signals"))
        for src, f in feats.items():
            print(f"  -- {SOURCES[src]} (the deterministic score of this file gives the first {K} passages of the plan in {f['same']:.3f} of 500 questions checked)")
            print(line(f"{src} single: sigma of the first (high = wrong)", full, boot)); print(line(f"{src} single: mean sigma (high = wrong)", full, boot))
            print(line(f"{src}: score + mean signals", full, boot, "score signals"))
            print(line(f"{src}: score + mean + sigma signals", full, boot, "score signals"))
            print(line(f"{src}: score + mean + sigma signals", full, boot, f"{src}: score + mean signals"))
            print(line(f"{src}: score + mean + sigma signals", full, boot, f"{src}: score + mean + predicted sigma signals"))
            print(line(f"{src}: score + mean + curve signals", full, boot, f"{src}: score + mean signals"))
            print(line(f"{src}: score + mean + curve + sigma signals", full, boot, f"{src}: score + mean + curve signals"))
            if f"{src}: score + reader confidence + mean + sigma signals" in scores:
                print(line(f"{src}: score + reader confidence + mean + sigma signals", full, boot, "score signals + reader confidence"))
                print(line(f"{src}: score + reader confidence + mean + sigma signals", full, boot, f"{src}: score + reader confidence + mean signals"))
        if "exact" in lname:
            print("  risk against coverage, exact match of the answered questions when the least confident are refused:")
            for n in ["score signals"] + [f"{src}: score + mean + sigma signals" for src in feats] + (["score signals + reader confidence"] if "score signals + reader confidence" in scores else []):
                o = np.argsort(scores[n]); print(f"    {n:50s} " + ", ".join(f"coverage {c:.0%}: {em[o[:int(c * len(o))]].mean():.4f}" for c in (1.0, 0.8, 0.6, 0.4, 0.2)))


if __name__ == "__main__":
    main()
