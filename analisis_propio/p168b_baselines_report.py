"""Readings of ``p168_NOTA_2026-12-28.md``: the reader set against P(True) and the agreement of sampled answers.

Usage: python p168b_baselines_report.py

For each of the four conditions (TriviaQA and PopQA, new questions, MiniLM-L6, five passages, Qwen2.5-7B and Phi-3.5) it
reads the stored answers, their six signals, the verdicts of the judge (those of ``p147`` and ``p157``, as ``p157`` does) and the files of ``p168``. Every predictor is fitted
out of fold on the same 3,000 questions with the regression of ``p114``, and differences of AUROC carry intervals from 2,000
resamples of questions and the labels of ``p97`` at margin 0.01. A baseline whose file is missing is left out. P(True) is read as the log-odds of ``p168c`` when that file exists, because the stored probability of ``p168`` is exactly 1 for many answers.
"""
import json
import pathlib
import re
import string

import numpy as np
from sklearn.metrics import roc_auc_score

import p114_abstention_three_groups as A
import p147_judge_label as J
import p97_sigma_predicted_from_mean as P97

H = pathlib.Path.home() / "replica_cohen"
SIX = ("lp_mean", "lp_min", "p_first", "neg_entropy_first", "margin_first", "n")
FOLDS, BOOT, SEED, MARGIN, K = 5, 2000, 168, 0.01, 5


def words(s):
    """Lower-cased words of an answer without punctuation or articles."""
    s = re.sub(r"\b(a|an|the)\b", " ", s.lower().translate(str.maketrans("", "", string.punctuation))); return s.split()


def f1(a, b):
    a, b = words(a), words(b); common = sum(min(a.count(w), b.count(w)) for w in set(a))
    return 0.0 if not common else 2 * common / (len(a) + len(b))


def groups_entropy(samples):
    """Entropy of the groups formed by joining each sample to the first group whose first member has word F1 of at least 0.5 with it."""
    heads, count = [], []
    for s in samples:
        for i, h in enumerate(heads):
            if f1(s, h) >= 0.5 or (not words(s) and not words(h)):
                count[i] += 1; break
        else:
            heads.append(s); count.append(1)
    p = np.array(count) / len(samples); return float(-(p * np.log(p)).sum())


def load(data, tag):
    W = H / "p98_minilm6" / data; Q = json.load(open(W / "plan.json"))["queries"]; read = lambda f: {x["qid"]: x for x in map(json.loads, open(f)) if x.get("k", K) == K}
    ans, conf = read(W / f"answers_{tag}.jsonl"), read(W / f"confidence_{tag}.jsonl"); verdict = {r["id"]: r["correct"] for f in (H / "p147" / "judge.jsonl", H / "p157" / "judge.jsonl") for r in map(json.loads, open(f))}
    z = {"qid": [q["qid"] for q in Q], "y": np.array([0.0 if verdict[J.key(q["question"], q["gold"], ans[q["qid"]]["answer"])] else 1.0 for q in Q])}
    z["six"] = np.array([[conf[q][s] for s in SIX] for q in z["qid"]], float)
    for stage in ("ptrue", "sample"):
        f = H / "p168" / f"{data}_{tag}_{stage}.jsonl"
        if f.exists():
            r = read(f); g = H / "p168c" / f"{data}_{tag}_ptrue.jsonl"
            if stage == "ptrue":
                r = read(g) if g.exists() else r; z["ptrue"] = np.array([[r[q].get("log_odds", r[q]["p_true"])] for q in z["qid"]])
            else:
                z["agree"] = np.array([[np.mean([f1(s, ans[q]["answer"]) >= 0.5 for s in r[q]["samples"]])] for q in z["qid"]]); z["entropy"] = np.array([[groups_entropy(r[q]["samples"])] for q in z["qid"]])
    return z


def main():
    rng = np.random.default_rng(SEED)
    for data in ("triviaqa2", "popqa2"):
        for tag in ("qwen7b", "phi35"):
            z = load(data, tag); y = z["y"]; n = len(y); fold = rng.permutation(n) % FOLDS; draws = rng.integers(0, n, (BOOT, n))
            def score(X):
                out = np.zeros(n)
                for f in range(FOLDS):
                    out[fold == f] = A.combination(X, y, np.flatnonzero(fold != f))[0][fold == f]
                return out
            P = {"mean log-probability": -z["six"][:, 0], "reader set": score(z["six"])}; base = [b for b in ("ptrue", "agree", "entropy") if b in z]
            names = {"ptrue": "P(True)", "agree": "agreement of samples", "entropy": "entropy of the groups of samples"}
            for b in base:
                P[names[b]] = score(z[b]); P[f"reader set + {names[b]}"] = score(np.column_stack([z["six"], z[b]]))
            if len(base) == 3:
                P["reader set + the three"] = score(np.column_stack([z["six"]] + [z[b] for b in base]))
            print(f"\n== {data}, {tag}: {n} questions, wrong by the judge {y.mean():.4f}; baselines available: {[names[b] for b in base] or 'none yet'} ==")
            for name, s in P.items():
                print(f"  AUROC {name:48s} {roc_auc_score(y, s):.4f}")
            def diff(a, b):
                d = roc_auc_score(y, P[a]) - roc_auc_score(y, P[b]); D = [roc_auc_score(y[i], P[a][i]) - roc_auc_score(y[i], P[b][i]) for i in draws if 0 < y[i].sum() < n]; lo, hi = np.percentile(D, [2.5, 97.5])
                print(f"  {a} minus {b}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {P97.label(d, lo, hi, MARGIN)}")
            diff("reader set", "mean log-probability")
            for b in base:
                diff(names[b], "mean log-probability"); diff(names[b], "reader set"); diff(f"reader set + {names[b]}", "reader set")
            if len(base) == 3:
                diff("reader set + the three", "reader set")


if __name__ == "__main__":
    main()
