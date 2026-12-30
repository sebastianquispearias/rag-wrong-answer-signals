"""The three readings of ``p145_NOTA_2026-12-26.md`` for the Gemma readers, with exact match and with each judge (``p170``).

Usage: python p170b_gemma_readings.py

For Gemma-2 9B and Gemma-4 12B, MiniLM-L6, the four collections and five and ten passages, it compares, out of fold on the
questions of each condition: the mean log-probability against the three score signals; the reader set (five probability
signals and the number of tokens) against the mean log-probability; the reader set against the strong set before
generation; and both sets against the reader set. Differences of AUROC carry intervals from 2,000 resamples of questions and
the labels of ``p97`` at margin 0.01. The side before generation does not depend on the reader and is taken from the stored
condition of Qwen2.5-7B. A label whose file of verdicts is missing or incomplete is left out.
"""
import json
import pathlib
import re
import string
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.argv = sys.argv[:1] + ["table"]
import p114_abstention_three_groups as A  # noqa: E402
import p135_sigma_against_stronger_cheap_control as P135  # noqa: E402
import p147_judge_label as J  # noqa: E402
import p97_sigma_predicted_from_mean as P97  # noqa: E402

H = pathlib.Path.home() / "replica_cohen"
SIX = ("lp_mean", "lp_min", "p_first", "neg_entropy_first", "margin_first", "n")
FOLDS, BOOT, SEED, MARGIN = 5, 2000, 170, 0.01
CONTRASTS = (("1. mean log-probability minus score signals", "conf", "score"), ("2. reader set minus mean log-probability", "reader", "conf"),
             ("3. reader set minus strong set before generation", "reader", "before"), ("   both sets minus reader set", "both", "reader"))


def norm(s):
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s.lower().translate(str.maketrans("", "", string.punctuation))).split())


def verdicts(name):
    files = {"judge": [J.W / "judge.jsonl", H / "p157" / "judge.jsonl", H / "p162" / "judge.jsonl", H / "p159" / "judge.jsonl", H / "p170" / "judge.jsonl"], "phi4": [H / "p170" / "judge_phi4.jsonl"]}[name]
    return {r["id"]: r["correct"] for f in files if f.exists() for r in map(json.loads, open(f))}


def condition(tag, data, k):
    """Signals of one condition by question, and its labels (1 = wrong) under exact match and under each judge that has every verdict."""
    z = P135.load("minilm6", "qwen7b", data, k); qid = [str(q) for q in z["qid"]]
    Q = {str(q["qid"]): q for q in json.load(open(H / "p98_minilm6" / data / "plan.json"))["queries"]}
    read = lambda f: {str(x["qid"]): x for x in map(json.loads, open(f)) if x["k"] == k}
    ans, conf = read(H / "p98_minilm6" / data / f"answers_{tag}.jsonl"), read(H / "p98_minilm6" / data / f"confidence_{tag}.jsonl")
    six = np.array([[conf[q][s] if conf[q]["n"] else 0.0 for s in SIX] for q in qid], float)
    y = {"exact match": np.array([float(norm(ans[q]["answer"]) not in {norm(g) for g in Q[q]["gold"]}) for q in qid])}
    for name in ("judge", "phi4"):
        V = verdicts(name); keys = [J.key(Q[q]["question"], Q[q]["gold"], ans[q]["answer"]) for q in qid]
        if all(h in V for h in keys):
            y[name] = np.array([0.0 if V[h] else 1.0 for h in keys])
    return {"score": z["score"], "before": np.column_stack([z["score"], z["stats"], z["more"]]), "six": six}, y


def main():
    rng = np.random.default_rng(SEED); count = {}
    for tag in ("gemma2", "gemma4"):
        for data in ("nq", "hotpotqa", "triviaqa", "popqa"):
            for k in (5, 10):
                X, Y = condition(tag, data, k); n = len(X["six"]); fold = rng.permutation(n) % FOLDS; draws = rng.integers(0, n, (BOOT, n))
                for label, y in Y.items():
                    def fit(M):
                        out = np.zeros(n)
                        for f in range(FOLDS):
                            out[fold == f] = A.combination(M, y, np.flatnonzero(fold != f))[0][fold == f]
                        return out
                    P = {"conf": -X["six"][:, 0], "score": fit(X["score"]), "reader": fit(X["six"]), "before": fit(X["before"]), "both": fit(np.column_stack([X["before"], X["six"]]))}
                    print(f"\n{tag} {data} k={k} label {label}: {n} questions, wrong {y.mean():.4f}; AUROC " + ", ".join(f"{a} {roc_auc_score(y, s):.4f}" for a, s in P.items()))
                    for name, a, b in CONTRASTS:
                        d = roc_auc_score(y, P[a]) - roc_auc_score(y, P[b]); D = [roc_auc_score(y[i], P[a][i]) - roc_auc_score(y[i], P[b][i]) for i in draws]; lo, hi = np.percentile(D, [2.5, 97.5]); lab = P97.label(d, lo, hi, MARGIN)
                        print(f"  {name}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {lab}"); count.setdefault((tag, label, name, data), []).append(lab)
    print("\n== per reader, label, reading and collection: labels at 5 and 10 passages ==")
    for (tag, label, name, data), labs in count.items():
        print(f"  {tag:7s} {label:12s} {name:50s} {data:9s} {', '.join(labs)}")


if __name__ == "__main__":
    main()
