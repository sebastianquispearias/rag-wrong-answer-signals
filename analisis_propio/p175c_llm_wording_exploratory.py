"""The analysis of ``p175b`` on the exploratory conditions (plan: ``p175_NOTA_2026-12-30.md``, last paragraph of its reading).

Usage: python p175c_llm_wording_exploratory.py [workers] > out/p175c_report.txt

The 56 exploratory conditions (four collections; MiniLM with five reader configurations and bge with two; five and ten
passages). The signals, the contrasts, the out-of-fold fit inside each condition, the judge label, the 2,000 resamples and
the margin are those of ``p175b_llm_wording_detection.py``. Each condition has its own seed, 1750 plus its index.
"""
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
from sklearn.metrics import roc_auc_score

WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 8; sys.argv = sys.argv[:1]
import p175b_llm_wording_detection as B  # noqa: E402

DATA = ("nq", "hotpotqa", "triviaqa", "popqa"); READERS = {"minilm6": ("qwen7b", "phi35", "phi4", "qwen14bmb", "qwen7bmb"), "bgem3": ("qwen7b", "phi35")}
TODO = [(data, rr, reader, k) for data in DATA for rr in READERS for reader in READERS[rr] for k in (5, 10)]


def one(i):
    """One condition: the AUROC of the three sets of signals and the two contrasts with their intervals and labels."""
    data, rr, reader, k = TODO[i]; rng = np.random.default_rng(1750 + i); S = B.signals(rr, data, k); z = B.C.P140.load(rr, reader, data, k)
    y = np.asarray(z["y"], float); n = len(y); q = [str(x) for x in z["qid"]]; mean = np.array([S[x][0] for x in q]); disp = np.array([S[x][1] for x in q]); control = np.asarray(z["score"], float)
    fold = rng.permutation(n) % B.FOLDS; draws = rng.integers(0, n, (B.BOOT, n)); X = {"control": control, "control+mean": np.column_stack([control, mean]), "control+mean+dispersion": np.column_stack([control, mean, disp])}; P = {}
    for a, M in X.items():
        P[a] = np.zeros(n)
        for f in range(B.FOLDS):
            P[a][fold == f] = B.A.combination(M, y, np.flatnonzero(fold != f))[0][fold == f]
    text = f"\n== {data}, {rr}, {reader}, k={k}: {n} questions, wrong by the judge {y.mean():.4f}; AUROC " + ", ".join(f"{a} {roc_auc_score(y, s):.4f}" for a, s in P.items()) + " =="; rows = []
    for name, a, b in B.CONTRASTS:
        d = roc_auc_score(y, P[a]) - roc_auc_score(y, P[b]); D = [roc_auc_score(y[j], P[a][j]) - roc_auc_score(y[j], P[b][j]) for j in draws if 0 < y[j].sum() < n]; lo, hi = np.percentile(D, [2.5, 97.5]); lab = B.P97.label(d, lo, hi, B.MARGIN)
        text += f"\n  {name}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {lab}"; rows.append((name, data, rr, lab, d))
    return text, rows


if __name__ == "__main__":
    with Pool(WORKERS) as pool:
        R = pool.map(one, range(len(TODO)))
    print(f"LABEL: the judge model says the answer is not correct. {len(TODO)} exploratory conditions, out of fold inside each condition."); count = {}
    for text, rows in R:
        print(text)
        for name, data, rr, lab, d in rows:
            count.setdefault((name, data, rr), []).append((lab, d)); count.setdefault((name, data, "both re-rankers"), []).append((lab, d)); count.setdefault((name, "all collections", "both re-rankers"), []).append((lab, d))
    print("\n== per contrast, collection and re-ranker ==")
    for (name, data, rr), v in count.items():
        print(f"  {name}, {data}, {rr}: {len(v)} conditions, " + ", ".join(f"{l} {c}" for l, c in sorted(Counter(x[0] for x in v).items())) + f"; mean difference {np.mean([x[1] for x in v]):+.4f}")
