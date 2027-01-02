"""Whether the dispersion of the BERT-L2 ensemble adds to the strong control (plan: ``p180_NOTA_2027-01-01.md``).

Usage: python p180b_ensemble_detection.py [workers] > out/p180b_report.txt

The procedure of ``p175b`` and ``p175c`` with the scores of ``rag_ens_l2_<re-ranker>``: three signals of the mean of the
five models and two of their standard deviation, fitted out of fold inside each condition, judge label, 2,000 resamples,
margin 0.01. First the 16 conditions of the new questions, then the 56 exploratory ones. Seed 1800 plus the index.
"""
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 8; sys.argv = sys.argv[:1]
import p175b_llm_wording_detection as B  # noqa: E402

C = B.C; READERS = {"minilm6": ("qwen7b", "phi35", "phi4", "qwen14bmb", "qwen7bmb"), "bgem3": ("qwen7b", "phi35")}
NEW = [("new", data, rr, reader, k) for data in C.DATA for rr in C.RERANKERS for reader in C.READERS for k in C.DEPTHS]
OLD = [("exploratory", data, rr, reader, k) for data in ("nq", "hotpotqa", "triviaqa", "popqa") for rr in READERS for reader in READERS[rr] for k in (5, 10)]
TODO = NEW + OLD; NAMES = (("dispersion of the ensemble over the strong control with its mean", "control+mean+dispersion", "control+mean"), ("mean of the ensemble over the strong control", "control+mean", "control"))


def signals(rr, name, k):
    """Three signals of the mean and two of the dispersion per question, over the k passages the re-ranker delivers."""
    key = dict(dtype={"query_id": str, "doc_name": str}); top = pd.read_csv(B.OUT / f"rag_{rr}" / f"{name}_candidates.csv", **key); ens = pd.read_csv(B.OUT / f"rag_ens_l2_{rr}" / f"{name}_candidates.csv", **key)
    m = top[["query_id", "doc_name", "ce_deterministic", "cand_rank_bm25"]].merge(ens[["query_id", "doc_name", "ce_mu", "ce_sigma"]], on=["query_id", "doc_name"]); assert len(m) == len(top) == len(ens)
    out = {}
    for q, g in m.sort_values(["query_id", "ce_deterministic", "cand_rank_bm25"], ascending=[True, False, True], kind="stable").groupby("query_id", sort=False):
        mu, sd = g["ce_mu"].to_numpy(float), g["ce_sigma"].to_numpy(float); assert len(mu) > k
        out[q] = ([mu[0], mu[:k].mean(), mu[k - 1] - mu[k]], [sd[0], sd[:k].mean()])
    return out


def one(i):
    part, data, rr, reader, k = TODO[i]; rng = np.random.default_rng(1800 + i); new = part == "new"; S = signals(rr, data + ("2" if new else ""), k)
    z = C.pair(rr, reader, data, k)[1] if new else C.P140.load(rr, reader, data, k); y = np.asarray(z["y"], float); n = len(y); q = [str(x) for x in z["qid"]]
    mean = np.array([S[x][0] for x in q]); disp = np.array([S[x][1] for x in q]); control = np.asarray(z["score"], float); fold = rng.permutation(n) % B.FOLDS; draws = rng.integers(0, n, (B.BOOT, n))
    X = {"control": control, "control+mean": np.column_stack([control, mean]), "control+mean+dispersion": np.column_stack([control, mean, disp])}; P = {}
    for a, M in X.items():
        P[a] = np.zeros(n)
        for f in range(B.FOLDS):
            P[a][fold == f] = B.A.combination(M, y, np.flatnonzero(fold != f))[0][fold == f]
    text = f"\n== {part}, {data}, {rr}, {reader}, k={k}: {n} questions, wrong by the judge {y.mean():.4f}; AUROC " + ", ".join(f"{a} {roc_auc_score(y, s):.4f}" for a, s in P.items()) + " =="; rows = []
    for name, a, b in NAMES:
        d = roc_auc_score(y, P[a]) - roc_auc_score(y, P[b]); D = [roc_auc_score(y[j], P[a][j]) - roc_auc_score(y[j], P[b][j]) for j in draws if 0 < y[j].sum() < n]; lo, hi = np.percentile(D, [2.5, 97.5]); lab = B.P97.label(d, lo, hi, B.MARGIN)
        text += f"\n  {name}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {lab}"; rows.append((name, part, data, lab, d))
    return text, rows


if __name__ == "__main__":
    with Pool(WORKERS) as pool:
        R = pool.map(one, range(len(TODO)))
    print(f"LABEL: the judge model says the answer is not correct. {len(NEW)} conditions of the new questions and {len(OLD)} exploratory ones, out of fold inside each condition."); count = {}
    for text, rows in R:
        print(text)
        for name, part, data, lab, d in rows:
            count.setdefault((name, part, data), []).append((lab, d)); count.setdefault((name, part, "all collections"), []).append((lab, d))
    print("\n== per contrast, part and collection ==")
    for (name, part, data), v in count.items():
        print(f"  {name}, {part}, {data}: {len(v)} conditions, " + ", ".join(f"{l} {c}" for l, c in sorted(Counter(x[0] for x in v).items())) + f"; mean difference {np.mean([x[1] for x in v]):+.4f}")
