"""Whether the uncertainty of the evidential re-ranker adds to the strong control for detecting wrong answers (plan: ``p141i_NOTA_2026-12-31.md``; not planned).

Usage: python p141i_evidential_detection.py > out/p141i_report.txt

The exploratory questions of TriviaQA and PopQA, two re-rankers, Qwen2.5-7B and Phi-3.5, five and ten passages. Per question,
over the passages the re-ranker delivers, in its order: the evidential score gives three signals (first passage, mean of the
delivered, last delivered minus the next) and the uncertainty 2 / (alpha0 + alpha1) gives two (first passage, mean of the
delivered). Everything is fitted out of fold on the questions of the condition: the strong control with the score signals,
against the same with the uncertainty signals; and the strong control with the score signals against the strong control
alone. Judge label, 2,000 resamples, margin 0.01.
"""
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.argv = sys.argv[:1] + ["table"]
import p157_confirmation_with_the_judge as P157  # noqa: E402
import p114_abstention_three_groups as A  # noqa: E402
import p97_sigma_predicted_from_mean as P97  # noqa: E402

C = P157.C; OUT = C.H / "b93" / "out_public"; FOLDS, BOOT, SEED, MARGIN = 5, 2000, 141, 0.01
CONTRASTS = (("evidential uncertainty over the strong control with the evidential score", "control+mean+dispersion", "control+mean"), ("evidential score over the strong control", "control+mean", "control"))


def signals(rr, name, k):
    """Three signals of the evidential score and two of its uncertainty per question, over the k passages the re-ranker delivers."""
    key = dict(dtype={"query_id": str, "doc_name": str}); top = pd.read_csv(OUT / f"rag_{rr}" / f"{name}_candidates.csv", **key); llm = pd.read_csv(OUT / f"rag_evid_bertbase_vocab_{rr}" / f"{name}_candidates.csv", **key).rename(columns={"vacuity": "ce_sigma"})
    m = top[["query_id", "doc_name", "ce_deterministic", "cand_rank_bm25"]].merge(llm[["query_id", "doc_name", "ce_mu", "ce_sigma"]], on=["query_id", "doc_name"]); assert len(m) == len(top) == len(llm)
    out = {}
    for q, g in m.sort_values(["query_id", "ce_deterministic", "cand_rank_bm25"], ascending=[True, False, True], kind="stable").groupby("query_id", sort=False):
        mu, sd = g["ce_mu"].to_numpy(float), g["ce_sigma"].to_numpy(float); assert len(mu) > k
        out[q] = ([mu[0], mu[:k].mean(), mu[k - 1] - mu[k]], [sd[0], sd[:k].mean()])
    return out


def main():
    rng = np.random.default_rng(SEED); count = {}
    for data in C.DATA:
        for rr in C.RERANKERS:
            if not (OUT / f"rag_evid_bertbase_vocab_{rr}" / f"{data}_candidates.csv").exists():
                print(f"\n{data} {rr}: scores of p141 not available"); continue
            for k in C.DEPTHS:
                S = signals(rr, data, k)
                for reader in C.READERS:
                    z = C.pair(rr, reader, data, k)[0]; y = np.asarray(z["y"], float); n = len(y); q = [str(x) for x in z["qid"]]
                    mean = np.array([S[x][0] for x in q]); disp = np.array([S[x][1] for x in q]); control = np.asarray(z["score"], float); fold = rng.permutation(n) % FOLDS; draws = rng.integers(0, n, (BOOT, n))
                    X = {"control": control, "control+mean": np.column_stack([control, mean]), "control+mean+dispersion": np.column_stack([control, mean, disp])}; P = {}
                    for a, M in X.items():
                        P[a] = np.zeros(n)
                        for f in range(FOLDS):
                            P[a][fold == f] = A.combination(M, y, np.flatnonzero(fold != f))[0][fold == f]
                    print(f"\n== {data}, {rr}, {reader}, k={k}: {n} questions, wrong by the judge {y.mean():.4f}; AUROC " + ", ".join(f"{a} {roc_auc_score(y, s):.4f}" for a, s in P.items()) + " ==")
                    for name, a, b in CONTRASTS:
                        d = roc_auc_score(y, P[a]) - roc_auc_score(y, P[b]); D = [roc_auc_score(y[i], P[a][i]) - roc_auc_score(y[i], P[b][i]) for i in draws if 0 < y[i].sum() < n]; lo, hi = np.percentile(D, [2.5, 97.5]); lab = P97.label(d, lo, hi, MARGIN)
                        print(f"  {name}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {lab}"); count.setdefault((name, data), []).append((lab, d))
    print("\n== per contrast and collection ==")
    for (name, data), v in count.items():
        print(f"  {name}, {data}: {len(v)} conditions, " + ", ".join(f"{l} {c}" for l, c in Counter(x[0] for x in v).items()) + f"; mean difference {np.mean([x[1] for x in v]):+.4f}")


if __name__ == "__main__":
    main()
