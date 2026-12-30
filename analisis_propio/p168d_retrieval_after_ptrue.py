"""Whether the retrieval set adds to the reader set once P(True) is included (note: ``p168d_NOTA_2026-12-30.md``; not planned).

Usage: python p168d_retrieval_after_ptrue.py > out/p168d_report.txt

The four conditions of ``p168b`` with its folds, regression, resamples and margin. The retrieval set of the new questions is
the one stored for the confirmation and is matched to the questions by identifier. The gate compares the areas of the reader
set and of the reader set with P(True) with the lines of ``out/p168b_report.txt``.
"""
import pathlib
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

import p168b_baselines_report as R

sys.argv = sys.argv[:1] + ["table"]
import p157_confirmation_with_the_judge as P157  # noqa: E402

C = P157.C

A, P97 = R.A, R.P97
STORED = " ".join((pathlib.Path(__file__).parent / "out" / "p168b_report.txt").read_text().split())
CONTRASTS = (("1. retrieval set + reader set minus reader set", "both", "reader"), ("2. retrieval set + reader set + P(True) minus reader set + P(True)", "all", "reader+ptrue"),
             ("3. reader set + P(True) minus retrieval set + reader set", "reader+ptrue", "both"))


def main():
    rng = np.random.default_rng(R.SEED); compared = missing = 0
    for data in ("triviaqa2", "popqa2"):
        for tag in ("qwen7b", "phi35"):
            z = R.load(data, tag); y = z["y"]; n = len(y); fold = rng.permutation(n) % R.FOLDS; draws = rng.integers(0, n, (R.BOOT, n))
            zn = C.pair("minilm6", tag, data[:-1], R.K)[1]; row = {str(q): i for i, q in enumerate(zn["qid"])}; S = np.asarray(zn["score"], float)[[row[str(q)] for q in z["qid"]]]
            same = float(np.mean(np.asarray(zn["y"], float)[[row[str(q)] for q in z["qid"]]] == y))

            def score(X):
                out = np.zeros(n)
                for f in range(R.FOLDS):
                    out[fold == f] = A.combination(X, y, np.flatnonzero(fold != f))[0][fold == f]
                return out
            P = {"reader": score(z["six"]), "reader+ptrue": score(np.column_stack([z["six"], z["ptrue"]])), "retrieval": score(S), "both": score(np.column_stack([S, z["six"]])), "all": score(np.column_stack([S, z["six"], z["ptrue"]]))}
            auc = {a: roc_auc_score(y, s) for a, s in P.items()}
            for line in (f"AUROC {'reader set':48s} {auc['reader']:.4f}", f"AUROC {'reader set + P(True)':48s} {auc['reader+ptrue']:.4f}"):
                compared += 1; missing += " ".join(line.split()) not in STORED
            print(f"\n== {data}, {tag}: {n} questions, wrong by the judge {y.mean():.4f}; retrieval set of {S.shape[1]} signals; labels equal to those stored for the confirmation in {same:.4f} of the questions ==")
            print("  AUROC " + ", ".join(f"{a} {v:.4f}" for a, v in auc.items()))
            for name, a, b in CONTRASTS:
                d = auc[a] - auc[b]; D = [roc_auc_score(y[i], P[a][i]) - roc_auc_score(y[i], P[b][i]) for i in draws if 0 < y[i].sum() < n]; lo, hi = np.percentile(D, [2.5, 97.5])
                print(f"  {name}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {P97.label(d, lo, hi, R.MARGIN)}")
    print(f"\nareas compared with out/p168b_report.txt: {compared}, not found: {missing}")
    print("GATE PASSED" if compared and not missing else "GATE FAILED"); sys.exit(0 if compared and not missing else 1)


if __name__ == "__main__":
    main()
