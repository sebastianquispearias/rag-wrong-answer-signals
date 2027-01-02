"""The contrasts of ``p175b`` with the detector fitted on the exploratory questions and evaluated on the new ones (plan: ``p175_NOTA_2_2027-01-01.md``).

Usage: python p175d_llm_wording_fitted_on_exploratory.py > out/p175d_report.txt
"""
import sys
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score

sys.argv = sys.argv[:1]
import p175b_llm_wording_detection as B  # noqa: E402

C = B.C; SEED = 1751

if __name__ == "__main__":
    rng = np.random.default_rng(SEED); count = {}
    print("LABEL: the judge model says the answer is not correct. Detector fitted on the exploratory questions, evaluated on the new ones.")
    for data in C.DATA:
        for rr in C.RERANKERS:
            for k in C.DEPTHS:
                So, Sn = B.signals(rr, data, k), B.signals(rr, data + "2", k)
                for reader in C.READERS:
                    zo, zn = C.pair(rr, reader, data, k); no, nn = len(zo["y"]), len(zn["y"]); y = np.concatenate([zo["y"], zn["y"]]).astype(float); yn = y[no:]; old = np.arange(no)
                    rows = lambda z, S, j: np.array([S[str(x)][j] for x in z["qid"]]); mean = np.vstack([rows(zo, So, 0), rows(zn, Sn, 0)]); disp = np.vstack([rows(zo, So, 1), rows(zn, Sn, 1)])
                    control = np.vstack([np.asarray(zo["score"], float), np.asarray(zn["score"], float)]); draws = rng.integers(0, nn, (B.BOOT, nn))
                    X = {"control": control, "control+mean": np.column_stack([control, mean]), "control+mean+dispersion": np.column_stack([control, mean, disp])}; P = {a: B.A.combination(M, y, old)[0][no:] for a, M in X.items()}
                    print(f"\n== {data}, {rr}, {reader}, k={k}: {no} exploratory, {nn} new; AUROC " + ", ".join(f"{a} {roc_auc_score(yn, s):.4f}" for a, s in P.items()) + " ==")
                    for name, a, b in B.CONTRASTS:
                        d = roc_auc_score(yn, P[a]) - roc_auc_score(yn, P[b]); D = [roc_auc_score(yn[i], P[a][i]) - roc_auc_score(yn[i], P[b][i]) for i in draws]; lo, hi = np.percentile(D, [2.5, 97.5]); lab = B.P97.label(d, lo, hi, B.MARGIN)
                        print(f"  {name}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {lab}"); count.setdefault((name, data), []).append((lab, d))
    print("\n== per contrast and collection ==")
    for (name, data), v in count.items():
        print(f"  {name}, {data}: {len(v)} conditions, " + ", ".join(f"{l} {c}" for l, c in sorted(Counter(x[0] for x in v).items())) + f"; mean difference {np.mean([x[1] for x in v]):+.4f}")
