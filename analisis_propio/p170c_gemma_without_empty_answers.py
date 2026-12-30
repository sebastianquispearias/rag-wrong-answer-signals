"""The readings of ``p170b`` for Gemma-2 9B without the answers that have no token (note: ``p170c_NOTA_2026-12-29.md``; not planned).

Usage: python p170c_gemma_without_empty_answers.py > out/p170c_report.txt

``p170b`` sets the six reader signals of an empty answer to zero. Here every condition is computed twice with the code of
``p170b``: on all its records, where each printed line must be found in ``out/p170b_report.txt``, and on the records whose
answer has at least one token, with the same folds for the questions that remain and 2,000 new resamples. The random stream
of ``p170b`` is consumed in the same order, so the first computation is the stored one.
"""
import pathlib

import numpy as np
from sklearn.metrics import roc_auc_score

import p170b_gemma_readings as G

A, P97 = G.A, G.P97
STORED = " ".join((pathlib.Path(__file__).parent / "out" / "p170b_report.txt").read_text().split())


def contrasts(X, y, fold, draws, keep):
    """Areas and labelled differences of the four contrasts on the records in ``keep``."""
    y = y[keep]; fold = fold[keep]; n = len(y); six = X["six"][keep]

    def fit(M):
        out = np.zeros(n)
        for f in range(G.FOLDS):
            out[fold == f] = A.combination(M, y, np.flatnonzero(fold != f))[0][fold == f]
        return out
    P = {"conf": -six[:, 0], "score": fit(X["score"][keep]), "reader": fit(six), "before": fit(X["before"][keep]), "both": fit(np.column_stack([X["before"][keep], six]))}
    rows = []
    for name, a, b in G.CONTRASTS:
        d = roc_auc_score(y, P[a]) - roc_auc_score(y, P[b]); D = [roc_auc_score(y[i], P[a][i]) - roc_auc_score(y[i], P[b][i]) for i in draws]; lo, hi = np.percentile(D, [2.5, 97.5])
        rows.append((name, d, lo, hi, P97.label(d, lo, hi, G.MARGIN)))
    return n, y.mean(), {a: roc_auc_score(y, s) for a, s in P.items()}, rows


def main():
    rng = np.random.default_rng(G.SEED); rng2 = np.random.default_rng(1700); compared = missing = empty_total = 0; changed = []; summary = {}
    for data in ("nq", "hotpotqa", "triviaqa", "popqa"):
        for k in (5, 10):
            X, Y = G.condition("gemma2", data, k); n = len(X["six"]); fold = rng.permutation(n) % G.FOLDS; draws = rng.integers(0, n, (G.BOOT, n))
            some = X["six"][:, 5] > 0; m = int(some.sum()); empty_total += n - m; draws2 = rng2.integers(0, m, (G.BOOT, m))
            for label, y in Y.items():
                if label == "phi4":
                    continue
                n1, w1, auc1, full = contrasts(X, y, fold, draws, np.ones(n, bool)); n2, w2, auc2, part = contrasts(X, y, fold, draws2, some)
                head = f"gemma2 {data} k={k} label {label}: {n1} questions, wrong {w1:.4f}; AUROC " + ", ".join(f"{a} {s:.4f}" for a, s in auc1.items())
                lines = [head] + [f"{name.strip()}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {lab}" for name, d, lo, hi, lab in full]
                compared += len(lines); missing += sum(" ".join(x.split()) not in STORED for x in lines)
                print(f"\n{head}\n  without the {n - m} empty answers: {n2} questions, wrong {w2:.4f}; AUROC " + ", ".join(f"{a} {s:.4f}" for a, s in auc2.items()))
                if label == "judge":
                    print(f"  empty answers accepted by the judge: {int((y[~some] == 0).sum())} of {n - m}")
                for (name, d, lo, hi, lab), (_, d2, lo2, hi2, lab2) in zip(full, part):
                    print(f"  {name}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {lab}  |  without empty {d2:+.4f} [{lo2:+.4f}, {hi2:+.4f}] {lab2}" + ("  <-- LABEL CHANGES" if lab != lab2 else ""))
                    summary.setdefault((label, name.strip(), data), []).append(f"{lab} -> {lab2}")
                    if lab != lab2:
                        changed.append(f"{data} k={k} label {label}, {name.strip()}: {lab} -> {lab2}")
    print("\n== per label, contrast and collection: label with all records -> without empty answers, at 5 and 10 passages ==")
    for (label, name, data), v in summary.items():
        print(f"  {label:12s} {name:50s} {data:9s} {'; '.join(v)}")
    print(f"\nrecords without a token over the 8 conditions: {empty_total}")
    print(f"contrasts whose label changes: {len(changed)}" + "".join("\n  " + c for c in changed))
    print(f"\nlines of the computation on all records compared with out/p170b_report.txt: {compared}, not found: {missing}")
    print("GATE PASSED" if compared > 0 and missing == 0 else "GATE FAILED")


if __name__ == "__main__":
    main()
