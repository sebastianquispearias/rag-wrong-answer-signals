"""The contrasts of ``p168b`` and ``p168d`` without the records that repeat a question text (note: addendum of ``p168d_NOTA_2026-12-30.md``).

Usage: python p168e_baselines_without_repeated_texts.py > out/p168e_report.txt

Each condition is computed twice with the folds of ``p168b``: on all its records, where every contrast must be found, with
its interval and label, inside the block of the same collection and reader of the two stored reports, and on the records
that are the first occurrence of their question text. P(True) must come from the files of ``p168c``.
"""
import json
import pathlib
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

import p168b_baselines_report as R

sys.argv = sys.argv[:1] + ["table"]
import p157_confirmation_with_the_judge as P157  # noqa: E402

C, A, P97 = P157.C, R.A, R.P97
OUT = pathlib.Path(__file__).parent / "out"
CONTRASTS = (("reader set + P(True) minus reader set", "reader+ptrue", "reader", "b"), ("reader set + agreement of samples minus reader set", "reader+agree", "reader", "b"),
             ("1. retrieval set + reader set minus reader set", "both", "reader", "d"), ("2. retrieval set + reader set + P(True) minus reader set + P(True)", "all", "reader+ptrue", "d"),
             ("3. reader set + P(True) minus retrieval set + reader set", "reader+ptrue", "both", "d"))


def blocks(name):
    """The lines of a stored report by collection and reader, spaces collapsed."""
    B = {}; key = None
    for l in (OUT / name).read_text().split("\n"):
        if l.startswith("== "):
            key = tuple(l[3:].split(":")[0].split(", "))
        elif key:
            B.setdefault(key, []).append(" ".join(l.split()))
    return B


def contrasts(P, y, draws):
    n = len(y); rows = []
    for name, a, b, rep in CONTRASTS:
        d = roc_auc_score(y, P[a]) - roc_auc_score(y, P[b]); D = [roc_auc_score(y[i], P[a][i]) - roc_auc_score(y[i], P[b][i]) for i in draws if 0 < y[i].sum() < n]; lo, hi = np.percentile(D, [2.5, 97.5])
        rows.append((name, rep, d, lo, hi, P97.label(d, lo, hi, R.MARGIN)))
    return rows


def main():
    rng = np.random.default_rng(R.SEED); rng2 = np.random.default_rng(1681); stored = {"b": blocks("p168b_report.txt"), "d": blocks("p168d_report.txt")}; compared = missing = 0; changed = []
    for data in ("triviaqa2", "popqa2"):
        T = {str(q["qid"]): q["question"].strip().lower() for q in json.load(open(R.H / "p98_minilm6" / data / "plan.json"))["queries"]}
        for tag in ("qwen7b", "phi35"):
            source = R.H / "p168c" / f"{data}_{tag}_ptrue.jsonl"
            assert source.exists() and all("log_odds" in json.loads(l) for l in open(source)), "P(True) must be read as the difference of logits of p168c in every record"
            z = R.load(data, tag); y = z["y"]; n = len(y); fold = rng.permutation(n) % R.FOLDS; draws = rng.integers(0, n, (R.BOOT, n))
            zn = C.pair("minilm6", tag, data[:-1], R.K)[1]; row = {str(q): i for i, q in enumerate(zn["qid"])}; S = np.asarray(zn["score"], float)[[row[str(q)] for q in z["qid"]]]
            seen = set(); first = np.array([not (T[str(q)] in seen or seen.add(T[str(q)])) for q in z["qid"]]); m = int(first.sum()); texts = {}
            for q, f in zip(z["qid"], fold):
                texts.setdefault(T[str(q)], set()).add(int(f))
            X = {"reader": z["six"], "reader+ptrue": np.column_stack([z["six"], z["ptrue"]]), "reader+agree": np.column_stack([z["six"], z["agree"]]), "both": np.column_stack([S, z["six"]]), "all": np.column_stack([S, z["six"], z["ptrue"]])}

            def scores(keep):
                yy, ff = y[keep], fold[keep]; P = {}
                for a, M in X.items():
                    M = M[keep]; out = np.zeros(len(yy))
                    for f in range(R.FOLDS):
                        out[ff == f] = A.combination(M, yy, np.flatnonzero(ff != f))[0][ff == f]
                    P[a] = out
                return P, yy
            P1, y1 = scores(np.ones(n, bool)); full = contrasts(P1, y1, draws); P2, y2 = scores(first); part = contrasts(P2, y2, rng2.integers(0, m, (R.BOOT, m)))
            print(f"\n== {data}, {tag}: {n} records, {len(texts)} distinct question texts, {n - m} records dropped, texts in more than one fold {sum(len(v) > 1 for v in texts.values())} ==")
            for (name, rep, d, lo, hi, lab), (_, _, d2, lo2, hi2, lab2) in zip(full, part):
                line = f"{name}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {lab}"; compared += 1; missing += " ".join(line.split()) not in stored[rep][(data, tag)]
                print(f"  {name}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {lab}  |  first texts {d2:+.4f} [{lo2:+.4f}, {hi2:+.4f}] {lab2}" + ("  <-- LABEL CHANGES" if lab != lab2 else ""))
                if lab != lab2:
                    changed.append(f"{data} {tag}, {name}: {lab} -> {lab2}")
    print(f"\ncontrasts whose label changes without the repeated texts: {len(changed)}" + "".join("\n  " + c for c in changed))
    print(f"contrasts on all records compared, by collection and reader, with the stored reports: {compared}, not found: {missing}")
    ok = compared == 20 and missing == 0; print("GATE PASSED" if ok else "GATE FAILED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
