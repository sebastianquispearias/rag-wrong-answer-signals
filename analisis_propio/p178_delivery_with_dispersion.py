"""Certified delivery with and without the dispersion of the re-ranker on the new questions (plan: ``p178_NOTA_2026-12-31.md``).

Both rules are the reference rule of ``p134_certified_cuts.py`` without a first filter. One combines the strong set
before generation, the mean-score signals of a source of dispersion and the strong reader set; the other adds the
dispersion signals of that source. The combination is fitted and the threshold chosen on the exploratory questions,
over 100 random partitions of them, and the rule is measured on the new questions with the label of the judge.

Usage: python p178_delivery_with_dispersion.py all [workers] | table | smoke
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

ARG = sys.argv[1:]; sys.argv = sys.argv[:1] + ["table"]
import p157_confirmation_with_the_judge as P157  # noqa: E402

C, P134, A = P157.C, P157.C.P134, P157.C.A
W = P157.J.H / "p178"; SEED, SPLITS, TARGETS, MIN_GAIN, MIN_SPLITS = 178, 100, (0.30, 0.20), 0.01, 95


def run(rr, reader, data, k, splits=SPLITS):
    """One condition: for every partition, source and target, the delivered correct answers and error of the two rules."""
    k = int(k); zo, zn = C.pair(rr, reader, data, k); no, nn = len(zo["y"]), len(zn["y"]); y = np.concatenate([zo["y"], zn["y"]]).astype(float); test = no + np.arange(nn)
    both = lambda name: np.vstack([np.asarray(zo[name], float).reshape(no, -1), np.asarray(zn[name], float).reshape(nn, -1)])
    S, R, inf, rows = both("score"), both("conf"), np.array([np.inf]), []
    for s in range(splits):
        perm = np.random.default_rng(SEED + s).permutation(no); fit, cal = perm[:int(0.57 * no)], perm[int(0.57 * no):]; first = np.zeros(no + nn)
        for src in C.SOURCES:
            base = np.column_stack([S, both(f"{src}/mu"), R])
            for side, X in (("without", base), ("with", np.column_stack([base, both(f"{src}/sigma")]))):
                sig = -A.combination(X, y, fit)[0]; cuts = np.quantile(sig[fit], 1 - P134.SHARES)
                for target in TARGETS:
                    c = P134.choose(*P134.counts(first, sig, y, cal, inf, cuts), target, P134.DELTA / len(P134.SHARES))
                    _, correct, wrong, delivered = P134.measure(first, sig, y, test, np.inf, cuts[c[1]]) if c else (0.0, 0.0, 0.0, 0)
                    rows.append({"reranker": rr, "reader": reader, "data": data, "k": k, "split": s, "source": src, "side": side, "target": target, "correct": float(correct), "wrong": int(wrong), "delivered": int(delivered)})
    W.mkdir(exist_ok=True); json.dump(rows, open(W / f"rows_{rr}_{reader}_{data}_k{k}.json", "w")); return f"{rr} {reader} {data} k{k}: {no} exploratory, {nn} new, {splits} partitions"


def table():
    d = pd.DataFrame([r for f in sorted(W.glob("rows_*.json")) for r in json.load(open(f))]); key = ["reranker", "reader", "data", "k", "source", "target"]
    d["error"] = d.wrong / d.delivered.where(d.delivered > 0); p = d.pivot_table(index=key + ["split"], columns="side", values=["correct", "error", "delivered"]); p["diff"] = p[("correct", "with")] - p[("correct", "without")]
    g = p.groupby(level=key); t = pd.DataFrame({"correct_without": g[[("correct", "without")]].median().iloc[:, 0], "correct_with": g[[("correct", "with")]].median().iloc[:, 0], "median_diff": g["diff"].median(),
                                               "positive": g["diff"].apply(lambda v: int((v > 0).sum())), "negative": g["diff"].apply(lambda v: int((v < 0).sum())),
                                               "error_without": g[[("error", "without")]].median().iloc[:, 0], "error_with": g[[("error", "with")]].median().iloc[:, 0],
                                               "nothing_without": g[[("delivered", "without")]].apply(lambda v: int((v.iloc[:, 0] == 0).sum())), "nothing_with": g[[("delivered", "with")]].apply(lambda v: int((v.iloc[:, 0] == 0).sum()))}).reset_index()
    t["reading"] = np.where((t.median_diff >= MIN_GAIN) & (t.positive >= MIN_SPLITS), "more", np.where((t.median_diff <= -MIN_GAIN) & (t.negative >= MIN_SPLITS), "fewer", "no difference of that size"))
    print(f"LABEL: the judge model says the answer is not correct. {d.groupby(['reranker', 'reader', 'data', 'k']).ngroups} conditions, {d.split.nunique()} partitions of the exploratory questions; measured on the new questions.")
    print("correct = correct answers delivered as a share of the new questions; with = with the dispersion signals of the source.\n")
    for target in TARGETS:
        for src in C.SOURCES:
            for data in C.DATA:
                x = t[(t.target == target) & (t.source == src) & (t.data == data)]; n = dict(x.reading.value_counts())
                print(f"target {target:.2f}, {src:12s} {data:8s}: more in {n.get('more', 0)} of {len(x)}, fewer in {n.get('fewer', 0)}; median difference from {x.median_diff.min():+.4f} to {x.median_diff.max():+.4f} (mean {x.median_diff.mean():+.4f}); "
                      f"median error without {x.error_without.min():.4f} to {x.error_without.max():.4f}, with {x.error_with.min():.4f} to {x.error_with.max():.4f}")
    for data in C.DATA:
        h = int(((t.target == 0.30) & (t.source == "public") & (t.data == data) & (t.reading == "more")).sum()); print(f"\nreading of the plan, dropout, {data}, target 0.30: more in {h} of 8; the sentence stands with at most 1: {'STANDS' if h <= 1 else 'DOES NOT STAND'}", end="")
    print("\n\n" + t.round(4).to_string(index=False)); t.to_csv(P157.C.HERE / "out" / "p178_rows.csv", index=False)


if __name__ == "__main__":
    if ARG and ARG[0] == "smoke":
        print(run("minilm6", "qwen7b", "popqa", 5, 3)); table()
    elif ARG and ARG[0] == "all":
        todo = [(rr, reader, data, k) for rr in C.RERANKERS for reader in C.READERS for data in C.DATA for k in C.DEPTHS]
        with Pool(int(ARG[1]) if len(ARG) > 1 else 4) as pool:
            for h in pool.starmap(run, todo):
                print(h, flush=True)
    else:
        table()
