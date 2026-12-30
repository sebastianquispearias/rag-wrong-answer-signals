"""Adapting the cut to a new collection by correcting the level of a predictor fitted elsewhere (plan: ``p153_NOTA_2026-12-27.md``).

Usage: python p153_one_parameter_adaptation.py run <re-ranker> <reader> <depth> | all [workers] | table
"""
import glob
import json
import re
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize, minimize_scalar

import p120b_labels_for_the_threshold_corrected as B

P, A, F, DATA, SIZES, DRAWS, SEED, TARGETS, choose, measure = B.P, B.A, B.F, B.DATA, B.SIZES, B.DRAWS, B.SEED, B.TARGETS, B.choose, B.measure
ROWS = F.STORE.parent / "p153"; RULES = ("certified rule on n labels", "observed rule on n labels", "shift (one parameter)", "shift and slope (two parameters)")
CONFIGS = sorted(re.match(r".*p120_labels_(.+)_(.+)_k(\d+)\.txt", f).groups() for f in glob.glob(str(P.HERE / "out" / "p120_labels_*.txt")))


def nll(q, y):
    q = np.clip(q, 1e-9, 1 - 1e-9); return -float(np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)))


def calibrated(z, y, idx, slope):
    """Predicted probability of a wrong answer for every question, with the shift (and the slope) fitted on the labelled questions ``idx``."""
    sig = lambda v: 1 / (1 + np.exp(-v))
    if not slope:
        b = minimize_scalar(lambda b: nll(sig(z[idx] + b), y[idx]), bounds=(-10, 10), method="bounded").x; return sig(z + b)
    r = minimize(lambda p: nll(sig(p[0] * z[idx] + p[1]), y[idx]) + 1e-3 * (p[0] - 1) ** 2, [1.0, 0.0], method="Nelder-Mead").x; return sig(r[0] * z + r[1])


def unlabelled_cut(q, meas, target):
    """The largest set of the measurement questions, by increasing predicted probability, whose mean predicted probability is at most the target."""
    o = meas[np.argsort(q[meas], kind="stable")]; m = np.flatnonzero(np.cumsum(q[o]) / np.arange(1, len(o) + 1) <= target)
    return o[: m.max() + 1] if len(m) else o[:0]


def run(rr, reader, k):
    Z = {d: F.load(rr, reader, d, int(k)) for d in DATA}; rows = []
    for test in DATA:
        z = Z[test]; y = z["y"].astype(float); rng = np.random.default_rng(SEED); perm = rng.permutation(len(y)); meas, pool = perm[: len(y) // 2], perm[len(y) // 2:]
        others = [d for d in DATA if d != test]; build = lambda q: np.column_stack([q["score"], q["conf"]])
        Xf = np.vstack([build(Z[d]) for d in others]); yf = np.concatenate([Z[d]["y"] for d in others]).astype(float)
        s = A.combination(np.vstack([Xf, build(z)]), np.concatenate([yf, y]), np.arange(len(yf)))[0][len(yf):]
        for t in TARGETS:
            ref = measure(s, y, meas, choose(s, y, meas, t, False))
            for n in SIZES:
                if n > len(pool):
                    continue
                acc = {r: [] for r in RULES}
                for _ in range(DRAWS):
                    idx = rng.choice(pool, n, replace=False)
                    acc[RULES[0]].append(measure(s, y, meas, choose(s, y, idx, t, True))); acc[RULES[1]].append(measure(s, y, meas, choose(s, y, idx, t, False)))
                    for name, slope in ((RULES[2], False), (RULES[3], True)):
                        kept = unlabelled_cut(calibrated(s, y, idx, slope), meas, t); acc[name].append((len(kept) / len(meas), float(y[kept].mean()) if len(kept) else float("nan")))
                for name, v in acc.items():
                    v = np.array(v); live = v[:, 0] > 0; within = float(np.mean(v[live, 1] <= t)) if live.any() else float("nan"); none = float(np.mean(~live))
                    rows.append({"reranker": rr, "reader": reader, "k": int(k), "data": test, "target": t, "n": n, "rule": name, "answered": float(v[:, 0].mean()), "error": float(np.nanmean(v[:, 1])) if live.any() else float("nan"),
                                 "within": within, "none": none, "reference": ref[0], "enough": bool(within >= 0.9 and none <= 0.1 and v[:, 0].mean() >= 0.5 * ref[0] and ref[0] > 0)})
    ROWS.mkdir(parents=True, exist_ok=True); json.dump(rows, open(ROWS / f"rows_{rr}_{reader}_k{k}.json", "w")); return f"{rr} {reader} k{k}: {len(rows)} rows"


def star(c):
    return run(*c)


def table():
    import pandas as pd
    d = pd.DataFrame([r for f in sorted(ROWS.glob("rows_*.json")) for r in json.load(open(f))]); cell = ["reranker", "reader", "k", "data", "target"]
    print(f"{d.groupby(['reranker', 'reader', 'k']).ngroups} configurations, signal 'score + reader confidence' fitted on the other three collections; {DRAWS} draws per size\n")
    for t in TARGETS:
        print(f"target {t:.2f}: mean over configurations and collections of answered / error among the answered / share of the answering draws within the target / share of draws that answer nothing")
        for rule in RULES:
            x = d[(d.target == t) & (d.rule == rule)]
            print(f"  {rule:34s} " + " | ".join(f"n={n}: {g.answered.mean():.3f} / {g.error.mean():.3f} / {g.within.mean():.2f} / {g.none.mean():.2f}" for n, g in x.groupby("n")))
        print("  per collection, share within the target at n = 100: " + " | ".join(f"{c}: " + ", ".join(f"{r.split(' (')[0].split(' on')[0]} {d[(d.target == t) & (d.rule == r) & (d.data == c) & (d.n == 100)].within.mean():.2f}" for r in RULES) for c in DATA)); print()
    first = d[d.enough].groupby(cell + ["rule"]).n.min().unstack("rule"); print(f"cells (configuration, collection, target) where some rule is enough: {len(first)} of {d.groupby(cell).ngroups}")
    for rule in RULES:
        print(f"  {rule:34s} enough in {int(first[rule].notna().sum()) if rule in first else 0} cells" + (f"; smallest sufficient n: " + ", ".join(f"{int(n)} in {c}" for n, c in first[rule].value_counts().sort_index().items()) if rule in first else ""))
    for rule in RULES[2:]:
        if rule in first:
            other = first[[r for r in RULES[:2] if r in first]].min(axis=1).fillna(np.inf); mine = first[rule].fillna(np.inf)
            print(f"  {rule}: smallest sufficient n below that of both rules on n labels in {int((mine < other).sum())} of {len(first)} cells, equal in {int((mine == other).sum())}, above or never enough in {int((mine > other).sum())}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "run":
        print(run(*args[1:4]))
    elif args[0] == "all":
        with Pool(int(args[1]) if len(args) > 1 else 4) as pool:
            for h in pool.imap_unordered(star, CONFIGS):
                print(h, flush=True)
    else:
        table()
