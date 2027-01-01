"""The certified delivery cut of ``p134`` against SGR, fixed-sequence testing and conformal selection (plan: ``p150_NOTA_2026-12-27.md``).

Usage: python p150_delivery_cut_against_published_procedures.py run <re-ranker> <reader> <collection> <depth> | all [workers] | table
"""
import json
from math import ceil, log2
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import beta

import p134_certified_cuts as P

ARGS, A, F, SPLITS, SEED, TARGETS, DELTA, SHARES, DATA = P.ARGS, P.A, P.F, P.SPLITS, P.SEED, P.TARGETS, P.DELTA, P.SHARES, P.DATA
ROWS = F.STORE.parent / "p150"
PROCEDURES = ("grid with Bonferroni (p134)", "fixed sequence over the grid", "SGR (Geifman and El-Yaniv)", "conformal selection (expected error)", "observed rule (no guarantee)")


def upper(wrong, n, level):
    """Exact binomial (Clopper-Pearson) upper bound of the error rate."""
    return 1.0 if wrong >= n else float(beta.ppf(1 - level, wrong + 1, n - wrong))


def grid(s, y, cal, cuts, target, mode):
    """The most lenient cut of the grid that passes; ``mode``: bonferroni, sequence (stops at the first failure from the strictest) or observed."""
    best = None
    for c in cuts:                                                    # cuts go from the strictest to the most lenient
        d = cal[s[cal] >= c]; n, w = len(d), int(y[d].sum())
        ok = n > 0 and (w <= target * n if mode == "observed" else upper(w, n, DELTA / len(cuts) if mode == "bonferroni" else DELTA) <= target)
        if ok:
            best = c
        elif mode == "sequence":
            break
    return best


def sgr(s, y, cal, target):
    """Algorithm 1 of Geifman and El-Yaniv: binary search with the exact bound at level delta over the number of steps; delivers only if the last bound is below the target."""
    order = cal[np.argsort(s[cal], kind="stable")]; m = len(order); k = ceil(log2(m)); lo, hi, last = 1, m, None
    for _ in range(k):
        z = ceil((lo + hi) / 2); d = order[z - 1:]; b = upper(int(y[d].sum()), len(d), DELTA / k); last = (s[order[z - 1]], b)
        if b < target:
            hi = z
        else:
            lo = z
    return last[0] if last[1] < target else None


def conformal(s, y, cal, test, target):
    """Conformal p-values of the hypothesis "the answer is wrong" and Benjamini-Hochberg at the level of the target; returns the delivered test questions."""
    wrong = np.sort(s[cal][y[cal] > 0]); p = (1 + len(wrong) - np.searchsorted(wrong, s[test], side="left")) / (len(cal) + 1)
    o = np.argsort(p, kind="stable"); passed = np.flatnonzero(p[o] <= target * np.arange(1, len(p) + 1) / len(p))
    return test[o[: passed.max() + 1]] if len(passed) else test[:0]


def run(rr, reader, data, k):
    z = P.LOAD(rr, reader, data, int(k)); y = z["y"].astype(float); R = z["conf"]; S = z["score"]; n = len(y); a, b = int(0.4 * n), int(0.7 * n); rng = np.random.default_rng(SEED); acc = {}
    for _ in range(SPLITS):
        perm = rng.permutation(n); fit, cal, test = perm[:a], perm[a:b], perm[b:]; rng.random(n)                    # the draw keeps the stream of p134
        sig = {"confidence": R if R.ndim == 1 else -A.combination(R, y, fit)[0], "score + confidence": -A.combination(np.column_stack([S, R]), y, fit)[0]}
        for name, s in sig.items():
            cuts = np.quantile(s[fit], 1 - SHARES)
            for t in TARGETS:
                c = {PROCEDURES[0]: grid(s, y, cal, cuts, t, "bonferroni"), PROCEDURES[1]: grid(s, y, cal, cuts, t, "sequence"), PROCEDURES[2]: sgr(s, y, cal, t), PROCEDURES[4]: grid(s, y, cal, cuts, t, "observed")}
                D = {p: (test[s[test] >= v] if v is not None else test[:0]) for p, v in c.items()}; D[PROCEDURES[3]] = conformal(s, y, cal, test, t)
                for p, d in D.items():
                    acc.setdefault((name, t, p), []).append((len(d), float(y[d].sum()), len(test)))
    rows = []
    for (name, t, p), v in acc.items():
        v = np.array(v); used = v[:, 0] > 0; err = v[used, 1] / v[used, 0]
        rows.append({"reranker": rr, "reader": reader, "data": data, "k": int(k), "signal": name, "target": t, "procedure": p, "delivered": float((v[:, 0] / v[:, 2]).mean()), "empty": float(1 - used.mean()),
                     "error_pooled": float(v[:, 1].sum() / v[:, 0].sum()) if v[:, 0].sum() else float("nan"), "above_target": float(np.mean(err > t)) if used.any() else float("nan"), "error_mean": float(np.mean(np.where(used, v[:, 1] / np.maximum(v[:, 0], 1), 0.0)))})
    ROWS.mkdir(parents=True, exist_ok=True); json.dump(rows, open(ROWS / f"rows_{rr}_{reader}_{data}_k{k}.json", "w")); return f"{rr} {reader} {data} k{k}: {len(rows)} rows"


def star(c):
    return run(*c)


def table():
    d = pd.DataFrame([r for f in sorted(ROWS.glob("rows_*.json")) for r in json.load(open(f))]); key = ["reranker", "reader", "data", "k"]; n = d.groupby(key).ngroups
    print(f"{n} conditions; one cut (delivery); 100 splits; delta {DELTA}. 'keeps' = at most 0.05 of the splits above the target (for conformal selection: pooled error at most the target).\n")
    for name in ("confidence", "score + confidence"):
        for t in TARGETS:
            g = d[(d.signal == name) & (d.target == t)]; ours = g[g.procedure == PROCEDURES[0]].set_index(key)
            print(f"signal: {name}; target {t:.2f}")
            for p in PROCEDURES:
                x = g[g.procedure == p].set_index(key).loc[ours.index]; keeps = (x.error_pooled <= t) | x.error_pooled.isna() if p == PROCEDURES[3] else (x.above_target <= 0.05) | x.above_target.isna()
                more = (x.delivered > ours.delivered + 1e-12) & keeps
                print(f"  {p:38s} delivered: mean {x.delivered.mean():.3f} | " + " ".join(f"{c} {x.xs(c, level='data').delivered.mean():.3f}" for c in DATA) + f" | splits that deliver nothing {x['empty'].mean():.2f} | pooled error (mean of conditions) {x.error_pooled.mean():.3f}, mean over splits of the share of wrong among the delivered (0 when nothing is delivered) {x.error_mean.mean():.3f}, at most the target in {int((x.error_mean <= t).sum())} of {n}"
                      f" | splits above the target: mean {x.above_target.mean():.3f}, worst {x.above_target.max():.2f} | keeps its guarantee in {int(keeps.sum())} of {n}" + ("" if p == PROCEDURES[0] else f" | delivers more than the grid while keeping it in {int(more.sum())} of {n}"))
            print()


if __name__ == "__main__":
    if ARGS[0] == "run":
        print(run(*ARGS[1:5]))
    elif ARGS[0] == "all":
        with Pool(int(ARGS[1]) if len(ARGS) > 1 else 4) as pool:
            for h in pool.imap_unordered(star, P.every()):
                print(h, flush=True)
    else:
        table()
