"""The two cuts of the whole decision chosen with a Clopper-Pearson bound over a fixed family (plan: ``p134_NOTA_2026-12-25.md``).

Usage: python p134_certified_cuts.py run <re-ranker> <reader> <collection> <depth> | all [workers] | check | table
"""
import contextlib
import io
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
sys.path.insert(0, str(HERE))
import p114_abstention_three_groups as A  # noqa: E402
import p114_features as F  # noqa: E402

SPLITS, SEED, TARGETS, DELTA, LOSS = 100, 134, (0.30, 0.20), 0.05, 0.05
SKIPS, SHARES, SIZES, RULES = np.arange(0, 10) / 10, np.arange(1, 21) / 20, (None, 100, 300, 1000), ("certified", "observed")
POLICIES = ("reference: confidence", "reference: score + confidence", "score filter, then confidence", "score filter, then score + confidence",
            "random filter, then confidence", "random filter, then score + confidence")
DATA = ("nq", "hotpotqa", "triviaqa", "popqa")
NAME, ROWS = "p134_certified_cuts", "p134_rows"
LOAD = F.load
"""Prefixes of the output files, and the loader of a condition: ``score`` holds the features known before generation and ``conf`` the reader confidence, or a matrix of reader signals that is then fitted on the fitting group.  ``p134b`` and ``p140`` change them."""


def passes(wrong, n, target, level):
    """Per candidate: delivers something and its error is certified (Clopper-Pearson upper bound) or observed (``level`` None) at most the target."""
    with np.errstate(invalid="ignore", divide="ignore"):
        if level is None:
            return (n > 0) & (wrong <= target * n)
        bound = np.where(wrong >= n, 1.0, beta.ppf(1 - level, wrong + 1, np.maximum(n - wrong, 1)))
    return (n > 0) & (bound <= target)


def counts(first, sig, y, idx, cuts1, cuts2):
    """Delivered and wrong among ``idx`` for every pair (first cut, delivery cut); ``first`` below its cut means the reader is called."""
    n, w = np.zeros((len(cuts1), len(cuts2))), np.zeros((len(cuts1), len(cuts2)))
    for i, c in enumerate(cuts1):
        sent = idx[first[idx] < c]; d = sig[sent][:, None] >= cuts2[None, :]; n[i] = d.sum(0); w[i] = (d & (y[sent][:, None] > 0)).sum(0)
    return n, w


def choose(n, w, target, level):
    """Index of the chosen pair, or None: the largest skipped share whose correct answers reach 95 % of the most that passes."""
    ok = passes(w, n, target, level); good = np.where(ok, n - w, -1.0)
    if not ok.any():
        return None
    top = good.max(); rows = np.flatnonzero((good >= (1 - LOSS) * top).any(1)); i = rows.max(); j = int(np.argmax(np.where(good[i] >= (1 - LOSS) * top, good[i], -1.0)))
    return int(i), j


def measure(first, sig, y, test, cut1, cut2):
    sent = test[first[test] < cut1]; d = sent[sig[sent] >= cut2]
    return 1 - len(sent) / len(test), float((1 - y[d]).sum()) / len(test), float(y[d].sum()), len(d)


def run(rr, reader, data, k):
    z = LOAD(rr, reader, data, int(k)); y = z["y"].astype(float); R = z["conf"]; S = z["score"]; n = len(y); a, b = int(0.4 * n), int(0.7 * n)
    rng = np.random.default_rng(SEED); acc = {}; inf = np.array([np.inf])
    for _ in range(SPLITS):
        perm = rng.permutation(n); fit, cal_all, test = perm[:a], perm[a:b], perm[b:]; r = rng.random(n)
        risk = A.combination(S, y, fit)[0]; combo = -A.combination(np.column_stack([S, R]), y, fit)[0]; conf = R if R.ndim == 1 else -A.combination(R, y, fit)[0]
        cuts1 = np.array([np.inf] + [np.quantile(risk[fit], 1 - s) for s in SKIPS[1:]]); rcuts = np.array([np.inf] + list(1 - SKIPS[1:]))
        cuts2 = {"conf": np.quantile(conf[fit], 1 - SHARES), "combo": np.quantile(combo[fit], 1 - SHARES)}; sig = {"conf": conf, "combo": combo}
        for size in SIZES:
            if size is not None and len(cal_all) < size:
                continue
            cal = cal_all if size is None else cal_all[:size]
            N = {("ref", s): counts(risk, sig[s], y, cal, inf, cuts2[s]) for s in sig}; N.update({("filter", s): counts(risk, sig[s], y, cal, cuts1, cuts2[s]) for s in sig})
            N.update({("random", s): counts(r, sig[s], y, cal, rcuts, cuts2[s]) for s in sig})
            for rule in RULES:
                for t in TARGETS:
                    res = {}; lev = (lambda m: None) if rule == "observed" else (lambda m: DELTA / m)
                    for name, s in zip(POLICIES[:2], ("conf", "combo")):
                        c = choose(*N[("ref", s)], t, lev(len(SHARES))); res[name] = measure(risk, sig[s], y, test, np.inf, cuts2[s][c[1]]) if c else (0.0, 0.0, 0.0, 0)
                    for name, rname, s in zip(POLICIES[2:4], POLICIES[4:], ("conf", "combo")):
                        c = choose(*N[("filter", s)], t, lev(len(SKIPS) * len(SHARES))); res[name] = measure(risk, sig[s], y, test, cuts1[c[0]], cuts2[s][c[1]]) if c else (0.0, 0.0, 0.0, 0)
                        i = c[0] if c else 0; nr, wr = N[("random", s)]; cr = choose(nr[i:i + 1], wr[i:i + 1], t, lev(len(SKIPS) * len(SHARES)))
                        res[rname] = measure(r, sig[s], y, test, rcuts[i], cuts2[s][cr[1]]) if cr else (1 - len(test[r[test] < rcuts[i]]) / len(test), 0.0, 0.0, 0)
                    for name, v in res.items():
                        acc.setdefault((rule, t, size or 0, name), []).append(v)
    rows = []
    head = f"{data}, {rr}, first {k} passages, reader {reader}: {n} questions, wrong {y.mean():.4f}; {SPLITS} splits (fit {a}, cuts {b - a}, measurement {n - b}); delta {DELTA}; family of {len(SKIPS)} by {len(SHARES)} pairs"
    out = [head]
    for (rule, t, size, name), v in acc.items():
        v = np.array(v); used = v[:, 3] > 0; err = v[used, 2] / v[used, 3] if used.any() else np.array([np.nan])
        rows.append({"reranker": rr, "reader": reader, "data": data, "k": int(k), "rule": rule, "target": t, "labels": size, "policy": name, "calls_avoided": float(v[:, 0].mean()), "correct": float(v[:, 1].mean()),
                     "empty": float(1 - used.mean()), "error_mean": float(np.nanmean(err)), "error_pooled": float(v[:, 2].sum() / v[:, 3].sum()) if v[:, 3].sum() else float("nan"),
                     "above_target": float(np.mean(err > t)) if used.any() else float("nan"), "delivered": float(v[:, 3].mean() / (n - b))})
    for rule in RULES:
        for t in TARGETS:
            for size in sorted({r["labels"] for r in rows}):
                out.append(f"== {rule} rule, target {t:.2f}, labels for the cuts: {size or f'all the group ({b - a})'} ==")
                for r in rows:
                    if (r["rule"], r["target"], r["labels"]) == (rule, t, size):
                        out.append(f"  {r['policy']:40s} calls avoided {r['calls_avoided']:.4f} | correct per question {r['correct']:.4f} | delivered {r['delivered']:.4f} | splits that deliver nothing {r['empty']:.2f}"
                                   f" | error among the delivered: mean {r['error_mean']:.4f}, pooled {r['error_pooled']:.4f} | splits above the target, of those that deliver {r['above_target']:.2f}")
    (HERE / "out" / f"{NAME}_{rr}_{reader}_{data}_k{k}.txt").write_text("\n".join(out) + "\n"); json.dump(rows, open(HERE / "out" / f"{ROWS}_{rr}_{reader}_{data}_k{k}.json", "w"))
    return head


def every():
    return sorted(tuple(f.stem.split("_")[:3]) + (f.stem.split("_")[3][1:],) for f in F.STORE.glob("*.npz"))


def check_one(c):
    import p128_whole_decision_stronger_references as P128
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        P128.main(*c)
    ref = HERE / "out" / f"p128_stronger_references_{c[0]}_{c[1]}_{c[2]}_k{c[3]}.txt"
    return c, ref.exists() and buf.getvalue() == ref.read_text()


def check(workers):
    with Pool(workers) as pool:
        res = pool.map(check_one, every())
    bad = [c for c, ok in res if not ok]
    print(f"p128 run again on {len(res)} conditions: output identical to the committed file in {len(res) - len(bad)}" + (f"; different: {bad}" if bad else "")); print("GATE PASSED" if not bad else "GATE FAILED")


def table():
    import pandas as pd
    d = pd.DataFrame([r for f in sorted((HERE / "out").glob(f"{ROWS}_*.json")) for r in json.load(open(f))]); key = ["reranker", "reader", "data", "k"]
    print(f"{d[key].drop_duplicates().shape[0]} conditions.  useful = against the reference 'score + confidence' of the same rule: calls avoided >= 0.10, correct >= 0.93 of it, delivers in at least half of the splits.")
    for rule in RULES:
        for t in TARGETS:
            for size in sorted(d["labels"].unique()):
                g = d[(d.rule == rule) & (d.target == t) & (d["labels"] == size)]; p = g.pivot_table(index=key, columns="policy", values=["calls_avoided", "correct", "empty", "error_pooled", "above_target"], dropna=False).dropna(how="all")
                if len(p) == 0:
                    continue
                ref = POLICIES[1]; ref_ok = p[("empty", ref)] <= 0.5
                print(f"\n== {rule} rule, target {t:.2f}, labels {size or 'all the calibration group'}: {len(p)} conditions; reference 'score + confidence' delivers in at least half of the splits in {int(ref_ok.sum())} ==")
                for name in POLICIES:
                    over = int((p[("error_pooled", name)] > t).sum()); line = (f"  {name:40s} calls avoided median {p[('calls_avoided', name)].median():.3f} | correct median {p[('correct', name)].median():.3f} | empty splits median {p[('empty', name)].median():.2f}"
                                                                               f" | pooled error above the target in {over} | splits above the target median {p[('above_target', name)].median():.2f}")
                    if name in POLICIES[2:4]:
                        rnd = POLICIES[4] if name == POLICIES[2] else POLICIES[5]
                        useful = (p[("calls_avoided", name)] >= 0.10) & (p[("correct", name)] >= 0.93 * p[("correct", ref)]) & (p[("empty", name)] <= 0.5) & ref_ok
                        apart = (p[("calls_avoided", name)] >= 0.10) & (p[("empty", name)] <= 0.5) & ~ref_ok
                        line += f" | useful {int(useful.sum())} of {len(p)}; delivers with 10 % avoided where the reference does not {int(apart.sum())}; more than 0.02 above its random filter {int((p[('correct', name)] - p[('correct', rnd)] > 0.02).sum())}"
                        line += " | useful by collection: " + ", ".join(f"{c} {int(useful[useful.index.get_level_values('data') == c].sum())}" for c in DATA)
                    print(line)


if __name__ == "__main__":
    if ARGS[0] == "run":
        print(run(*ARGS[1:5]))
    elif ARGS[0] == "all":
        with Pool(int(ARGS[1]) if len(ARGS) > 1 else 6) as pool:
            for h in pool.starmap(run, every()):
                print(h, flush=True)
    elif ARGS[0] == "check":
        check(int(ARGS[1]) if len(ARGS) > 1 else 6)
    else:
        table()
