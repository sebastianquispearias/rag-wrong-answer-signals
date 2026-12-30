"""Calibration of every source of uncertainty against the score as published and against the score with a temperature.

Plan: ``p111_NOTA_2026-12-24.md``.  For each run of ``p103`` and ``p107`` that has the calibration block the
script computes the held-out ERCE of the deterministic score, of the mean, of the dispersion and of the
dispersion predicted from the mean with temperature 1, on the pairs and the query-level halves used by
``p103.calibration``, and a bootstrap of queries for the differences.  The values with temperature are read
from the two committed summaries, so that the comparison already reported is not recomputed.

Usage: python p111_calibration_before_and_after_temperature.py run [workers] | check | report
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "p111_summary.csv"
argv, sys.argv = sys.argv, [sys.argv[0]]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "local"))
import p107_public_sources as P107  # noqa: E402
sys.argv = argv
P103, P1, P97, E = P107.P103, P107.P1, P107.P97, P107.E
KEYS = ["analysis", "source", "method", "model", "run", "collection", "reading"]
ARBITRARY_SCALE = ("laplace-bernoulli", "laplace-unit", "evidential-vacuity")


def jobs():
    a = [{**j, "analysis": "p103"} for j in P103.jobs() if j["run"] in P103.WITH_INTERVAL]
    b = [{**j, "analysis": "p107", "source": "public", "run": "first"} for j in P107.jobs()]
    return sorted(a + b, key=lambda j: j["path"].stat().st_size)


def raw_split_mean(X, y, q):
    """Mean over the twenty halves of ``p102.split_mean`` of the held-out ERCE with temperature 1."""
    rng, qs = np.random.RandomState(P1.SEED), np.unique(q); acc = {n: [] for n in X}
    for _ in range(P1.N_SPLITS):
        perm = rng.permutation(qs); ev = ~np.isin(q, perm[: len(qs) // 2])
        for n, (fn, x) in X.items():
            acc[n].append(P1.erce(fn(x[ev]), y[ev])[0])
    return {n: float(np.mean(v)) for n, v in acc.items()}


def published(cand, s, mu, sd, hat):
    """The block of ``p103.calibration`` with every temperature equal to 1."""
    try:
        I, J, y, q, _ = P1.build_pairs(cand.assign(judged=cand["judged_in_qrels"]), True)
    except ValueError:
        return {}
    qs, code = np.unique(q, return_inverse=True)
    if len(qs) < 10:
        return {}
    eps = np.finfo(float).eps
    X = {"det": (P1.p_det, s[I] - s[J]), "mean": (P1.p_det, mu[I] - mu[J]),
         "sigma": (P1.p_mc, (mu[I] - mu[J]) / np.maximum(np.sqrt(sd[I] ** 2 + sd[J] ** 2), eps)),
         "hat": (P1.p_mc, (mu[I] - mu[J]) / np.maximum(np.sqrt(hat[I] ** 2 + hat[J] ** 2), eps))}
    full = raw_split_mean(X, y, code)
    order = np.argsort(code, kind="stable"); groups = np.split(order, np.cumsum(np.bincount(code))[:-1])
    rng = np.random.default_rng(103); pairs = (("sigma", "det"), ("sigma", "mean"), ("sigma", "hat"), ("hat", "det")); boot = {p: [] for p in pairs}
    for _ in range(P103.BOOT):
        pick = rng.integers(0, len(groups), len(groups)); idx = np.concatenate([groups[g] for g in pick])
        label = np.repeat(pick, [len(groups[g]) for g in pick])
        if y[idx].min() == y[idx].max() or len(np.unique(pick)) < 4:
            continue
        e = raw_split_mean({n: (fn, x[idx]) for n, (fn, x) in X.items()}, y[idx], label)
        for a, b in pairs:
            boot[(a, b)].append(e[a] - e[b])
    res = {"cal_queries": len(qs), "cal_pairs": int(len(y)), **{f"raw_erce_{n}": v for n, v in full.items()}}
    for (a, b), v in boot.items():
        est = full[a] - full[b]; lo, hi = np.percentile(v, 2.5), np.percentile(v, 97.5)
        res.update({f"raw_{a}_{b}_delta": est, f"raw_{a}_{b}_lo": float(lo), f"raw_{a}_{b}_hi": float(hi), f"raw_{a}_{b}_reading": P97.label(est, lo, hi, P97.MARGIN["erce"])})
    return res


def one(job):
    if "qrels" in job:
        P97.P94.QRELS[job["collection"]] = job["qrels"]
    raw = pd.read_csv(job["path"], dtype={"query_id": str, "doc_name": str}).reset_index(drop=True)
    if job["analysis"] == "p107":
        raw["ce_sigma"] = raw[job["column"]].to_numpy(float)
    grades = set(raw.loc[raw["rel"] > 0, "rel"].unique()); judged0 = int(((raw["judged_in_qrels"] == 1) & (raw["rel"] == 0)).sum())
    if judged0 < P103.MIN_NEGATIVES:
        return [{**{k: job[k] for k in KEYS[:-1]}, "reading": "none"}]
    s, mu, sd = (raw[c].to_numpy(float) for c in ("ce_deterministic", "ce_mu", "ce_sigma")); hat = P97.sigma_hat(raw, 50); rows = []
    dl = job["analysis"] == "p107" and job["collection"].startswith("trecdl")
    for reading, threshold in ((("standard", 2),) if dl else (("standard", 1), ("strict", 2))):
        if reading == "strict" and len(grades) < 2:
            continue
        cand = raw.assign(rel=np.where(raw["rel"] >= threshold, 2, 0))
        rows.append({**{k: job[k] for k in KEYS[:-1]}, "reading": reading, **published(cand, s, mu, sd, hat)})
    return rows


def run(workers):
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=KEYS)
    key = set(zip(*(done[k] for k in KEYS[:-1]))); todo = [j for j in jobs() if tuple(j[k] for k in KEYS[:-1]) not in key]
    print(f"{len(key)} runs done, {len(todo)} to do", flush=True)
    with Pool(workers) as pool:
        for rows in pool.imap_unordered(one, todo):
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_csv(OUT, index=False)
            print(f"{rows[0]['analysis']} {rows[0]['method']} {rows[0]['model']} {rows[0]['run']} {rows[0]['collection']}: {len(rows)} readings", flush=True)
    print("P111_DONE", flush=True)


def merged():
    """The rows of this analysis next to the values with temperature of the two committed summaries."""
    d = pd.read_csv(OUT); d = d[d.reading != "none"]
    a = pd.read_csv(HERE / "out" / "p103_summary.csv").assign(analysis="p103")
    b = pd.read_csv(HERE / "out" / "p107_summary.csv").assign(analysis="p107", source="public", run="first")
    cols = KEYS + ["cal_queries", "cal_pairs", "cal_erce_T_det", "cal_erce_T_sigma", "cal_erce_T_hat", "cal_sigma_det_delta", "cal_sigma_det_lo", "cal_sigma_det_hi", "cal_sigma_det_reading"]
    t = pd.concat([a[cols], b[cols]]).rename(columns={"cal_queries": "T_queries", "cal_pairs": "T_pairs"})
    return d.merge(t, on=KEYS, how="left")


def check():
    m = merged(); m = m[m.cal_pairs.notna() | m.T_pairs.notna()]
    bad = m[(m.cal_pairs != m.T_pairs) | (m.cal_queries != m.T_queries)]
    print(f"{len(m)} rows with a calibration block in either file; pairs or queries differ in {len(bad)}")
    if len(bad):
        print(bad[KEYS + ["cal_pairs", "T_pairs", "cal_queries", "T_queries"]].to_string(index=False))
    print("GATE PASSED" if len(bad) == 0 and len(m) > 0 else "GATE FAILED")


def report():
    m = merged(); m = m[m.cal_pairs.notna()]
    print("ERCE on judged pairs, held-out halves.  'published' = temperature 1 on both sides; 'temperature' = one temperature per side fitted on the other half (p103, p107).")
    print("Difference = ERCE(sigma) - ERCE(deterministic); lower is better, so 'lower' favours sigma.  Margin 0.005; labels of p97.\n")
    count = lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items())
    for (analysis, source, model, method, run_, reading), g in m.groupby(["analysis", "source", "model", "method", "run", "reading"], sort=True):
        note = "  [arbitrary scale of sigma: outside the reading]" if method in ARBITRARY_SCALE else ""
        print(f"{analysis} {source}, {model}, {method}, run {run_}, {reading} reading: {len(g)} collections{note}")
        print(f"  published:   median ERCE deterministic {g.raw_erce_det.median():.4f}, sigma {g.raw_erce_sigma.median():.4f}, predicted sigma {g.raw_erce_hat.median():.4f}; sigma - deterministic median {g.raw_sigma_det_delta.median():+.4f}, from {g.raw_sigma_det_delta.min():+.4f} to {g.raw_sigma_det_delta.max():+.4f}; {count(g.raw_sigma_det_reading)}")
        print(f"               predicted sigma - deterministic median {g.raw_hat_det_delta.median():+.4f}; {count(g.raw_hat_det_reading)}   |   sigma - predicted sigma median {g.raw_sigma_hat_delta.median():+.4f}; {count(g.raw_sigma_hat_reading)}")
        print(f"  temperature: median ERCE deterministic {g.cal_erce_T_det.median():.4f}, sigma {g.cal_erce_T_sigma.median():.4f}, predicted sigma {g.cal_erce_T_hat.median():.4f}; sigma - deterministic median {g.cal_sigma_det_delta.median():+.4f}, from {g.cal_sigma_det_delta.min():+.4f} to {g.cal_sigma_det_delta.max():+.4f}; {count(g.cal_sigma_det_reading)}")
        for _, r in g.sort_values("collection").iterrows():
            print(f"    {r.collection:24s} published {r.raw_sigma_det_delta:+.4f} [{r.raw_sigma_det_lo:+.4f}; {r.raw_sigma_det_hi:+.4f}] {r.raw_sigma_det_reading:35s} temperature {r.cal_sigma_det_delta:+.4f} [{r.cal_sigma_det_lo:+.4f}; {r.cal_sigma_det_hi:+.4f}] {r.cal_sigma_det_reading}")
        print()


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 2), "check": check, "report": report}[sys.argv[1]]()
