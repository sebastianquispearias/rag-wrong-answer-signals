"""Tests by family across collections and a bootstrap interval of the calibration estimate (plan: ``p102_NOTA_2026-12-22.md``).

For every run analysed by ``p97`` and ``p97b`` the script computes one p-value per collection for the
comparisons of order, risk and pair detection, and, for the first run of each model and method, a
bootstrap of queries in which every resample recomputes the mean held-out ERCE of twenty splits.  The
report applies the Holm correction across the collections of each method, model and run.

Usage: python p102_families_and_calibration_interval.py run [workers] | report
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, ttest_1samp

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "p102_summary.csv"
argv, sys.argv = sys.argv, [sys.argv[0]]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "local"))
import extras_after_replica as E  # noqa: E402
import p1_erce_holm as P1  # noqa: E402
import p97_sigma_predicted_from_mean as P97  # noqa: E402
import p97b_head_only_all_collections as P97B  # noqa: E402
sys.argv = argv
P94 = P97.P94
BOOT, WITH_INTERVAL = 200, ("first", "r2s1", "s1")
KEYS = ["source"] + P97.KEYS


def pvalue(d):
    d = np.asarray(d, float)
    return float(np.nan_to_num(ttest_1samp(d, 0).pvalue, nan=1.0)) if len(d) > 1 else 1.0


def split_mean(signals, y, q):
    """Mean over twenty query-level splits of the held-out ERCE with a temperature fitted on the other half."""
    rng, qs = np.random.RandomState(P1.SEED), np.unique(q); acc = {n: [] for n in signals}
    for _ in range(P1.N_SPLITS):
        perm = rng.permutation(qs); fit = np.isin(q, perm[: len(qs) // 2]); ev = ~fit
        for n, (fn, x) in signals.items():
            acc[n].append(P1.erce(fn(x[ev], P1.fit_T(fn, x[fit], y[fit])), y[ev])[0])
    return {n: float(np.mean(v)) for n, v in acc.items()}


def one(job):
    head = {k: job[k] for k in KEYS}
    if "qrels" in job:
        P94.QRELS[job["collection"]] = job["qrels"]
    cand = pd.read_csv(job["path"], dtype={"query_id": str, "doc_name": str}).reset_index(drop=True)
    qrels = E.load_qrels(P94.QRELS[job["collection"]])
    if cand["rel"].max() == 1:                              # binary judgments stored as grade 1, see p92_NOTA_2
        cand["rel"] = cand["rel"] * 2; cand["correct"] = (cand["rel"] >= 2).astype(int)
        qrels = {q: {d: 2 * r for d, r in docs.items()} for q, docs in qrels.items()}
    s, mu, sd = (cand[c].to_numpy(float) for c in ("ce_deterministic", "ce_mu", "ce_sigma"))
    hat = P97.sigma_hat(cand, 50)
    res = {**head, "queries": int(cand["query_id"].nunique())}
    nd_mu = E.ndcg_at(cand, mu, qrels, 10); d = (nd_mu - E.ndcg_at(cand, s, qrels, 10)).to_numpy()
    res.update({"order_delta": float(d.mean()), "order_p": pvalue(d)})
    ps, ds = [], []
    for a in E.ALPHAS:
        kappa = norm.pdf(norm.ppf(a)) / (1 - a)
        for sign in (1, -1):
            x = (E.ndcg_at(cand, mu + sign * kappa * sd, qrels, 10) - nd_mu).to_numpy(); ps.append(pvalue(x)); ds.append(float(x.mean()))
    h = P1.holm(np.array(ps)); i = int(np.argmin(h)); res.update({"risk_delta": ds[i], "risk_p": float(h[i])})
    au = P97.pairs(cand, {50: hat})
    if len(au):
        res.update({"pairs_sigma_margin_delta": float((au["sigma"] - au["margin"]).mean()), "pairs_sigma_margin_p": pvalue(au["sigma"] - au["margin"]),
                    "pairs_sigma_hat_delta": float((au["sigma"] - au["hat50"]).mean()), "pairs_sigma_hat_p": pvalue(au["sigma"] - au["hat50"])})
    if job["run"] not in WITH_INTERVAL:
        return res
    try:
        I, J, y, q, _ = P1.build_pairs(cand.assign(judged=cand["judged_in_qrels"]), True)
    except ValueError:
        return res
    qs, code = np.unique(q, return_inverse=True)
    if len(qs) < 10:
        return res
    eps = np.finfo(float).eps
    X = {"det": (P1.p_det, s[I] - s[J]), "mean": (P1.p_det, mu[I] - mu[J]),
         "sigma": (P1.p_mc, (mu[I] - mu[J]) / np.maximum(np.sqrt(sd[I] ** 2 + sd[J] ** 2), eps)),
         "hat": (P1.p_mc, (mu[I] - mu[J]) / np.maximum(np.sqrt(hat[I] ** 2 + hat[J] ** 2), eps))}
    full = split_mean(X, y, code)
    order = np.argsort(code, kind="stable"); groups = np.split(order, np.cumsum(np.bincount(code))[:-1])
    rng = np.random.default_rng(102); boot = {b: [] for b in ("hat", "det", "mean")}
    for _ in range(BOOT):
        pick = rng.integers(0, len(groups), len(groups)); idx = np.concatenate([groups[g] for g in pick])
        label = np.repeat(np.arange(len(pick)), [len(groups[g]) for g in pick])
        if y[idx].min() == y[idx].max():
            continue
        e = split_mean({n: (fn, x[idx]) for n, (fn, x) in X.items()}, y[idx], label)
        for b in boot:
            boot[b].append(e["sigma"] - e[b])
    res.update({"cal_queries": len(qs), "cal_pairs": int(len(y)), **{f"cal_erce_T_{n}": v for n, v in full.items()}})
    for b, v in boot.items():
        v = np.array(v); est = full["sigma"] - full[b]; lo, hi = np.percentile(v, 2.5), np.percentile(v, 97.5)
        res.update({f"cal_sigma_{b}_delta": est, f"cal_sigma_{b}_lo": float(lo), f"cal_sigma_{b}_hi": float(hi),
                    f"cal_sigma_{b}_p": float(max(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())), 1 / BOOT)),
                    f"cal_sigma_{b}_reading": P97.label(est, lo, hi, P97.MARGIN["erce"])})
    return res


def jobs():
    a = [{**j, "source": "p93"} for j in P94.jobs() if j["method"] != "ens_mean"]
    return sorted(a + [{**j, "source": "p92"} for j in P97B.jobs()], key=lambda j: j["path"].stat().st_size)


def run(workers):
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=KEYS)
    key = set(zip(*(done[k] for k in KEYS))); todo = [j for j in jobs() if tuple(j[k] for k in KEYS) not in key]
    print(f"{len(key)} rows done, {len(todo)} to do", flush=True)
    with Pool(workers) as pool:
        for res in pool.imap_unordered(one, todo):
            done = pd.concat([done, pd.DataFrame([res])], ignore_index=True); done.to_csv(OUT, index=False)
            print(f"{res['source']} {res['method']} {res['model']} {res['run']} {res['collection']}", flush=True)
    print("P102_DONE", flush=True)


def report():
    d = pd.read_csv(OUT)
    fam = (("order: nDCG@10, mean - deterministic", "order"), ("risk: nDCG@10, best CVaR variant - mean (Holm over six inside the collection)", "risk"),
           ("pairs: AUROC, ratio with sigma - margin of the mean", "pairs_sigma_margin"), ("pairs: AUROC, ratio with sigma - ratio with predicted sigma", "pairs_sigma_hat"),
           ("calibration: ERCE with temperature, sigma - predicted sigma (judged pairs)", "cal_sigma_hat"), ("calibration: ERCE with temperature, sigma - deterministic (judged pairs)", "cal_sigma_det"),
           ("calibration: ERCE with temperature, sigma - mean (judged pairs)", "cal_sigma_mean"))
    print("Holm correction across the collections of each method, model and run.  'positive' and 'negative' are the signs of the difference among the collections with adjusted p < 0.05.")
    print("Higher is better for nDCG and AUROC; lower is better for ERCE.")
    for (source, model, run_, method), g in d.groupby(["source", "model", "run", "method"], sort=True):
        print(f"\n{source}, {model}, run {run_}, {P94.NAMES[method]}: {len(g)} collections")
        for text, c in fam:
            if f"{c}_p" not in g or g[f"{c}_p"].notna().sum() == 0:
                continue
            x = g[g[f"{c}_p"].notna()]; h = P1.holm(x[f"{c}_p"].to_numpy()); dl = x[f"{c}_delta"].to_numpy(); sig = h < 0.05
            extra = ""
            if c.startswith("cal") and f"{c}_reading" in x:
                extra = "; interval reading: " + "; ".join(f"{k} {v}" for k, v in x[f"{c}_reading"].value_counts().items())
            print(f"  {text}: {len(x)} collections, median {np.median(dl):+.4f}; after Holm positive {int((sig & (dl > 0)).sum())}, negative {int((sig & (dl < 0)).sum())}"
                  + (" (" + ", ".join(f"{n} {v:+.4f}" for n, v in zip(x.collection[sig], dl[sig])) + ")" if 0 < sig.sum() <= 6 else "") + extra)


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 3), "report": report}[sys.argv[1]]()
