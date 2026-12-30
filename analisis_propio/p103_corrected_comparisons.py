"""Comparisons of order, risk, pair detection and calibration with the corrections of ``p103_NOTA_2026-12-22.md``.

For every run of ``p92`` and ``p93`` the script recomputes what ``p97``, ``p97b`` and ``p102`` computed, with
four changes: a passage is relevant from grade 1 (the strict reading, grade 2, is kept next to it), the
duplicated collections are dropped, pair detection is also measured on judged passages only, and the
bootstrap of the calibration keeps the copies of a query on one side of the split.

Usage: python p103_corrected_comparisons.py run [workers] | check | report
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "p103_summary.csv"
argv, sys.argv = sys.argv, [sys.argv[0]]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "local"))
import extras_after_replica as E  # noqa: E402
import p1_erce_holm as P1  # noqa: E402
import p102_families_and_calibration_interval as P102  # noqa: E402
import p97_sigma_predicted_from_mean as P97  # noqa: E402
sys.argv = argv
P94 = P97.P94
BOOT, MIN_NEGATIVES, WITH_INTERVAL = 200, 50, ("first", "r2s1", "s1")
KEYS = ["source", "method", "model", "run", "collection", "reading"]


def jobs():
    """The runs of ``p102`` without the two collections of ``ood3`` that repeat ``robust04-all`` and ``trec-news-all``."""
    return [j for j in P102.jobs() if not ("ood3" in Path(j["path"]).parts and j["collection"] in ("robust04", "trec-news"))]


def pair_block(frame, hat, tag):
    au = P97.pairs(frame, {50: hat}); res = {f"pairs_{tag}_queries": len(au)}
    if len(au) > 1:
        for a, b in (("sigma", "margin"), ("sigma", "hat50")):
            d = au[a] - au[b]; res.update({f"pairs_{tag}_{a}_{b}_delta": float(d.mean()), f"pairs_{tag}_{a}_{b}_p": P102.pvalue(d)})
        res.update({f"pairs_{tag}_auroc_margin": float(au["margin"].mean()), f"pairs_{tag}_auroc_sigma": float(au["sigma"].mean()), f"pairs_{tag}_auroc_hat": float(au["hat50"].mean())})
    return res


def one(job):
    if "qrels" in job:
        P94.QRELS[job["collection"]] = job["qrels"]
    raw = pd.read_csv(job["path"], dtype={"query_id": str, "doc_name": str}).reset_index(drop=True)
    qrels = E.load_qrels(P94.QRELS[job["collection"]])
    grades = set(raw.loc[raw["rel"] > 0, "rel"].unique()); judged0 = int(((raw["judged_in_qrels"] == 1) & (raw["rel"] == 0)).sum())
    s, mu, sd = (raw[c].to_numpy(float) for c in ("ce_deterministic", "ce_mu", "ce_sigma"))
    hat = P97.sigma_hat(raw, 50); rows = []
    base = {"queries": int(raw["query_id"].nunique()), "judged_grade0": judged0, "graded": int(len(grades) > 1)}
    nd_mu = E.ndcg_at(raw, mu, qrels, 10); d = (nd_mu - E.ndcg_at(raw, s, qrels, 10)).to_numpy()
    base.update({"order_delta": float(d.mean()), "order_p": P102.pvalue(d)})
    ps, ds = [], []
    for a in E.ALPHAS:
        kappa = norm.pdf(norm.ppf(a)) / (1 - a)
        for sign in (1, -1):
            x = (E.ndcg_at(raw, mu + sign * kappa * sd, qrels, 10) - nd_mu).to_numpy(); ps.append(P102.pvalue(x)); ds.append(float(x.mean()))
    h = P1.holm(np.array(ps)); i = int(np.argmax(ds)); base.update({"risk_delta": ds[i], "risk_p": float(h[i])})
    for reading, threshold in (("standard", 1), ("strict", 2)):
        if reading == "strict" and len(grades) < 2:
            continue                                        # binary judgments: the two readings coincide
        cand = raw.assign(rel=np.where(raw["rel"] >= threshold, 2, 0))
        res = {**{k: job[k] for k in KEYS[:-1]}, "reading": reading, **base, **pair_block(cand, hat, "top200")}
        judged = cand[cand["judged_in_qrels"] == 1]
        if judged0 >= MIN_NEGATIVES:
            res.update(pair_block(judged, hat, "judged"))
        if judged0 >= MIN_NEGATIVES and job["run"] in WITH_INTERVAL:
            res.update(calibration(cand, s, mu, sd, hat))
        rows.append(res)
    return rows


def calibration(cand, s, mu, sd, hat):
    """Held-out ERCE with temperature on judged pairs, with a bootstrap of queries that keeps the copies of a query together."""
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
    full = P102.split_mean(X, y, code)
    order = np.argsort(code, kind="stable"); groups = np.split(order, np.cumsum(np.bincount(code))[:-1])
    rng = np.random.default_rng(103); boot = {b: [] for b in ("hat", "det", "mean")}
    for _ in range(BOOT):
        pick = rng.integers(0, len(groups), len(groups)); idx = np.concatenate([groups[g] for g in pick])
        label = np.repeat(pick, [len(groups[g]) for g in pick])            # the label of the query: its copies stay together
        if y[idx].min() == y[idx].max() or len(np.unique(pick)) < 4:
            continue
        e = P102.split_mean({n: (fn, x[idx]) for n, (fn, x) in X.items()}, y[idx], label)
        for b in boot:
            boot[b].append(e["sigma"] - e[b])
    res = {"cal_queries": len(qs), "cal_pairs": int(len(y)), **{f"cal_erce_T_{n}": v for n, v in full.items()}}
    for b, v in boot.items():
        v = np.array(v); est = full["sigma"] - full[b]; lo, hi = np.percentile(v, 2.5), np.percentile(v, 97.5); se = float(v.std(ddof=1))
        res.update({f"cal_sigma_{b}_delta": est, f"cal_sigma_{b}_lo": float(lo), f"cal_sigma_{b}_hi": float(hi), f"cal_sigma_{b}_se": se,
                    f"cal_sigma_{b}_p": float(2 * norm.sf(abs(est) / se)) if se > 0 else 1.0, f"cal_sigma_{b}_reading": P97.label(est, lo, hi, P97.MARGIN["erce"])})
    return res


def run(workers):
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=KEYS)
    key = set(zip(*(done[k] for k in KEYS[:-1]))); todo = [j for j in jobs() if tuple(j[k] for k in KEYS[:-1]) not in key]
    print(f"{len(key)} runs done, {len(todo)} to do", flush=True)
    with Pool(workers) as pool:
        for rows in pool.imap_unordered(one, todo):
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_csv(OUT, index=False)
            print(f"{rows[0]['source']} {rows[0]['method']} {rows[0]['model']} {rows[0]['run']} {rows[0]['collection']}: {len(rows)} readings", flush=True)
    print("P103_DONE", flush=True)


def check():
    """Gate of the note: with binary judgments the pair detection on the top 200 equals ``p97`` and ``p97b``."""
    d = pd.read_csv(OUT); d = d[(d.reading == "standard") & (d.graded == 0)]; worst = 0.0
    for source, name in (("p93", "p97_summary.csv"), ("p92", "p97b_summary.csv")):
        m = d[d.source == source].merge(pd.read_csv(HERE / "out" / name), on=P97.KEYS)
        for mine, ref in (("pairs_top200_auroc_margin", "auroc_margin"), ("pairs_top200_auroc_sigma", "auroc_sigma"), ("pairs_top200_auroc_hat", "auroc_hat50")):
            diff = float(np.abs(m[mine] - m[ref]).max()); worst = max(worst, diff)
            print(f"{source}: {len(m)} runs with binary judgments, {mine} against {name} {ref}: largest absolute difference {diff:.3g}")
    print("GATE PASSED" if worst < 1e-9 else "GATE FAILED")


def report():
    d = pd.read_csv(OUT)
    fam = (("order: nDCG@10, mean - deterministic", "order"), ("risk: nDCG@10, CVaR variant with the largest gain - mean", "risk"),
           ("pairs, top 200: ratio with sigma - margin of the mean", "pairs_top200_sigma_margin"), ("pairs, top 200: ratio with sigma - ratio with predicted sigma", "pairs_top200_sigma_hat50"),
           ("pairs, judged only: ratio with sigma - margin of the mean", "pairs_judged_sigma_margin"), ("pairs, judged only: ratio with sigma - ratio with predicted sigma", "pairs_judged_sigma_hat50"),
           ("calibration, judged only: ERCE with temperature, sigma - predicted sigma", "cal_sigma_hat"), ("calibration, judged only: ERCE with temperature, sigma - deterministic", "cal_sigma_det"),
           ("calibration, judged only: ERCE with temperature, sigma - mean", "cal_sigma_mean"))
    print("Relevant = grade 1 or more (standard) or grade 2 or more (strict, only the collections with both grades).  Judged only: collections with at least 50 judged passages of grade 0.")
    print("Holm correction across the collections of each method, model, run and reading.  Higher is better for nDCG and AUROC; lower is better for ERCE.")
    for (source, model, run_, method, reading), g in d.groupby(["source", "model", "run", "method", "reading"], sort=True):
        print(f"\n{source}, {model}, run {run_}, {P94.NAMES[method]}, {reading} reading: {len(g)} collections")
        for text, c in fam:
            if f"{c}_p" not in g or g[f"{c}_p"].notna().sum() == 0 or (reading == "strict" and c in ("order", "risk")):
                continue
            x = g[g[f"{c}_p"].notna()]; h = P1.holm(x[f"{c}_p"].to_numpy()); dl = x[f"{c}_delta"].to_numpy(); sig = h < 0.05
            extra = "; interval reading: " + "; ".join(f"{k} {v}" for k, v in x[f"{c}_reading"].value_counts().items()) if c.startswith("cal") else ""
            print(f"  {text}: {len(x)} collections, median {np.median(dl):+.4f}, from {dl.min():+.4f} to {dl.max():+.4f}; after Holm positive {int((sig & (dl > 0)).sum())}, negative {int((sig & (dl < 0)).sum())}"
                  + (" (" + ", ".join(f"{n} {v:+.4f}" for n, v in zip(x.collection[sig], dl[sig])) + ")" if 0 < sig.sum() <= 7 else "") + extra)


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 3), "check": check, "report": report}[sys.argv[1]]()
