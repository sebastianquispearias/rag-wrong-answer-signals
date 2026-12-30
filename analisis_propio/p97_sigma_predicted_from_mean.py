"""Control of the uncertainty predicted from the mean score (plan: ``p97_NOTA_2026-12-21.md``).

Every decision that uses the standard deviation of the sampled scores is repeated with a standard
deviation predicted from the mean score alone, fitted on other queries.  For every method, model, run and
collection scored by ``p93`` the script writes one row with three families of results: detection of
wrongly ordered pairs, CVaR re-ranking, and calibration of the pairwise probabilities.  The comparison of
the pair detection uses the margin of the mean, so that the three signals share the same scores.

Usage: python p97_sigma_predicted_from_mean.py run [workers] | check | report
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, ttest_rel

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "p97_summary.csv"
OUT_VARIANTS = HERE / "out" / "p97_cvar_variants.csv"
argv, sys.argv = sys.argv, [sys.argv[0]]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "local"))
import extras_after_replica as E  # noqa: E402
import p1_erce_holm as P1  # noqa: E402
import p2_sigma_information as P2  # noqa: E402
import p94_sources_of_uncertainty_analysis as P94  # noqa: E402
sys.argv = argv

FOLDS, BINS, BOOT = 5, (50, 200), 2000
MARGIN = {"auroc": 0.01, "ndcg": 0.01, "erce": 0.005}
"""Differences that the plan fixed as relevant in practice, before these results existed."""
KEYS = ["method", "model", "run", "collection"]


def sigma_hat(cand, n_bins):
    """Standard deviation predicted from the mean score, with intervals fitted on the other folds of queries."""
    qs = cand["query_id"].unique()
    fold_of = dict(zip(np.random.RandomState(42).permutation(qs), np.arange(len(qs)) % FOLDS))
    fold = cand["query_id"].map(fold_of).to_numpy()
    mu, sd = cand["ce_mu"].to_numpy(float), cand["ce_sigma"].to_numpy(float)
    hat = np.empty_like(sd)
    for f in range(FOLDS):
        fit = fold != f
        edges = np.quantile(mu[fit], np.linspace(0, 1, n_bins + 1)); edges[0], edges[-1] = -np.inf, np.inf
        b = np.clip(np.searchsorted(edges, mu, side="right") - 1, 0, n_bins - 1)
        total = np.bincount(b[fit], weights=sd[fit], minlength=n_bins); count = np.bincount(b[fit], minlength=n_bins)
        means = np.where(count > 0, total / np.maximum(count, 1), sd[fit].mean())
        hat[~fit] = means[b[~fit]]
    return hat


def interval(d, rng):
    """Mean of per-query differences with the percentile interval of a bootstrap of queries."""
    d = np.asarray(d, float)
    bs = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def label(est, lo, hi, margin):
    """Reading of a difference, as fixed in the note."""
    if np.isnan(est):
        return "not available"
    if lo > -margin and hi < margin:
        return "equivalent"
    if lo > 0 or hi < 0:
        if abs(est) < margin:
            return "difference smaller than the margin"
        return "higher" if est > 0 else "lower"
    return "no difference detected"


def pairs(cand, hats):
    """Per-query AUROC of detecting the pairs that the mean orders wrongly, for the margin and the ratios."""
    rows = []
    for q, g in cand.groupby("query_id", sort=False):
        rel = g["rel"].to_numpy() >= 2
        if rel.sum() == 0 or (~rel).sum() == 0:
            continue
        mu, sd = g["ce_mu"].to_numpy(float), g["ce_sigma"].to_numpy(float)
        pos = g.index.to_numpy()
        i, j = np.repeat(np.flatnonzero(rel), (~rel).sum()), np.tile(np.flatnonzero(~rel), rel.sum())
        correct = mu[i] > mu[j]
        if correct.sum() < P2.MIN_PER_CLASS or (~correct).sum() < P2.MIN_PER_CLASS:
            continue
        margin = np.abs(mu[i] - mu[j])
        row = {"query_id": q, "margin": P2.auroc(margin, correct), "sigma": P2.auroc(margin / np.sqrt(sd[i] ** 2 + sd[j] ** 2), correct)}
        for n, hat in hats.items():
            h = hat[pos]
            row[f"hat{n}"] = P2.auroc(margin / np.sqrt(h[i] ** 2 + h[j] ** 2), correct)
        rows.append(row)
    return pd.DataFrame(rows)


def risk(cand, qrels, hats, rng, head):
    """CVaR re-ranking with the sampled and with the predicted standard deviation, against ranking by the mean."""
    mu, sd = cand["ce_mu"].to_numpy(float), cand["ce_sigma"].to_numpy(float)
    res, long = {}, []
    for k in (10, 200):
        nd_mu = E.ndcg_at(cand, mu, qrels, k)
        res[f"ndcg{k}_det"] = float(E.ndcg_at(cand, cand["ce_deterministic"].to_numpy(float), qrels, k).mean())
        res[f"ndcg{k}_mu"] = float(nd_mu.mean())
        delta = {}
        for a in E.ALPHAS:
            kappa = norm.pdf(norm.ppf(a)) / (1 - a)
            for sign, name in ((1, "plus"), (-1, "minus")):
                real = E.ndcg_at(cand, mu + sign * kappa * sd, qrels, k) - nd_mu
                delta[("sigma", f"{name}_{a}")] = real.to_numpy()
                for n, hat in hats.items():
                    delta[(f"hat{n}", f"{name}_{a}")] = (E.ndcg_at(cand, mu + sign * kappa * hat, qrels, k) - nd_mu).to_numpy()
        variants = sorted({v for _, v in delta})
        for kind in ("sigma",) + tuple(f"hat{n}" for n in hats):
            d = np.stack([delta[(kind, v)] for v in variants])
            p = np.array([np.nan_to_num(ttest_rel(x, np.zeros_like(x)).pvalue, nan=1.0) for x in d]); h = P1.holm(p)
            res[f"cvar{k}_{kind}_gains"] = int(((h < 0.05) & (d.mean(1) > 0)).sum())
            res[f"cvar{k}_{kind}_losses"] = int(((h < 0.05) & (d.mean(1) < 0)).sum())
            res[f"cvar{k}_{kind}_best"] = float(d.mean(1).max())
            split_rng, held = np.random.RandomState(42), []
            for _ in range(20):
                perm = split_rng.permutation(d.shape[1]); fit, ev = perm[: len(perm) // 2], perm[len(perm) // 2:]
                held.append(d[d[:, fit].mean(1).argmax(), ev].mean())
            res[f"cvar{k}_{kind}_selected_heldout"] = float(np.mean(held))
        for n in hats:
            diff = np.stack([delta[("sigma", v)] - delta[(f"hat{n}", v)] for v in variants])
            p = np.array([np.nan_to_num(ttest_rel(x, np.zeros_like(x)).pvalue, nan=1.0) for x in diff]); h = P1.holm(p)
            res[f"cvar{k}_sigma_better_than_hat{n}"] = int(((h < 0.05) & (diff.mean(1) > 0)).sum())
            res[f"cvar{k}_sigma_worse_than_hat{n}"] = int(((h < 0.05) & (diff.mean(1) < 0)).sum())
            for v, x, hp in zip(variants, diff, h):
                est, lo, hi = interval(x, rng)
                long.append({**head, "k": k, "predictor": n, "variant": v, "sigma_vs_mu": float(delta[("sigma", v)].mean()),
                             "hat_vs_mu": float(delta[(f"hat{n}", v)].mean()), "sigma_minus_hat": est, "lo": lo, "hi": hi,
                             "holm_p": float(hp), "reading": label(est, lo, hi, MARGIN["ndcg"])})
    return res, long


def erce_of(indices, p, y):
    return P1.erce(p[indices], y[indices])[0]


def calibration(signals, y, q, tag, rng=None):
    """ERCE and Brier score of each pairwise probability, without and with a temperature fitted on half of the queries."""
    res = {f"pairs_{tag}": int(len(y)), f"queries_{tag}": int(len(np.unique(q)))}
    for name, (fn, x) in signals.items():
        p = fn(x)
        res[f"erce_{name}_{tag}"], res[f"brier_{name}_{tag}"] = P1.erce(p, y)[0], float(np.mean((p - y) ** 2))
    split_rng, qs = np.random.RandomState(P1.SEED), np.unique(q)
    acc = {name: {"erce": [], "brier": []} for name in signals}
    boot = {("sigma", "hat"): [], ("sigma", "det"): [], ("sigma", "mean"): []}
    for _ in range(P1.N_SPLITS):
        perm = split_rng.permutation(qs)
        fit = np.isin(q, perm[: len(qs) // 2]); ev = ~fit
        held = {}
        for name, (fn, x) in signals.items():
            held[name] = fn(x[ev], P1.fit_T(fn, x[fit], y[fit]))
            acc[name]["erce"].append(P1.erce(held[name], y[ev])[0]); acc[name]["brier"].append(float(np.mean((held[name] - y[ev]) ** 2)))
        if rng is not None:
            codes = np.unique(q[ev], return_inverse=True)[1]; order = np.argsort(codes, kind="stable")
            groups = np.split(order, np.cumsum(np.bincount(codes))[:-1])
            for _ in range(20):
                pick = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
                if y[ev][pick].min() == y[ev][pick].max():
                    continue
                e = {name: erce_of(pick, held[name], y[ev]) for name in signals}
                for a, b in boot:
                    boot[(a, b)].append(e[a] - e[b])
    for name in signals:
        res[f"erce_{name}_T_{tag}"], res[f"brier_{name}_T_{tag}"] = float(np.mean(acc[name]["erce"])), float(np.mean(acc[name]["brier"]))
    if rng is not None:
        for (a, b), v in boot.items():
            est = res[f"erce_{a}_T_{tag}"] - res[f"erce_{b}_T_{tag}"]
            lo, hi = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (np.nan, np.nan)
            res.update({f"erce_T_{a}_minus_{b}_{tag}": est, f"erce_T_{a}_minus_{b}_lo_{tag}": lo, f"erce_T_{a}_minus_{b}_hi_{tag}": hi,
                        f"erce_T_{a}_minus_{b}_reading_{tag}": label(est, lo, hi, MARGIN["erce"])})
    return res


def one(job):
    """All the comparisons for one file of scores."""
    head = {k: job[k] for k in KEYS}
    rng = np.random.default_rng(97)
    cand = pd.read_csv(job["path"], dtype={"query_id": str, "doc_name": str}).reset_index(drop=True)
    qrels = E.load_qrels(P94.QRELS[job["collection"]])
    if cand["rel"].max() == 1:                              # binary judgments stored as grade 1, see p92_NOTA_2
        cand["rel"] = cand["rel"] * 2; cand["correct"] = (cand["rel"] >= 2).astype(int)
        qrels = {q: {d: 2 * r for d, r in docs.items()} for q, docs in qrels.items()}
    s, mu, sd = (cand[c].to_numpy(float) for c in ("ce_deterministic", "ce_mu", "ce_sigma"))
    hats = {n: sigma_hat(cand, n) for n in BINS}
    res = {**head, "queries": int(cand["query_id"].nunique()), "passages": len(cand),
           "judged_passages": int(cand["judged_in_qrels"].sum()), "judged_nonrelevant": int(((cand["judged_in_qrels"] == 1) & (cand["rel"] < 2)).sum()),
           "variance_explained_20_halves": P2.redundancy(cand)}
    for n, hat in hats.items():
        r = sd - hat
        res[f"variance_explained_hat{n}"], res[f"r2_hat{n}"] = float(1 - r.var() / sd.var()), float(1 - np.mean(r ** 2) / sd.var())

    au = pairs(cand, hats)
    res["auroc_queries"] = len(au)
    for c in ("margin", "sigma", "hat50", "hat200"):
        res[f"auroc_{c}"] = float(au[c].mean()) if len(au) else np.nan
    for a, b in (("sigma", "margin"), ("hat50", "margin"), ("sigma", "hat50"), ("sigma", "hat200")):
        est, lo, hi = interval(au[a] - au[b], rng) if len(au) else (np.nan,) * 3
        res.update({f"auroc_{a}_minus_{b}": est, f"auroc_{a}_minus_{b}_lo": lo, f"auroc_{a}_minus_{b}_hi": hi,
                    f"auroc_{a}_minus_{b}_reading": label(est, lo, hi, MARGIN["auroc"])})

    r, long = risk(cand, qrels, hats, rng, head)
    res.update(r)

    eps = np.finfo(float).eps
    for tag, frame in (("top200", cand), ("judged", cand.assign(judged=cand["judged_in_qrels"]))):
        try:
            I, J, y, q, _ = P1.build_pairs(frame, tag == "judged")
        except ValueError:                                  # no query with both classes among the judged passages
            continue
        if len(np.unique(q)) < 10:
            continue
        signals = {"det": (P1.p_det, s[I] - s[J]), "mean": (P1.p_det, mu[I] - mu[J]),
                   "sigma": (P1.p_mc, (mu[I] - mu[J]) / np.maximum(np.sqrt(sd[I] ** 2 + sd[J] ** 2), eps)),
                   "hat": (P1.p_mc, (mu[I] - mu[J]) / np.maximum(np.sqrt(hats[50][I] ** 2 + hats[50][J] ** 2), eps))}
        res.update(calibration(signals, y, q, tag, rng if tag == "judged" else None))
    return res, long


def run(workers):
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=KEYS)
    long = pd.read_csv(OUT_VARIANTS) if OUT_VARIANTS.exists() else pd.DataFrame()
    key = set(zip(*(done[k] for k in KEYS)))
    todo = [j for j in P94.jobs() if j["method"] != "ens_mean" and tuple(j[k] for k in KEYS) not in key]
    print(f"{len(key)} rows done, {len(todo)} to do", flush=True)
    with Pool(workers) as pool:
        for res, variants in pool.imap_unordered(one, todo):
            done = pd.concat([done, pd.DataFrame([res])], ignore_index=True); done.to_csv(OUT, index=False)
            long = pd.concat([long, pd.DataFrame(variants)], ignore_index=True); long.to_csv(OUT_VARIANTS, index=False)
            print(f"{res['method']} {res['model']} {res['run']} {res['collection']}: AUROC sigma - predicted {res['auroc_sigma_minus_hat50']:+.4f}", flush=True)
    print("P97_DONE", flush=True)


def check():
    """Gates of the note: the quantities shared with ``p94`` and with the check of 21 December must agree."""
    a = pd.read_csv(OUT); b = pd.read_csv(HERE / "out" / "p94_summary.csv")
    if "run" not in b:
        b.insert(2, "run", "first")
    m = a.merge(b, on=KEYS, suffixes=("", "_p94"))
    print(f"{len(m)} of {len(a)} rows also in p94")
    worst = 0.0
    for mine, ref in (("auroc_sigma", "auroc_ratio_top200"), ("variance_explained_20_halves", "r2_sigma_given_mu"), ("ndcg200_det", "ndcg200_det"),
                      ("ndcg200_mu", "ndcg200_mu"), ("erce_det_top200", "erce_det_top200"), ("erce_sigma_top200", "erce_mc_top200"),
                      ("erce_det_T_top200", "det_T_top200"), ("erce_sigma_T_top200", "mc_T_top200")):
        diff = float(np.abs(m[mine] - m[ref + "_p94" if ref in a.columns else ref]).max()); worst = max(worst, diff)
        print(f"  {mine} against p94 {ref}: largest absolute difference {diff:.3g}")
    v = pd.read_csv(HERE / "out" / "VERIFICACION_AUROC_ARTICULO_B_2026-12-21.csv")
    mv = a[(a.model == "BERT-L2") & (a.run == "first")].merge(v, on=["method", "collection"])
    diff = float(np.abs(mv.auroc_margin - mv.auroc_mean_margin).max()); worst = max(worst, diff)
    print(f"{len(mv)} rows also in the check of 21 December\n  auroc_margin against auroc_mean_margin: largest absolute difference {diff:.3g}")
    print("GATE PASSED" if worst < 1e-9 else "GATE FAILED")


def counts(series):
    return "; ".join(f"{k} {v}" for k, v in series.value_counts().items())


def report():
    d = pd.read_csv(OUT)
    print("sigma: standard deviation of the sampled scores.  predicted: standard deviation predicted from the mean score with 50 intervals fitted on other queries.")
    print("Readings 'higher' and 'lower' refer to the first term of each difference.  Higher is better for AUROC and nDCG; lower is better for ERCE and Brier.")
    print(f"Margins: {MARGIN['auroc']} of AUROC, {MARGIN['ndcg']} of nDCG, {MARGIN['erce']} of ERCE.  Readings as fixed in p97_NOTA_2026-12-21.md.")
    for (model, run_, method), g in d.groupby(["model", "run", "method"], sort=True):
        print(f"\n{model}, run {run_}, {P94.NAMES[method]}: {len(g)} collections")
        print(f"  variance of sigma explained by the mean, out of fold: 50 intervals median {g.variance_explained_hat50.median():.3f} (from {g.variance_explained_hat50.min():.3f} to {g.variance_explained_hat50.max():.3f}); "
              f"200 intervals median {g.variance_explained_hat200.median():.3f}")
        print(f"  pairs, AUROC medians: margin of the mean {g.auroc_margin.median():.4f}, ratio with sigma {g.auroc_sigma.median():.4f}, ratio with predicted {g.auroc_hat50.median():.4f}")
        for a, b, text in (("sigma", "margin", "ratio with sigma - margin"), ("hat50", "margin", "ratio with predicted - margin"),
                           ("sigma", "hat50", "sigma - predicted (50)"), ("sigma", "hat200", "sigma - predicted (200)")):
            c = f"auroc_{a}_minus_{b}"
            print(f"    {text}: median {g[c].median():+.4f}, from {g[c].min():+.4f} to {g[c].max():+.4f}; {counts(g[c + '_reading'])}")
        for k in (10, 200):
            print(f"  risk, nDCG@{k}: collections where a CVaR variant beats the mean after Holm, with sigma {int((g[f'cvar{k}_sigma_gains'] > 0).sum())}, with predicted {int((g[f'cvar{k}_hat50_gains'] > 0).sum())}; "
                  f"where a variant with sigma beats the same variant with predicted {int((g[f'cvar{k}_sigma_better_than_hat50'] > 0).sum())}, loses to it {int((g[f'cvar{k}_sigma_worse_than_hat50'] > 0).sum())}; "
                  f"variant chosen on half of the queries, held-out gain over the mean: sigma median {g[f'cvar{k}_sigma_selected_heldout'].median():+.4f}, predicted median {g[f'cvar{k}_hat50_selected_heldout'].median():+.4f}")
        for tag, text in (("judged", "judged pairs only (main analysis)"), ("top200", "all pairs of the top 200")):
            if f"erce_det_T_{tag}" not in g:
                continue
            h = g[g[f"erce_det_T_{tag}"].notna()]
            if not len(h):
                continue
            print(f"  calibration, {text}: {len(h)} collections")
            for stat in ("erce", "brier"):
                print(f"    {stat} medians, without temperature: " + ", ".join(f"{n} {h[f'{stat}_{n}_{tag}'].median():.4f}" for n in ("det", "mean", "sigma", "hat"))
                      + "; with temperature: " + ", ".join(f"{n} {h[f'{stat}_{n}_T_{tag}'].median():.4f}" for n in ("det", "mean", "sigma", "hat")))
            if tag == "judged":
                for b in ("hat", "det", "mean"):
                    c = f"erce_T_sigma_minus_{b}_judged"
                    print(f"    ERCE with temperature, sigma - {b}: median {h[c].median():+.4f}, from {h[c].min():+.4f} to {h[c].max():+.4f}; {counts(h[f'erce_T_sigma_minus_{b}_reading_judged'])}")


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 3), "check": check, "report": report}[sys.argv[1]]()
