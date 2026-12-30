"""The last-layer Laplace dispersion against cheap distances in the representation (plan: ``p137_NOTA_2026-12-26.md``).

Usage: python p137_laplace_against_cheap_geometry.py run <re-ranker> <reader> <collection> <depth> | all [workers] | table
"""
import json
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
sys.path.insert(0, str(HERE))
import p114_abstention_three_groups as A  # noqa: E402
import p135_sigma_against_stronger_cheap_control as P135  # noqa: E402
from p1_erce_holm import holm  # noqa: E402
from p2_sigma_information import auroc  # noqa: E402
from p97_sigma_predicted_from_mean import label  # noqa: E402

H = Path.home() / "replica_cohen"; LAP = H / "b93" / "laplace"; ROWS = H / "p137"
MEASURES = ("norm", "distance to the training mean", "diagonal Mahalanobis distance", "diagonal Laplace")
BOOT, MARGIN, SRC = 2000, 0.01, "laplace_unit"


@lru_cache(maxsize=None)
def training(rr):
    """Mean, standard deviation and sums of squares of the training inputs, and the inverse of X'X + I."""
    T = np.load(LAP / rr / "train_features.npy").astype("float64"); X = np.column_stack([T, np.ones(len(T))])
    return T.mean(0), T.std(0) + 1e-9, (X ** 2).sum(0) + 1.0, np.linalg.inv(X.T @ X + np.eye(X.shape[1]))


@lru_cache(maxsize=None)
def geometry(rr, data):
    """Per passage of the collection: the four cheap measures, the full Laplace dispersion recomputed and the stored one."""
    Fm = np.load(LAP / rr / f"rag_{data}_features.npy").astype("float64"); m, s, d2, Hinv = training(rr); X = np.column_stack([Fm, np.ones(len(Fm))])
    c = pd.read_csv(LAP / rr / f"rag_{data}_candidates.csv", dtype={"query_id": str, "doc_name": str}, usecols=["query_id", "doc_name"])
    c["norm"] = np.linalg.norm(Fm, axis=1); c[MEASURES[1]] = np.linalg.norm(Fm - m, axis=1); c[MEASURES[2]] = np.sqrt((((Fm - m) / s) ** 2).sum(1))
    c[MEASURES[3]] = np.sqrt((X ** 2 / d2).sum(1)); c["full"] = np.sqrt(np.maximum(((X @ Hinv) * X).sum(1), 0))
    st = pd.read_csv(H / "b93" / "out_public" / f"rag_laplace_{rr}" / f"{data}_candidates.csv", dtype={"query_id": str, "doc_name": str}, usecols=["query_id", "doc_name", "sigma_unit_tau1"])
    return c.merge(st, on=["query_id", "doc_name"], how="left")


def features(rr, data, qid, k):
    g = geometry(rr, data); plan = pd.read_csv(H / "ood2" / f"out_{rr}" / f"{data}_s1_candidates.csv", dtype={"query_id": str, "doc_name": str}, usecols=["query_id", "doc_name", "cand_rank_bm25", "ce_deterministic"])
    order = {q: x["doc_name"].to_numpy()[np.lexsort((x["cand_rank_bm25"].to_numpy(float), -x["ce_deterministic"].to_numpy(float)))] for q, x in plan.groupby("query_id", sort=False)}
    look = g.set_index(["query_id", "doc_name"]); keys = [(q, d) for q in map(str, qid) for d in order[q][:k]]; out = {}
    for name in MEASURES + ("full",):
        v = look[name].loc[keys].to_numpy().reshape(len(qid), k); out[name] = np.column_stack([v[:, 0], v.mean(1)])
    return out


def run(rr, reader, data, k):
    k = int(k); z = P135.load(rr, reader, data, k); y = z["y"].astype(float); yb = y.astype(bool); G = features(rr, data, z["qid"], k); g = geometry(rr, data)
    ok = g["sigma_unit_tau1"].notna(); rho = float(spearmanr(g.loc[ok, "full"], g.loc[ok, "sigma_unit_tau1"]).statistic)
    rel = float(np.median(np.abs(g.loc[ok, "full"] - g.loc[ok, "sigma_unit_tau1"]) / g.loc[ok, "sigma_unit_tau1"]))
    b1 = np.column_stack([z["score"], z[f"{SRC}/mu"], z["stats"]]); b2 = np.column_stack([b1, z["more"]]); sd = z[f"{SRC}/sigma"]; allg = np.column_stack([G[m] for m in MEASURES])
    M = {"B1": b1, "B1+sigma": np.column_stack([b1, sd]), "B1+all": np.column_stack([b1, allg]), "B1+all+sigma": np.column_stack([b1, allg, sd]),
         "B2": b2, "B2+all": np.column_stack([b2, allg]), "B2+all+sigma": np.column_stack([b2, allg, sd]), **{f"B1+{m}": np.column_stack([b1, G[m]]) for m in MEASURES}}
    P = {n: P135.inside(lambda X, yy, fit: A.combination(X, yy, fit)[0], X, y, z["fold"]) for n, X in M.items()}
    comps = {"sigma over B1": ("B1+sigma", "B1"), **{f"{m} over B1": (f"B1+{m}", "B1") for m in MEASURES}, "the four cheap measures over B1": ("B1+all", "B1"),
             "sigma over B1 + the four cheap measures": ("B1+all+sigma", "B1+all"), "the four cheap measures over B2": ("B2+all", "B2"), "sigma over B2 + the four cheap measures": ("B2+all+sigma", "B2+all")}
    idx = np.random.default_rng(98).integers(0, len(y), (BOOT, len(y))); rows = []
    for c, (a, b) in comps.items():
        dd = np.array([auroc(P[a][i], yb[i]) - auroc(P[b][i], yb[i]) for i in idx]); est = auroc(P[a], yb) - auroc(P[b], yb); lo, hi = np.percentile(dd, [2.5, 97.5])
        rows.append({"reranker": rr, "reader": reader, "data": data, "k": k, "comparison": c, "auroc_with": float(auroc(P[a], yb)), "auroc_without": float(auroc(P[b], yb)), "delta": float(est), "lo": float(lo), "hi": float(hi),
                     "p": float(min(max(2 * min(np.mean(dd <= 0), np.mean(dd >= 0)), 1 / BOOT), 1.0)), "spearman_full_stored": rho, "median_relative_difference": rel})
    ROWS.mkdir(parents=True, exist_ok=True); json.dump(rows, open(ROWS / f"rows_{rr}_{reader}_{data}_k{k}.json", "w")); return f"{rr} {reader} {data} k{k}: Spearman of the recomputed with the stored dispersion {rho:.5f}, median relative difference {rel:.4f}"


def table():
    d = pd.DataFrame([r for f in sorted(ROWS.glob("rows_*.json")) for r in json.load(open(f))]); key = ["reranker", "reader", "data", "k"]
    ref = P135.frame(); ref = ref[(ref.source == SRC) & (ref.comparison == "sigma over score + mean + statistics (p127)")][key + ["delta"]].rename(columns={"delta": "p135"})
    m = d[d.comparison == "sigma over B1"].merge(ref, on=key); worst = float(np.abs(m.delta - m.p135).max()) if len(m) else float("nan")
    g1 = d.spearman_full_stored.min() >= 0.999 and d.median_relative_difference.max() <= 0.05; g2 = len(m) > 0 and worst < 1e-9
    print(f"{d[key].drop_duplicates().shape[0]} conditions; recomputed against stored dispersion: lowest Spearman {d.spearman_full_stored.min():.5f}, largest median relative difference {d.median_relative_difference.max():.4f}; 'sigma over B1' against p135 on {len(m)} conditions, largest difference {worst:.3g}")
    print("GATE PASSED" if g1 and g2 else "GATE FAILED")
    if not (g1 and g2):
        return
    d["family"] = np.where(d.reader.isin(P135.FIRST), "first two readers", "later reader configurations"); d["reading"] = [label(e, lo, hi, MARGIN) for e, lo, hi in zip(d.delta, d.lo, d.hi)]
    print("\nLaplace with unit weights.  B1 = score + mean + six statistics; B2 = the stronger control of p135.  Per collection: conditions 'higher' after Holm at 0.05 inside the family, of the conditions, and mean gain in AUROC.\n")
    for (rr, fam), g in d.groupby(["reranker", "family"], sort=True):
        print(f"{rr}, {fam}: {g[['reader', 'data', 'k']].drop_duplicates().shape[0]} conditions")
        for c in dict.fromkeys(d.comparison):
            x = g[g.comparison == c]; ok = (holm(x.p.to_numpy()) < 0.05) & (x.reading == "higher").to_numpy()
            print(f"  {c:46s} " + " | ".join(f"{t} {int(ok[(x.data == t).to_numpy()].sum())} of {int((x.data == t).sum())} (mean {x[x.data == t].delta.mean():+.4f})" for t in P135.DATA))
        print()
    d.to_csv(HERE / "out" / "p137_summary.csv", index=False)


if __name__ == "__main__":
    if ARGS[0] == "run":
        print(run(*ARGS[1:5]))
    elif ARGS[0] == "all":
        with Pool(int(ARGS[1]) if len(ARGS) > 1 else 4) as pool:
            for h in pool.starmap(run, P135.every()):
                print(h, flush=True)
    else:
        table()
