"""The unit Laplace dispersion against the Mahalanobis distance with the full covariance (plan: ``p151_NOTA_2026-12-27.md``).

Usage: python p151_full_mahalanobis.py run <re-ranker> <reader> <collection> <depth> | all [workers] | table
"""
import json
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import pandas as pd

import p137_laplace_against_cheap_geometry as P

ARGS, H, LAP, P135, A, auroc, label, holm, BOOT, MARGIN, SRC = P.ARGS, P.H, P.LAP, P.P135, P.A, P.auroc, P.label, P.holm, P.BOOT, P.MARGIN, P.SRC
ROWS = H / "p151"; MEASURES = ("full Mahalanobis distance", "class-conditional Mahalanobis distance (Lee et al.)")


@lru_cache(maxsize=None)
def training(rr):
    T = np.load(LAP / rr / "train_features.npy").astype("float64"); n, d = T.shape; m = T.mean(0); S = np.cov(T - m, rowvar=False, bias=True); ridge = 1e-8 * np.trace(S) / d
    lab = pd.read_csv(LAP / rr / "train_candidates.csv")["label"].to_numpy(); mu = [T[lab == c].mean(0) for c in (0, 1)]; W = sum((T[lab == c] - mu[c]).T @ (T[lab == c] - mu[c]) for c in (0, 1)) / n
    return m, np.linalg.inv(S + ridge * np.eye(d)), mu, np.linalg.inv(W + ridge * np.eye(d))


@lru_cache(maxsize=None)
def geometry(rr, data):
    Fm = np.load(LAP / rr / f"rag_{data}_features.npy").astype("float64"); m, Sinv, mu, Winv = training(rr); q = lambda X, M: np.maximum(((X @ M) * X).sum(1), 0)
    c = pd.read_csv(LAP / rr / f"rag_{data}_candidates.csv", dtype={"query_id": str, "doc_name": str}, usecols=["query_id", "doc_name"])
    c[MEASURES[0]] = np.sqrt(q(Fm - m, Sinv)); c[MEASURES[1]] = np.sqrt(np.minimum(q(Fm - mu[0], Winv), q(Fm - mu[1], Winv))); return c


def features(rr, data, qid, k):
    g = geometry(rr, data); plan = pd.read_csv(H / "ood2" / f"out_{rr}" / f"{data}_s1_candidates.csv", dtype={"query_id": str, "doc_name": str}, usecols=["query_id", "doc_name", "cand_rank_bm25", "ce_deterministic"])
    order = {q: x["doc_name"].to_numpy()[np.lexsort((x["cand_rank_bm25"].to_numpy(float), -x["ce_deterministic"].to_numpy(float)))] for q, x in plan.groupby("query_id", sort=False)}
    look = g.drop_duplicates(["query_id", "doc_name"]).set_index(["query_id", "doc_name"]); keys = [(q, d) for q in map(str, qid) for d in order[q][:k]]; out = {}
    for name in MEASURES:
        v = look[name].loc[keys].to_numpy().reshape(len(qid), k); out[name] = np.column_stack([v[:, 0], v.mean(1)])
    return out


def run(rr, reader, data, k):
    k = int(k); z = P135.load(rr, reader, data, k); y = z["y"].astype(float); yb = y.astype(bool); G = features(rr, data, z["qid"], k)
    b2 = np.column_stack([z["score"], z[f"{SRC}/mu"], z["stats"], z["more"]]); sd = z[f"{SRC}/sigma"]; fm, lee = G[MEASURES[0]], G[MEASURES[1]]
    M = {"B2": b2, "B2+sigma": np.column_stack([b2, sd]), "B2+maha": np.column_stack([b2, fm]), "B2+lee": np.column_stack([b2, lee]), "B2+maha+sigma": np.column_stack([b2, fm, sd])}
    Q = {n: P135.inside(lambda X, yy, fit: A.combination(X, yy, fit)[0], X, y, z["fold"]) for n, X in M.items()}
    comps = {"unit Laplace dispersion over B2": ("B2+sigma", "B2"), "full Mahalanobis distance over B2": ("B2+maha", "B2"), "class-conditional Mahalanobis distance over B2": ("B2+lee", "B2"),
             "unit Laplace dispersion over B2 + full Mahalanobis distance": ("B2+maha+sigma", "B2+maha"), "full Mahalanobis distance over B2 + unit Laplace dispersion": ("B2+maha+sigma", "B2+sigma")}
    idx = np.random.default_rng(98).integers(0, len(y), (BOOT, len(y))); rows = []
    for c, (a, b) in comps.items():
        dd = np.array([auroc(Q[a][i], yb[i]) - auroc(Q[b][i], yb[i]) for i in idx]); est = auroc(Q[a], yb) - auroc(Q[b], yb); lo, hi = np.percentile(dd, [2.5, 97.5])
        rows.append({"reranker": rr, "reader": reader, "data": data, "k": k, "comparison": c, "delta": float(est), "lo": float(lo), "hi": float(hi), "p": float(min(max(2 * min(np.mean(dd <= 0), np.mean(dd >= 0)), 1 / BOOT), 1.0))})
    ROWS.mkdir(parents=True, exist_ok=True); json.dump(rows, open(ROWS / f"rows_{rr}_{reader}_{data}_k{k}.json", "w")); return f"{rr} {reader} {data} k{k}: done"


def table():
    d = pd.DataFrame([r for f in sorted(ROWS.glob("rows_*.json")) for r in json.load(open(f))]); d["family"] = np.where(d.reader.isin(P135.FIRST), "first two readers", "later reader configurations")
    d["reading"] = [label(e, lo, hi, MARGIN) for e, lo, hi in zip(d.delta, d.lo, d.hi)]; print(f"{d.groupby(['reranker', 'reader', 'data', 'k']).ngroups} conditions; label exact match; B2 = the stronger control of p135; 'higher' after Holm at 0.05 inside the family, with the margin of {MARGIN}\n")
    for (rr, fam), g in d.groupby(["reranker", "family"], sort=True):
        print(f"{rr}, {fam}")
        for c in dict.fromkeys(d.comparison):
            x = g[g.comparison == c]; ok = (holm(x.p.to_numpy()) < 0.05) & (x.reading == "higher").to_numpy()
            print(f"  {c:62s} " + " | ".join(f"{t} {int(ok[(x.data == t).to_numpy()].sum())} of {int((x.data == t).sum())} (mean {x[x.data == t].delta.mean():+.4f})" for t in P135.DATA))
        print()


if __name__ == "__main__":
    if ARGS[0] == "run":
        print(run(*ARGS[1:5]))
    elif ARGS[0] == "all":
        with Pool(int(ARGS[1]) if len(ARGS) > 1 else 3) as pool:
            for h in pool.starmap(run, P135.every()):
                print(h, flush=True)
    else:
        table()
