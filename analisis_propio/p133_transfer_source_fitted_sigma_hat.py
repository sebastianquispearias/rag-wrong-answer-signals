"""Transfer between collections of ``p115`` with the predicted dispersion fitted on the source collections only.

Plan: ``p133_NOTA_2026-12-25.md``.  The stored features, the regression, the bootstrap and the labels are those
of ``p115``; this script rebuilds the two features of the predicted dispersion from the candidates files, once
as ``p98b`` does (inside each collection, to check the reconstruction) and once from intervals fitted on the
three source collections.

Usage: python p133_transfer_source_fitted_sigma_hat.py run <re-ranker> <reader> <depth> | all [workers] | table
"""
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p114_abstention_three_groups as A  # noqa: E402
import p114_features as F  # noqa: E402
import p97_sigma_predicted_from_mean as P97  # noqa: E402
from p2_sigma_information import auroc  # noqa: E402

H = Path.home() / "replica_cohen"; PUB = H / "b93" / "out_public"
DATA, BOOT, SEED, MARGIN, BINS = ("nq", "hotpotqa", "triviaqa", "popqa"), 2000, 115, 0.01, 50
FILES = {"public": ("rag_{rr}", "ce_sigma"), "evid": ("rag_evid_{rr}", "ce_sigma"), "evid_vacuity": ("rag_evid_{rr}", "vacuity"),
         "laplace": ("rag_laplace_{rr}", "sigma_bernoulli_tau1"), "laplace_unit": ("rag_laplace_{rr}", "sigma_unit_tau1")}
"""Source of dispersion: folder of its candidates file and the column read as the dispersion, as in ``p98c``."""


def passages(rr, data, src):
    """The eleven first passages of each question of the plan with the mean and the dispersion of one source, as in ``p98b``."""
    folder, column = FILES[src]
    cand = pd.read_csv(PUB / folder.format(rr=rr) / f"{data}_candidates.csv", dtype={"query_id": str, "doc_name": str})
    cand = cand.assign(ce_sigma=cand[column].to_numpy(float))
    plan = pd.read_csv(H / "ood2" / f"out_{rr}" / f"{data}_s1_candidates.csv", dtype={"query_id": str, "doc_name": str}); order, rows = {}, []
    for q, g in plan.groupby("query_id", sort=False):
        o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -g["ce_deterministic"].to_numpy(float))); order[q] = g["doc_name"].to_numpy()[o]
        rows += [(q, d) for d in order[q][:11]]
    cand = cand.merge(pd.DataFrame(rows, columns=["query_id", "doc_name"]), on=["query_id", "doc_name"]).reset_index(drop=True)
    return cand[["query_id", "doc_name", "ce_mu", "ce_sigma"]], order


def feature(cand, hat, order, qids, k):
    """The two features of ``p98b``: predicted dispersion of the first passage and its mean over the delivered ones."""
    look = pd.Series(hat, index=pd.MultiIndex.from_frame(cand[["query_id", "doc_name"]]))
    h = look.loc[[(q, d) for q in qids for d in order[q][:k + 1]]].to_numpy().reshape(len(qids), k + 1)
    return np.column_stack([h[:, 0], h[:, :k].mean(1)])


def curve(mu, sd, where):
    """Mean dispersion in fifty intervals of the mean score fitted on ``mu`` and ``sd``, read at ``where``."""
    edges = np.quantile(mu, np.linspace(0, 1, BINS + 1)); edges[0], edges[-1] = -np.inf, np.inf
    b = np.clip(np.searchsorted(edges, mu, side="right") - 1, 0, BINS - 1)
    total = np.bincount(b, weights=sd, minlength=BINS); count = np.bincount(b, minlength=BINS)
    means = np.where(count > 0, total / np.maximum(count, 1), sd.mean())
    return means[np.clip(np.searchsorted(edges, where, side="right") - 1, 0, BINS - 1)]


def run(rr, reader, k):
    k = int(k); Z = {d: F.load(rr, reader, d, k) for d in DATA}; sources = [s for s in Z[DATA[0]]["sources"] if all(s in Z[d]["sources"] for d in DATA)]
    old_file = HERE / "out" / f"p115_transfer_{rr}_{reader}_k{k}.txt"; printed = old_file.read_text() if old_file.exists() else ""
    out = [f"transfer between collections, {rr}, reader {reader}, first {k} passages: sigma over predicted sigma, with the predicted sigma of p115 (fitted inside each collection) and fitted on the three source collections only"]
    worst_feature, worst_printed, rows = 0.0, 0.0, []
    C = {(d, s): passages(rr, d, s) for d in DATA for s in sources}
    inside = {(d, s): feature(C[(d, s)][0], P97.sigma_hat(C[(d, s)][0], BINS), C[(d, s)][1], [str(q) for q in Z[d]["qid"]], k) for d in DATA for s in sources}
    for (d, s), f in inside.items():
        worst_feature = max(worst_feature, float(np.abs(f - Z[d][f"{s}/hat"]).max()))
    for test in DATA:
        others = [d for d in DATA if d != test]; zt = Z[test]; yt = zt["y"].astype(bool); rng = np.random.default_rng(SEED); idx = rng.integers(0, len(yt), (BOOT, len(yt)))
        yf = np.concatenate([Z[d]["y"] for d in others]).astype(float); n_fit = len(yf); yall = np.concatenate([yf, yt.astype(float)])
        out.append(f"== test collection {test}: {len(yt)} questions; fitted on {', '.join(others)} ==")
        block = printed.split(f"== test collection {test}:")[1].split("abstention:")[0] if printed else ""
        for src in sources:
            pool = pd.concat([C[(d, src)][0].assign(query_id=d + "/" + C[(d, src)][0]["query_id"]) for d in others], ignore_index=True)
            hat_pool = P97.sigma_hat(pool, BINS); start = np.cumsum([0] + [len(C[(d, src)][0]) for d in others])
            new_fit = [feature(C[(d, src)][0], hat_pool[start[i]:start[i + 1]], C[(d, src)][1], [str(q) for q in Z[d]["qid"]], k) for i, d in enumerate(others)]
            ct = C[(test, src)][0]; hat_test = curve(pool["ce_mu"].to_numpy(float), pool["ce_sigma"].to_numpy(float), ct["ce_mu"].to_numpy(float))
            new_test = feature(ct, hat_test, C[(test, src)][1], [str(q) for q in zt["qid"]], k)
            base = lambda z: np.column_stack([z["score"], z[f"{src}/mu"]])
            X = {"sigma": (np.vstack([np.column_stack([base(Z[d]), Z[d][f"{src}/sigma"]]) for d in others]), np.column_stack([base(zt), zt[f"{src}/sigma"]])),
                 "old": (np.vstack([np.column_stack([base(Z[d]), Z[d][f"{src}/hat"]]) for d in others]), np.column_stack([base(zt), zt[f"{src}/hat"]])),
                 "new": (np.vstack([np.column_stack([base(Z[d]), f]) for d, f in zip(others, new_fit)]), np.column_stack([base(zt), new_test]))}
            pred = {n: A.combination(np.vstack([a, b]), yall, np.arange(n_fit))[0][n_fit:] for n, (a, b) in X.items()}
            full = {n: auroc(s, yt) for n, s in pred.items()}; boot = {n: np.array([auroc(s[i], yt[i]) for i in idx]) for n, s in pred.items()}; cells = {}
            for n in ("old", "new"):
                d = boot["sigma"] - boot[n]; est = full["sigma"] - full[n]; lo, hi = np.percentile(d, [2.5, 97.5]); cells[n] = (est, lo, hi, P97.label(est, lo, hi, MARGIN))
            m = re.search(rf"\n  {re.escape(src)}: score \+ mean \+ sigma .*?\n\s+sigma over mean: .*? \| sigma over predicted sigma: (\S+) ", block)
            if m:
                worst_printed = max(worst_printed, abs(float(m[1]) - round(cells["old"][0], 4)))
            out.append(f"  {src:13s} AUROC sigma {full['sigma']:.4f} | predicted sigma of p115 {full['old']:.4f}, sigma over it {cells['old'][0]:+.4f} [{cells['old'][1]:+.4f}; {cells['old'][2]:+.4f}] {cells['old'][3]}"
                       f" | source-fitted {full['new']:.4f}, sigma over it {cells['new'][0]:+.4f} [{cells['new'][1]:+.4f}; {cells['new'][2]:+.4f}] {cells['new'][3]}")
            rows.append({"reranker": rr, "reader": reader, "k": k, "test": test, "source": src, "auroc_sigma": full["sigma"], "auroc_old": full["old"], "auroc_new": full["new"],
                         **{f"{n}_{c}": v for n in cells for c, v in zip(("delta", "lo", "hi", "reading"), cells[n])}})
    ok = worst_feature < 1e-9 and (worst_printed < 5e-5 if printed else True)
    out.append(f"GATE {'PASSED' if ok else 'FAILED'}: rebuilt in-collection feature against the stored one, largest absolute difference {worst_feature:.3g}; "
               f"difference with the predicted sigma of p115 against the committed report, largest {worst_printed:.3g}" + ("" if printed else " (no committed report of p115 for this condition)"))
    (HERE / "out" / f"p133_transfer_{rr}_{reader}_k{k}.txt").write_text("\n".join(out) + "\n"); json.dump(rows, open(HERE / "out" / f"p133_rows_{rr}_{reader}_k{k}.json", "w"))
    return out[-1]


def every():
    names = sorted({tuple(f.stem.split("_")[:2]) + (f.stem.split("_")[3][1:],) for f in F.STORE.glob("*.npz")})
    return [n for n in names if all(F.path(n[0], n[1], d, int(n[2])).exists() for d in DATA)]


def table():
    rows = pd.DataFrame([r for f in sorted((HERE / "out").glob("p133_rows_*.json")) for r in json.load(open(f))])
    gates = [f.read_text().strip().split("\n")[-1] for f in sorted((HERE / "out").glob("p133_transfer_*.txt"))]
    print(f"{len(gates)} conditions (re-ranker, reader, depth); gates passed {sum('GATE PASSED' in g for g in gates)}; {len(rows)} comparisons (condition by test collection by source)")
    print("Sigma over predicted sigma on the test collection: conditions 'higher' with the predicted sigma of p115 -> with the predicted sigma fitted on the source collections (median difference before -> after)\n")
    for rr, g in rows.groupby("reranker"):
        print(f"{rr}: {g[['reader', 'k']].drop_duplicates().shape[0]} conditions")
        for src, h in g.groupby("source", sort=False):
            cells = [f"{t} {int((x.old_reading == 'higher').sum())} -> {int((x.new_reading == 'higher').sum())} of {len(x)} ({x.old_delta.median():+.4f} -> {x.new_delta.median():+.4f})" for t in DATA for x in [h[h.test == t]]]
            print(f"  {src:13s} " + " | ".join(cells) + f" | lower after: {int((h.new_reading == 'lower').sum())}")
    big = rows.assign(change=(rows.new_delta - rows.old_delta).abs()).sort_values("change", ascending=False).head(12)
    print("\nlargest changes:"); print(big[["reranker", "reader", "k", "test", "source", "old_delta", "old_reading", "new_delta", "new_reading"]].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        print(run(*sys.argv[2:5]))
    elif sys.argv[1] == "all":
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 6) as pool:
            for n, g in zip(every(), pool.starmap(run, every())):
                print(n, g, flush=True)
    else:
        table()
