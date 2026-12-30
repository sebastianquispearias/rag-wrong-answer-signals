"""Analysis of the scores of ``p93_sources_of_uncertainty.py`` (plan: ``p93_NOTA_2026-12-20.md``).

For every method, model and collection the script calls ``local/extras_after_replica.analyse``, unchanged and
without the raw samples, as ``p92_uncertainty_other_collections.py`` does, and writes one row.  For the ensemble
two rows are written: one with the first member as the deterministic reference and one with the mean of the
members.  ``check`` compares the head-only rows with the rows of ``p92`` for the same collections and seed.

Usage: python p94_sources_of_uncertainty_analysis.py run [workers] | check | report
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
B93 = Path.home() / "replica_cohen" / "b93" / "out"
OUT = HERE / "out" / "p94_summary.csv"
NAMES = {"head": "head-only MC-Dropout (Cohen et al.)", "full_B": "whole-network dropout, model trained with Concrete Dropout",
         "full_D": "whole-network dropout, deterministic model", "ens": "deep ensemble of five", "ens_mean": "deep ensemble of five, reference = mean"}

argv, sys.argv = sys.argv, [sys.argv[0]]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "local"))
import extras_after_replica as E  # noqa: E402
import p92_uncertainty_other_collections as P92  # noqa: E402
sys.argv = argv
QRELS = {j["collection"]: j["qrels"] for j in P92.files()}


def jobs():
    rows = []
    for folder in sorted(p for p in B93.iterdir() if p.is_dir()):
        method, key = folder.name.rsplit("_", 1)
        key, _, tag = key.partition("-")
        for path in sorted(folder.glob("*_candidates.csv")):
            name = path.name[:-len("_candidates.csv")]
            if name not in QRELS:
                continue
            rows.append({"method": method, "model": {"l2": "BERT-L2", "l4": "BERT-L4", "l8": "BERT-L8", "base": "BERT-base"}[key], "collection": name, "run": tag or "first", "path": path})
            if method == "ens":
                rows.append({**rows[-1], "method": "ens_mean"})
    return sorted(rows, key=lambda r: r["path"].stat().st_size)


def one(job):
    cand = pd.read_csv(job["path"], dtype={"query_id": str, "doc_name": str})
    qrels = E.load_qrels(QRELS[job["collection"]])
    mapped = int(cand["rel"].max() == 1)
    if mapped:                                              # binary judgments stored as grade 1, see p92_NOTA_2
        cand["rel"] = cand["rel"] * 2; cand["correct"] = (cand["rel"] >= 2).astype(int)
        qrels = {q: {d: 2 * r for d, r in docs.items()} for q, docs in qrels.items()}
    if job["method"] == "ens_mean":
        cand["ce_deterministic"] = cand["ce_mu"]
    try:
        res, _ = E.analyse(cand, qrels)
    except Exception as error:                              # noqa: BLE001
        print(f"FAILED {job['method']} {job['model']} {job['collection']}: {type(error).__name__}: {error}", flush=True)
        return None
    return {"method": job["method"], "model": job["model"], "run": job["run"], "collection": job["collection"], "binary_grade_mapped": mapped,
            "sigma_median": float(cand["ce_sigma"].median()), **res}


def run(workers):
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["method", "model", "run", "collection"])
    if "run" not in done:
        done.insert(2, "run", "first")
    key = set(zip(done.method, done.model, done.run, done.collection))
    todo = [j for j in jobs() if (j["method"], j["model"], j["run"], j["collection"]) not in key]
    print(f"{len(key)} rows done, {len(todo)} to do", flush=True)
    with Pool(workers) as pool:
        for res in pool.imap_unordered(one, todo):
            if res is None:
                continue
            done = pd.concat([done, pd.DataFrame([res])], ignore_index=True); done.to_csv(OUT, index=False)
            print(f"{res['method']} {res['model']} {res['collection']}: R2 {res['r2_sigma_given_mu']:.4f}", flush=True)
    print("P94_DONE", flush=True)


def check():
    a = pd.read_csv(OUT); a = a[(a.method == "head")]
    b = pd.read_csv(HERE / "out" / "p92_summary.csv"); b = b[b.seed == 1]
    m = a.merge(b, on=["model", "collection"], suffixes=("_p94", "_p92"))
    print(f"{len(m)} head-only rows also in p92 (seed 1)")
    for c in ("r2_sigma_given_mu", "auroc_margin_top200", "auroc_ratio_top200", "erce_det_top200", "erce_mc_top200", "ndcg200_det", "ndcg200_mu"):
        print(f"  {c}: largest absolute difference {float(np.abs(m[c + '_p94'] - m[c + '_p92']).max()):.3g}")


def report():
    d = pd.read_csv(OUT)
    cost = pd.DataFrame([json.loads(l) for l in open(B93 / "cost.jsonl")]); cost["per1000"] = 1000 * cost.seconds / cost.pairs
    for (model, method), g in d.groupby(["model", "method"], sort=True):
        g = g.sort_values("r2_sigma_given_mu"); diff = g.auroc_ratio_top200 - g.auroc_margin_top200; r2 = g.r2_sigma_given_mu
        key = {"BERT-L2": "l2", "BERT-L4": "l4", "BERT-L8": "l8", "BERT-base": "base"}[model]
        c = cost[cost.method == f"{method.replace('_mean', '')}_{key}"].per1000; cd = cost[cost.method == f"deterministic_{key}"].per1000
        print(f"\n{model}, {NAMES[method]}: {len(g)} collections")
        print(f"  R2 of the standard deviation given the mean: minimum {r2.min():.3f}, median {r2.median():.3f}, maximum {r2.max():.3f}")
        print(f"  AUROC ratio - margin: median {diff.median():+.4f}, below zero in {int((diff < 0).sum())} of {len(g)}; exceptions: " +
              ", ".join(f"{n} {v:+.4f}" for n, v in zip(g.collection[diff >= 0], diff[diff >= 0])))
        print(f"  nDCG@200 mean - deterministic: median {(g.ndcg200_mu - g.ndcg200_det).median():+.4f}, minimum {(g.ndcg200_mu - g.ndcg200_det).min():+.4f}, maximum {(g.ndcg200_mu - g.ndcg200_det).max():+.4f}; "
              f"p < 0.05 in {int((g.c1_p_mu_vs_det < 0.05).sum())}")
        print(f"  CVaR re-ranking: collections with a gain after Holm {int((g.c2_gains_holm05 > 0).sum())}; largest gain of any variant {g.c2_max_delta.max():+.4f}")
        print(f"  ERCE without temperature above the deterministic one in {int((g.erce_mc_top200 > g.erce_det_top200).sum())} of {len(g)}; with temperature in {int((g.mc_T_top200 > g.det_T_top200).sum())}"
              f" (medians {g.erce_det_top200.median():.4f} and {g.erce_mc_top200.median():.4f}; with temperature {g.det_T_top200.median():.4f} and {g.mc_T_top200.median():.4f})")
        if len(c):
            print(f"  cost: median {c.median():.2f} s per 1000 pairs" + (f"; deterministic pass {cd.median():.3f}" if len(cd) else ""))
        print("  " + " | ".join(f"{n} {v:.3f}" for n, v in zip(g.collection, r2)))


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 3), "check": check, "report": report}[sys.argv[1]]()
