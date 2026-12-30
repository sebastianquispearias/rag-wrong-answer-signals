"""Uncertainty analysis of the last-layer MC-Dropout re-ranker on the collections outside MS MARCO.

The candidates files written by ``p14_out_of_domain.py`` and by the scoring runs of the truncation study
hold, per passage, the deterministic score, the mean and the standard deviation of the 150 head-only
samples.  This script runs ``local/extras_after_replica.analyse`` on each of them, without the raw samples,
and writes one row per model, collection and seed.  Plan: ``p92_NOTA_2026-12-20.md``.

Usage: python p92_uncertainty_other_collections.py gate | run [workers] | report
``gate`` recomputes the 15 rows of ``~/replica_cohen/ood/out/ood_summary.csv`` and prints the largest
difference per column; ``run`` analyses every file not yet in ``out/p92_summary.csv``; ``report`` prints
the table by collection.
"""
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RC = Path.home() / "replica_cohen"
OUT = HERE / "out" / "p92_summary.csv"
FOLDERS = ("ood", "ood2", "ood3", "ood4", "ood5")
SEEN = ("trec-covid", "scifact", "nfcorpus", "fiqa", "dbpedia-entity")
WITH_SAMPLES = ("c2_n_variants", "c2_max_delta", "c2_min_delta", "c2_gains_p05")
"""Columns of the CVaR family that change when the six empirical variants, which need the raw samples, are left out."""

argv, sys.argv = sys.argv, [sys.argv[0]]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "local"))
import extras_after_replica as E  # noqa: E402
sys.argv = argv


def files():
    """Every candidates file with its model, folder, collection, seed and judgments file, smallest first."""
    rows = []
    for folder in FOLDERS:
        for sub, model in (("out", "BERT-L2"), ("out_l4", "BERT-L4")):
            for path in sorted((RC / folder / sub).glob("*_candidates.csv")):
                name, seed = re.match(r"(.+)_s(\d+)_candidates\.csv", path.name).groups()
                qrels = [p for p in (RC / folder / "pools" / name / "qrels.csv", RC / folder / "pools_text" / name / "qrels.csv") if p.exists()]
                if qrels:
                    rows.append({"model": model, "folder": folder, "collection": name, "seed": int(seed), "path": path, "qrels": qrels[0]})
                else:
                    print("no judgments file for", path, flush=True)
    return sorted(rows, key=lambda r: r["path"].stat().st_size)


def one(job):
    """Analyse one candidates file."""
    cand = pd.read_csv(job["path"], dtype={"query_id": str, "doc_name": str})
    qrels = E.load_qrels(job["qrels"])
    mapped = int(cand["rel"].max() == 1)
    if mapped:                                              # binary judgments stored as grade 1, see p92_NOTA_2
        cand["rel"] = cand["rel"] * 2; cand["correct"] = (cand["rel"] >= 2).astype(int)
        qrels = {q: {d: 2 * r for d, r in docs.items()} for q, docs in qrels.items()}
    head = {"model": job["model"], "folder": job["folder"], "collection": job["collection"], "seed": job["seed"], "binary_grade_mapped": mapped}
    try:
        res, _ = E.analyse(cand, qrels)
    except Exception as error:                              # noqa: BLE001
        print(f"FAILED {job['model']} {job['collection']} s{job['seed']}: {type(error).__name__}: {error}", flush=True)
        return None
    return {**head, **res}


def gate():
    ref = pd.read_csv(RC / "ood" / "out" / "ood_summary.csv")
    jobs = [j for j in files() if j["folder"] == "ood" and j["model"] == "BERT-L2"]
    new = pd.DataFrame([one(j) for j in jobs]).drop(columns=["model", "folder", "binary_grade_mapped"])
    m = ref.merge(new, on=["collection", "seed"], suffixes=("_ref", "_new"))
    print(f"{len(m)} of {len(ref)} reference rows matched")
    worst = 0.0
    for c in [c for c in new.columns if c not in ("collection", "seed")]:
        if c + "_ref" not in m:
            print(f"  {c}: not in the reference"); continue
        a, b = m[c + "_ref"], m[c + "_new"]
        if a.dtype == object or b.dtype == object:
            print(f"  {c}: identical text in {int((a.astype(str) == b.astype(str)).sum())} of {len(m)}"); continue
        d = float(np.nanmax(np.abs(a.to_numpy(float) - b.to_numpy(float))))
        if c in WITH_SAMPLES:
            print(f"  {c}: largest absolute difference {d:.3g} (six Gaussian variants here, twelve with the raw samples in the reference; not part of the check)")
            continue
        worst = max(worst, d)
        print(f"  {c}: largest absolute difference {d:.3g}")
    only_ref = [c for c in ref.columns if c not in new.columns]
    print("columns of the reference that need the raw samples and are not recomputed:", only_ref)
    print("GATE", "PASSED" if len(m) == len(ref) and worst < 1e-9 else "FAILED", f"(largest difference {worst:.3g})")


def run(workers):
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["model", "collection", "seed"])
    key = set(zip(done.model, done.collection, done.seed.astype(int)))
    jobs = [j for j in files() if (j["model"], j["collection"], j["seed"]) not in key]
    print(f"{len(key)} rows done, {len(jobs)} to do", flush=True)
    with Pool(workers) as pool:
        for res in pool.imap_unordered(one, jobs):
            if res is None:
                continue
            done = pd.concat([done, pd.DataFrame([res])], ignore_index=True)
            done.to_csv(OUT, index=False)
            print(f"{res['model']} {res['collection']} s{res['seed']}: {res['n_queries']} queries, R2 {res['r2_sigma_given_mu']:.4f}", flush=True)
    print("P92_DONE", flush=True)


def report():
    d = pd.read_csv(OUT)
    d = d[~((d.folder == "ood3") & d.collection.isin(["robust04", "trec-news"]))]      # counted once, with the version of ood5
    num = d.select_dtypes("number").columns.difference(["seed"])
    g = d.groupby(["model", "collection"])
    t = g[list(num)].mean(); t["seeds"] = g.size()
    for model, part in t.groupby(level=0):
        part = part.droplevel(0).sort_values("r2_sigma_given_mu")
        print(f"\n{model}: {len(part)} collections, {int(part.seeds.sum())} runs; * = analysed before this plan; + = binary judgments stored as grade 1, mapped")
        print(f"{'collection':34s} seeds queries  R2(sd|mean)  AUROC margin  ratio  ratio-margin  ERCE D     MC   D+T   MC+T  CVaR gains after Holm  nDCG@200 D   mean")
        for name, r in part.iterrows():
            print(f"{name + ('*' if name in SEEN else '') + ('+' if r.binary_grade_mapped else ''):34s} {int(r.seeds):5d} {int(r.n_queries):7d}  {r.r2_sigma_given_mu:11.4f}  {r.auroc_margin_top200:12.4f} {r.auroc_ratio_top200:6.4f}  {r.auroc_ratio_top200 - r.auroc_margin_top200:+12.4f}  "
                  f"{r.erce_det_top200:6.4f} {r.erce_mc_top200:6.4f} {r.det_T_top200:6.4f} {r.mc_T_top200:6.4f}  {r.c2_gains_holm05:21.2f}  {r.ndcg200_det:10.4f} {r.ndcg200_mu:6.4f}")
        r2 = part.r2_sigma_given_mu; diff = part.auroc_ratio_top200 - part.auroc_margin_top200
        print(f"R2: minimum {r2.min():.4f}, median {r2.median():.4f}, maximum {r2.max():.4f}; at least 0.95 in {int((r2 >= 0.95).sum())} of {len(part)}, at least 0.90 in {int((r2 >= 0.90).sum())}")
        print(f"ratio - margin below zero in {int((diff < 0).sum())} of {len(part)} collections; MC-Dropout ERCE above deterministic without temperature in {int((part.erce_mc_top200 > part.erce_det_top200).sum())}, "
              f"with temperature in {int((part.mc_T_top200 > part.det_T_top200).sum())}; collections with any CVaR gain after Holm {int((part.c2_gains_holm05 > 0).sum())}")


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "gate":
        gate()
    elif stage == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    else:
        report()
