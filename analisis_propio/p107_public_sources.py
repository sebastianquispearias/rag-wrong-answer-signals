"""The comparisons of ``p103`` for the sources computed on the public re-rankers (plan: ``p107_NOTA_2026-12-23.md``).

Reads the candidates files under ``~/replica_cohen/b93/out_public/`` (dropout left active, evidential head,
last-layer Laplace) and writes one row per source, model, collection and reading of relevance.

Usage: python p107_public_sources.py run [workers] | report
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "p107_summary.csv"
argv, sys.argv = sys.argv, [sys.argv[0]]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "local"))
import extras_after_replica as E  # noqa: E402
import p1_erce_holm as P1  # noqa: E402
import p102_families_and_calibration_interval as P102  # noqa: E402
import p103_corrected_comparisons as P103  # noqa: E402
import p97_sigma_predicted_from_mean as P97  # noqa: E402
sys.argv = argv
RC = Path.home() / "replica_cohen"; PUB = RC / "b93" / "out_public"
SOURCES = {"full_minilm6": ("dropout", "MiniLM-L6", "ce_sigma"), "full_bgem3": ("dropout", "bge-reranker-v2-m3", "ce_sigma"),
           "evid_minilm6": ("evidential", "MiniLM-L6 (evidential head)", "ce_sigma"), "evid_minilm6#vacuity": ("evidential-vacuity", "MiniLM-L6 (evidential head)", "vacuity"),
           "laplace_minilm6": ("laplace-bernoulli", "MiniLM-L6", "sigma_bernoulli_tau1"), "laplace_minilm6#unit": ("laplace-unit", "MiniLM-L6", "sigma_unit_tau1"),
           "laplace_bgem3": ("laplace-bernoulli", "bge-reranker-v2-m3", "sigma_bernoulli_tau1"), "laplace_bgem3#unit": ("laplace-unit", "bge-reranker-v2-m3", "sigma_unit_tau1"),
           "llm_qwen7b": ("prompt-variation", "Qwen2.5-7B-Instruct (pointwise)", "ce_sigma")}
"""Folder (with an optional variant after #): method, model and the column used as σ."""
KEYS = ["method", "model", "collection", "reading"]
QRELS = {**{j["collection"]: j["qrels"] for j in P97.P94.P92.files()},
         **{f"trecdl{y}": RC / "bc-rag-app" / "results" / "ecir" / f"trecdl{y}" / "bm25_pool" / f"dl{y}_qrels.csv" for y in (19, 20)}}


def jobs():
    rows = []
    for key, (method, model, column) in SOURCES.items():
        for path in sorted((PUB / key.split("#")[0]).glob("*_candidates.csv")):
            name = path.name[:-len("_candidates.csv")]
            if name in QRELS:
                rows.append({"method": method, "model": model, "collection": name, "path": path, "column": column})
    return sorted(rows, key=lambda r: r["path"].stat().st_size)


def tuned_cvar(raw, mu, sd, qrels):
    """Held-out gain in nDCG@10 of mu + c*sd over mu, with the sign and the constant chosen on the other half of the queries."""
    nd_mu = E.ndcg_at(raw, mu, qrels, 10).to_numpy(); m = (np.percentile(mu, 75) - np.percentile(mu, 25)) / max(np.median(sd), 1e-12)
    grid = [s * m * 10 ** k for s in (1, -1) for k in np.arange(-2, 2.01, 0.5)]
    D = np.stack([E.ndcg_at(raw, mu + c * sd, qrels, 10).to_numpy() - nd_mu for c in grid]); rng = np.random.RandomState(42); held = []
    for _ in range(20):
        perm = rng.permutation(D.shape[1]); fit, ev = perm[: len(perm) // 2], perm[len(perm) // 2:]
        held.append(D[D[:, fit].mean(1).argmax(), ev].mean())
    return float(np.mean(held)), float(D.mean(1).max())


def one(job):
    raw = pd.read_csv(job["path"], dtype={"query_id": str, "doc_name": str}).reset_index(drop=True)
    raw["ce_sigma"] = raw[job["column"]].to_numpy(float); qrels = E.load_qrels(QRELS[job["collection"]])
    dl = job["collection"].startswith("trecdl"); grades = set(raw.loc[raw["rel"] > 0, "rel"].unique())
    judged0 = int(((raw["judged_in_qrels"] == 1) & (raw["rel"] == 0)).sum())
    s, mu, sd = (raw[c].to_numpy(float) for c in ("ce_deterministic", "ce_mu", "ce_sigma")); hat = P97.sigma_hat(raw, 50); r = sd - hat
    base = {"queries": int(raw["query_id"].nunique()), "judged_grade0": judged0, "variance_explained_hat50": float(1 - r.var() / sd.var()),
            "ndcg10_det": float(E.ndcg_at(raw, s, qrels, 10).mean()), "ndcg10_mu": float(E.ndcg_at(raw, mu, qrels, 10).mean())}
    d = (E.ndcg_at(raw, mu, qrels, 10) - E.ndcg_at(raw, s, qrels, 10)).to_numpy(); base.update({"order_delta": float(d.mean()), "order_p": P102.pvalue(d)})
    base["risk_tuned_heldout"], base["risk_tuned_best_in_sample"] = tuned_cvar(raw, mu, sd, qrels); rows = []
    readings = (("standard", 2),) if dl else (("standard", 1), ("strict", 2))
    for reading, threshold in readings:
        if reading == "strict" and len(grades) < 2:
            continue
        cand = raw.assign(rel=np.where(raw["rel"] >= threshold, 2, 0))
        res = {**{k: job[k] for k in KEYS[:-1]}, "reading": reading, **base, **P103.pair_block(cand, hat, "top200")}
        if judged0 >= P103.MIN_NEGATIVES:
            res.update(P103.pair_block(cand[cand["judged_in_qrels"] == 1], hat, "judged")); res.update(P103.calibration(cand, s, mu, sd, hat))
        rows.append(res)
    return rows


def run(workers):
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=KEYS)
    key = set(zip(*(done[k] for k in KEYS[:-1]))); todo = [j for j in jobs() if tuple(j[k] for k in KEYS[:-1]) not in key]
    print(f"{len(key)} runs done, {len(todo)} to do", flush=True)
    with Pool(workers) as pool:
        for rows in pool.imap_unordered(one, todo):
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_csv(OUT, index=False)
            print(f"{rows[0]['method']} {rows[0]['model']} {rows[0]['collection']}: {len(rows)} readings", flush=True)
    print("P107_DONE", flush=True)


def report():
    d = pd.read_csv(OUT)
    print("Relevant = grade 1 or more (standard; grade 2 or more on TREC DL) or grade 2 or more (strict).  Judged only: at least 50 judged passages of grade 0.")
    print("Holm across the collections of each source.  Higher is better for nDCG and AUROC; lower is better for ERCE.")
    for (model, method, reading), g in d.groupby(["model", "method", "reading"], sort=True):
        print(f"\n{model}, {method}, {reading} reading: {len(g)} collections ({', '.join(sorted(g.collection))})")
        if reading == "standard":
            print(f"  variance of sigma explained by the mean (or by the score): median {g.variance_explained_hat50.median():.3f}, from {g.variance_explained_hat50.min():.3f} to {g.variance_explained_hat50.max():.3f}")
            print(f"  nDCG@10: deterministic median {g.ndcg10_det.median():.4f}; mean - deterministic median {g.order_delta.median():+.4f}, from {g.order_delta.min():+.4f} to {g.order_delta.max():+.4f}")
            print(f"  risk with the constant chosen on other queries, held-out gain over the mean in nDCG@10: median {g.risk_tuned_heldout.median():+.4f}, from {g.risk_tuned_heldout.min():+.4f} to {g.risk_tuned_heldout.max():+.4f}; above +0.005 in {int((g.risk_tuned_heldout > 0.005).sum())}")
        for text, c in (("pairs, top 200: ratio with sigma - margin", "pairs_top200_sigma_margin"), ("pairs, top 200: sigma - predicted sigma", "pairs_top200_sigma_hat50"),
                        ("pairs, judged only: ratio with sigma - margin", "pairs_judged_sigma_margin"), ("pairs, judged only: sigma - predicted sigma", "pairs_judged_sigma_hat50"),
                        ("calibration, judged: ERCE with temperature, sigma - predicted sigma", "cal_sigma_hat"), ("calibration, judged: ERCE with temperature, sigma - deterministic", "cal_sigma_det")):
            if f"{c}_p" not in g or g[f"{c}_p"].notna().sum() == 0:
                continue
            x = g[g[f"{c}_p"].notna()]; h = P1.holm(x[f"{c}_p"].to_numpy()); dl = x[f"{c}_delta"].to_numpy(); sig = h < 0.05
            print(f"  {text}: {len(x)} collections, median {np.median(dl):+.4f}, from {dl.min():+.4f} to {dl.max():+.4f}; after Holm positive {int((sig & (dl > 0)).sum())}, negative {int((sig & (dl < 0)).sum())}")


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 2), "report": report}[sys.argv[1]]()
