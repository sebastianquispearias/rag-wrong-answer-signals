"""The control of ``p97`` on every collection scored with the head-only sampling of Cohen et al.

``p97_sigma_predicted_from_mean.py`` reads the folders of ``p93`` (fourteen collections, four sources).
This script applies the same function, unchanged, to the files of ``p92_uncertainty_other_collections.py``:
the head-only MC-Dropout re-ranker on every collection outside MS MARCO, with its seeds.  The plan is
``p97_NOTA_2026-12-21.md``; the gate compares the shared quantities with ``out/p92_summary.csv``.

Usage: python p97b_head_only_all_collections.py run [workers] | check | report
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
argv, sys.argv = sys.argv, [sys.argv[0]]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "local"))
import p92_uncertainty_other_collections as P92  # noqa: E402
import p97_sigma_predicted_from_mean as P97  # noqa: E402
sys.argv = argv
OUT, OUT_VARIANTS = HERE / "out" / "p97b_summary.csv", HERE / "out" / "p97b_cvar_variants.csv"


def jobs():
    return [{"method": "head", "model": f["model"], "run": f"s{f['seed']}", "collection": f["collection"], "path": f["path"], "qrels": f["qrels"]} for f in P92.files()]


def one(job):
    P97.P94.QRELS[job["collection"]] = job["qrels"]
    return P97.one(job)


def run(workers):
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=P97.KEYS)
    long = pd.read_csv(OUT_VARIANTS) if OUT_VARIANTS.exists() else pd.DataFrame()
    key = set(zip(*(done[k] for k in P97.KEYS)))
    todo = [j for j in jobs() if tuple(j[k] for k in P97.KEYS) not in key]
    print(f"{len(key)} rows done, {len(todo)} to do", flush=True)
    with Pool(workers) as pool:
        for res, variants in pool.imap_unordered(one, todo):
            done = pd.concat([done, pd.DataFrame([res])], ignore_index=True); done.to_csv(OUT, index=False)
            long = pd.concat([long, pd.DataFrame(variants)], ignore_index=True); long.to_csv(OUT_VARIANTS, index=False)
            print(f"{res['model']} {res['run']} {res['collection']}: AUROC sigma - predicted {res['auroc_sigma_minus_hat50']:+.4f}", flush=True)
    print("P97B_DONE", flush=True)


def check():
    a = pd.read_csv(OUT); b = pd.read_csv(HERE / "out" / "p92_summary.csv"); b["run"] = "s" + b["seed"].astype(str)
    m = a.merge(b, on=["model", "run", "collection"], suffixes=("", "_p92")); worst = 0.0
    print(f"{len(m)} of {len(a)} rows also in p92")
    for mine, ref in (("auroc_sigma", "auroc_ratio_top200"), ("variance_explained_20_halves", "r2_sigma_given_mu"), ("ndcg200_det", "ndcg200_det_p92"),
                      ("ndcg200_mu", "ndcg200_mu_p92"), ("erce_det_top200", "erce_det_top200_p92"), ("erce_sigma_top200", "erce_mc_top200"),
                      ("erce_det_T_top200", "det_T_top200"), ("erce_sigma_T_top200", "mc_T_top200")):
        diff = float(np.abs(m[mine] - m[ref]).max()); worst = max(worst, diff)
        print(f"  {mine} against p92 {ref}: largest absolute difference {diff:.3g}")
    print("GATE PASSED" if worst < 1e-9 and len(m) == len(a) else "GATE FAILED")


def report():
    P97.OUT = OUT; P97.report()


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 3), "check": check, "report": report}[sys.argv[1]]()
