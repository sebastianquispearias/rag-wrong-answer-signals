"""Standard deviations of the last-layer Laplace posterior for the two collections of ``p143`` only.

``p105b_laplace_posterior.py`` writes them for every stored features file of a re-ranker; this script does the same
computation, with its function, for ``triviaqa2`` and ``popqa2`` and leaves the other files untouched.

Usage (B93 as in p105b): python p143_laplace.py <minilm6|bgem3>
"""
import sys

import numpy as np
import pandas as pd

import p105b_laplace_posterior as L

NAMES = ("triviaqa2", "popqa2")

if __name__ == "__main__":
    tag = sys.argv[1]; src = L.B93 / "laplace" / tag
    T = np.load(src / "train_features.npy").astype("float64"); s = pd.read_csv(src / "train_candidates.csv")["ce_deterministic"].to_numpy(float)
    X = np.column_stack([T, np.ones(len(T))]); p = 1 / (1 + np.exp(-s)); w = p * (1 - p)
    G = {"bernoulli": (X * w[:, None]).T @ X, "unit": X.T @ X}; Hinv = {(k, tau): np.linalg.inv(g + tau * np.eye(len(g))) for k, g in G.items() for tau in L.TAUS}
    for name in NAMES:
        F = np.load(src / f"rag_{name}_features.npy"); cand = pd.read_csv(src / f"rag_{name}_candidates.csv", dtype={"query_id": str, "doc_name": str})
        for (k, tau), inv in Hinv.items():
            cand[f"sigma_{k}_tau{tau:g}"] = np.sqrt(np.maximum(L.variance(F, inv), 0))
        cand["ce_mu"] = cand["ce_deterministic"]; cand["ce_sigma"] = cand["sigma_bernoulli_tau1"]
        folder = L.B93 / "out_public" / f"rag_laplace_{tag}"; folder.mkdir(parents=True, exist_ok=True); cand.to_csv(folder / f"{name}_candidates.csv", index=False)
        print(f"wrote {folder.name} {name}: {len(cand)} pairs; median sigma bernoulli {cand['sigma_bernoulli_tau1'].median():.4g}, unit {cand['sigma_unit_tau1'].median():.4g}", flush=True)
    print("LAPLACE_DONE", tag, flush=True)
