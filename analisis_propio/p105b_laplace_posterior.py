"""Standard deviation of the score under a Gaussian posterior of the last layer (plan: ``p105_NOTA_2026-12-23.md`` and its amendment).

Reads the features stored by ``p105_last_layer_features.py``.  For each prior precision and each of the two
likelihoods (Bernoulli weights p(1 - p), or unit weights) it builds H from the training pairs and writes,
for every pool, a candidates file with the score and the columns of standard deviations.  CPU only.

Usage (B93 = directory with laplace/): python p105b_laplace_posterior.py <minilm6|bgem3>
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

B93 = Path(os.environ.get("B93", str(Path.home() / "replica_cohen" / "b93")))
TAUS = (1.0, 0.01, 100.0)


def variance(F, Hinv, chunk=200_000):
    """Diagonal of F H^-1 F' for features with a constant column appended, in chunks."""
    out = np.empty(len(F))
    for i in range(0, len(F), chunk):
        X = np.column_stack([F[i:i + chunk].astype("float64"), np.ones(len(F[i:i + chunk]))]); out[i:i + chunk] = np.einsum("ij,jk,ik->i", X, Hinv, X)
    return out


if __name__ == "__main__":
    tag = sys.argv[1]; src = B93 / "laplace" / tag
    T = np.load(src / "train_features.npy").astype("float64"); s = pd.read_csv(src / "train_candidates.csv")["ce_deterministic"].to_numpy(float)
    X = np.column_stack([T, np.ones(len(T))]); p = 1 / (1 + np.exp(-s)); w = p * (1 - p)
    G = {"bernoulli": (X * w[:, None]).T @ X, "unit": X.T @ X}
    print(f"{tag}: {len(T)} training pairs, {X.shape[1]} parameters; share of pairs with p(1-p) < 0.01: {float((w < 0.01).mean()):.3f}", flush=True)
    Hinv = {(k, tau): np.linalg.inv(g + tau * np.eye(len(g))) for k, g in G.items() for tau in TAUS}
    for path in sorted(src.glob("*_features.npy")):
        name = path.name[:-len("_features.npy")]
        if name == "train":
            continue
        F = np.load(path); cand = pd.read_csv(src / f"{name}_candidates.csv", dtype={"query_id": str, "doc_name": str})
        for (k, tau), inv in Hinv.items():
            cand[f"sigma_{k}_tau{tau:g}"] = np.sqrt(np.maximum(variance(F, inv), 0))
        cand["ce_mu"] = cand["ce_deterministic"]; cand["ce_sigma"] = cand["sigma_bernoulli_tau1"]
        folder = B93 / "out_public" / (f"rag_laplace_{tag}" if name.startswith("rag_") else f"laplace_{tag}"); folder.mkdir(parents=True, exist_ok=True)
        cand.to_csv(folder / f"{name.replace('rag_', '')}_candidates.csv", index=False)
        r = np.corrcoef(cand["sigma_bernoulli_tau1"], cand["sigma_unit_tau1"])[0, 1]
        print(f"wrote {folder.name} {name}: {len(cand)} pairs; median sigma bernoulli {cand['sigma_bernoulli_tau1'].median():.4g}, unit {cand['sigma_unit_tau1'].median():.4g}; correlation between the two {r:.3f}", flush=True)
    print("LAPLACE_DONE", tag, flush=True)
