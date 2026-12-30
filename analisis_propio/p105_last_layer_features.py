"""Inputs of the last linear layer of a public re-ranker, for the Laplace approximation of ``p105_NOTA_2026-12-23.md``.

One deterministic pass per pair.  For every pool and for the training pairs the script stores the score
and the vector that enters the last linear layer; the posterior over that layer is computed elsewhere, on CPU.

Usage (B93 = directory with pools14 and the triples): python p105_last_layer_features.py <minilm6|bgem3>
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

argv, sys.argv = sys.argv, sys.argv[:1]
import p99_public_rerankers_dropout as P99  # noqa: E402
sys.argv = argv
OUT = P99.B93 / "laplace"
POOLS = P99.COLLECTIONS + ("trecdl19", "trecdl20", "trec-covid", "dbpedia-entity")
TRIPLES, RAG = 100_000, ("hotpotqa", "nq")


@torch.no_grad()
def features(tok, model, pairs, bs):
    """Score and input of the last linear layer for every pair, in batches ordered by passage length."""
    last = [m for m in model.modules() if isinstance(m, torch.nn.Linear) and m.out_features == 1][-1]; kept = []
    hook = last.register_forward_pre_hook(lambda module, args: kept.append(args[0].float().cpu().numpy()))
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1])); s = np.zeros(len(pairs), "float32"); F = np.zeros((len(pairs), last.in_features), "float16")
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]; kept.clear()
        b = tok([pairs[j][0] for j in idx], [pairs[j][1] for j in idx], padding=True, truncation=True, max_length=P99.MAXLEN, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            s[idx] = model(**b).logits.float().squeeze(-1).cpu().numpy()
        F[idx] = kept[0].reshape(len(idx), -1)
    hook.remove()
    return s, F


def save(folder, name, cand, s, F):
    folder.mkdir(parents=True, exist_ok=True)
    cand.assign(ce_deterministic=s).to_csv(folder / f"{name}_candidates.csv", index=False); np.save(folder / f"{name}_features.npy", F)
    P99.say(f"wrote {folder.name} {name}: {len(cand)} pairs, {F.shape[1]} features")


if __name__ == "__main__":
    tag = sys.argv[1]; tok, model = P99.load_model(tag); bs = P99.MODELS[tag][2]; folder = OUT / tag
    if not (folder / "train_features.npy").exists():
        t = pd.read_parquet(P99.B93 / "n16_triples_official.parquet").head(TRIPLES)
        pairs = list(zip(t["query"], t["positive"])) + list(zip(t["query"], t["negative"]))
        cand = pd.DataFrame({"qid": list(t["qid"]) * 2, "pid": list(t["pos_pid"]) + list(t["neg_pid"]), "label": [1] * len(t) + [0] * len(t)})
        s, F = features(tok, model, pairs, bs); save(folder, "train", cand, s, F)
    for name in POOLS:
        if (folder / f"{name}_features.npy").exists() or not (P99.B93 / "pools14" / name / "pool_top200.jsonl").exists():
            continue
        cand, pairs = P99.load_pool(name); s, F = features(tok, model, pairs, bs); save(folder, name, cand, s, F)
    for name in RAG:
        if (folder / f"rag_{name}_features.npy").exists():
            continue
        old = pd.read_csv(P99.OUT / f"rag_{tag}" / f"{name}_candidates.csv", dtype={"query_id": str, "doc_name": str})
        cand, pairs = P99.load_pool(name, set(zip(old["query_id"], old["doc_name"]))); s, F = features(tok, model, pairs, bs)
        diff = float(np.abs(s - cand.merge(old[["query_id", "doc_name", "ce_deterministic"]], on=["query_id", "doc_name"])["ce_deterministic"].to_numpy()).max())
        P99.say(f"GATE {tag} rag {name}: largest absolute difference with the deterministic score of p99 {diff:.3g}"); save(folder, f"rag_{name}", cand, s, F)
    P99.say("FEATURES_DONE", tag)
