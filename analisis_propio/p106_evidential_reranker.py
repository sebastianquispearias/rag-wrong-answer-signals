"""An evidential re-ranker after Yoon and Sael (IEEE Access 2025), trained here (plan: ``p106_NOTA_2026-12-23.md``).

The encoder of a public cross-encoder gets a head of two outputs that are read as the evidence of a
Dirichlet distribution over "not relevant / relevant".  The loss follows ``edl_function.py`` of the
authors' repository.  After training, one deterministic pass scores every pool and stores the Dirichlet
parameters, a score and two uncertainties per passage.

Usage (B93 = directory with pools14 and the triples): python p106_evidential_reranker.py train | score | gate
P106_STEPS limits the training steps (smoke test).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

argv, sys.argv = sys.argv, sys.argv[:1]
import p99_public_rerankers_dropout as P99  # noqa: E402
sys.argv = argv
from transformers import AutoModel, AutoTokenizer  # noqa: E402

BASE, TRIPLES, EPOCHS, BATCH, LR, MAXLEN, SEED = "cross-encoder/ms-marco-MiniLM-L-6-v2", 100_000, 2, 32, 2e-5, 256, 42
OUT, CKPT = P99.OUT / "evid_minilm6", P99.B93 / "edrr" / "evidential_minilm6.pt"
POOLS = P99.COLLECTIONS + ("trecdl19", "trecdl20", "trec-covid", "dbpedia-entity")


class Evidential(torch.nn.Module):
    """Encoder with a linear head of two outputs; ``forward`` returns the Dirichlet parameters."""

    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(BASE); self.head = torch.nn.Linear(self.encoder.config.hidden_size, 2)

    def forward(self, **batch):
        out = self.encoder(**batch)
        pooled = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0]
        return F.softplus(self.head(pooled).float()) + 1


def kl_to_uniform(alpha):
    """Kullback-Leibler divergence from Dirichlet(alpha) to the uniform Dirichlet, as in ``edl_function.kl_divergence``."""
    s = alpha.sum(1, keepdim=True); ones = torch.ones_like(alpha)
    first = torch.lgamma(s) - torch.lgamma(alpha).sum(1, keepdim=True) - torch.lgamma(ones.sum(1, keepdim=True))
    second = ((alpha - ones) * (torch.digamma(alpha) - torch.digamma(s))).sum(1, keepdim=True)
    return first + second


def loss_fn(alpha, y, weight):
    """Squared error and variance of the Dirichlet mean, plus the weighted divergence of the misleading evidence."""
    s = alpha.sum(1, keepdim=True)
    fit = ((y - alpha / s) ** 2).sum(1, keepdim=True) + (alpha * (s - alpha) / (s * s * (s + 1))).sum(1, keepdim=True)
    return (fit + weight * kl_to_uniform((alpha - 1) * (1 - y) + 1)).mean()


def train():
    torch.manual_seed(SEED); np.random.seed(SEED)
    t = pd.read_parquet(P99.B93 / "n16_triples_official.parquet").head(TRIPLES)
    pairs = [(q, p, 1) for q, p in zip(t["query"], t["positive"])] + [(q, n, 0) for q, n in zip(t["query"], t["negative"])]
    tok, model = AutoTokenizer.from_pretrained(BASE), Evidential().cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, eps=1e-8)
    total = EPOCHS * (len(pairs) // BATCH); limit = int(os.environ.get("P106_STEPS", "0")) or total; step = 0; t0 = time.time()
    for epoch in range(EPOCHS):
        order = np.random.permutation(len(pairs))
        for i in range(0, len(order) - BATCH + 1, BATCH):
            b = [pairs[j] for j in order[i:i + BATCH]]
            enc = tok([x[0] for x in b], [x[1] for x in b], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to("cuda")
            y = F.one_hot(torch.tensor([x[2] for x in b]), 2).float().cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                alpha = model(**enc)
            loss = loss_fn(alpha, y, min(1.0, 2 * step / total)); opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if step % 500 == 0 or step == limit:
                P99.say(f"step {step}/{total} loss {loss.item():.4f} mean total evidence {alpha.sum(1).mean().item():.2f} {step / (time.time() - t0):.1f} it/s")
            if step >= limit:
                break
        if step >= limit:
            break
    CKPT.parent.mkdir(parents=True, exist_ok=True); torch.save(model.state_dict(), CKPT); P99.say("TRAIN_DONE", step, "steps")


@torch.no_grad()
def alphas(tok, model, pairs, bs=256):
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1])); A = np.zeros((len(pairs), 2), "float64")
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        enc = tok([pairs[j][0] for j in idx], [pairs[j][1] for j in idx], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            A[idx] = model(**enc).double().cpu().numpy()
    return A


def load():
    model = Evidential().cuda(); model.load_state_dict(torch.load(CKPT, map_location="cuda", weights_only=True)); model.eval()
    return AutoTokenizer.from_pretrained(BASE), model


def table(cand, A):
    a0, a1 = A[:, 0], A[:, 1]; s = a0 + a1; p = a1 / s; score = np.log(a1 / a0)
    sd = np.sqrt(a0 * a1 / (s * s * (s + 1))) / (p * (1 - p))
    return cand.assign(alpha0=a0, alpha1=a1, ce_deterministic=score, ce_mu=score, ce_sigma=sd, dirichlet_mean=p, vacuity=2 / s)


def score():
    tok, model = load(); OUT.mkdir(parents=True, exist_ok=True)
    for name in POOLS:
        if (OUT / f"{name}_candidates.csv").exists() or not (P99.B93 / "pools14" / name / "pool_top200.jsonl").exists():
            continue
        cand, pairs = P99.load_pool(name); table(cand, alphas(tok, model, pairs)).to_csv(OUT / f"{name}_candidates.csv", index=False); P99.say(f"wrote evid_minilm6 {name}: {len(cand)} pairs")
    for name in ("hotpotqa", "nq"):                       # the eleven first passages of the RAG experiment under MiniLM-L6
        if (P99.OUT / "rag_evid_minilm6" / f"{name}_candidates.csv").exists():
            continue
        old = pd.read_csv(P99.OUT / "rag_minilm6" / f"{name}_candidates.csv", dtype={"query_id": str, "doc_name": str})
        cand, pairs = P99.load_pool(name, set(zip(old["query_id"], old["doc_name"]))); (P99.OUT / "rag_evid_minilm6").mkdir(exist_ok=True)
        table(cand, alphas(tok, model, pairs)).to_csv(P99.OUT / "rag_evid_minilm6" / f"{name}_candidates.csv", index=False); P99.say(f"wrote rag_evid_minilm6 {name}: {len(cand)} pairs")
    P99.say("SCORE_DONE")


def ndcg10(cand, col, qrels):
    out = []
    for q, g in cand.groupby("query_id", sort=False):
        o = np.lexsort((g["cand_rank_bm25"].to_numpy(), -g[col].to_numpy())); gains = g["rel"].to_numpy(float)[o][:10]
        ideal = np.sort(np.array(list(qrels[q].values()), float))[::-1][:10]; disc = 1 / np.log2(np.arange(2, 12))
        out.append((gains * disc[:len(gains)]).sum() / max((ideal * disc[:len(ideal)]).sum(), 1e-12))
    return float(np.mean(out))


def gate():
    """nDCG@10 on TREC DL 2019 of the evidential model against the original MiniLM-L6, on the same pool."""
    tok, model = load(); cand, pairs = P99.load_pool("trecdl19"); new = table(cand, alphas(tok, model, pairs))
    tok0, model0 = P99.load_model("minilm6"); det, _ = P99.score(tok0, model0, pairs, 0, 256)
    q = pd.read_csv(P99.B93 / "pools14" / "trecdl19" / "qrels.csv", dtype={"query_id": str, "doc_name": str}); qrels = {}
    for a, b, r in q.itertuples(index=False):
        qrels.setdefault(a, {})[b] = int(r)
    e, o = ndcg10(new, "ce_deterministic", qrels), ndcg10(cand.assign(s=det), "s", qrels)
    P99.say(f"GATE {'PASSED' if e >= 0.9 * o else 'FAILED'}: nDCG@10 on TREC DL 2019, evidential {e:.4f}, original MiniLM-L6 {o:.4f}; median vacuity {float(new['vacuity'].median()):.4f}")


if __name__ == "__main__":
    {"train": train, "score": score, "gate": gate}[sys.argv[1]]()
