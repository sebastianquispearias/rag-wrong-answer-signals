"""An evidential re-ranker trained as in the authors' code and a twin that differs only in the loss (plan: ``p141_NOTA_2026-12-26.md``).

Usage (B93 = directory with pools14 and the triples): python p141_evidential_twins.py train <evid|twin> | score <evid|twin> | gate
P141_STEPS limits the training steps and P141_POOLS the pools scored (smoke test); P141_TAG changes the names of the outputs.
"""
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
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

BASE, TRIPLES, EPOCHS, BATCH, LR, MAXLEN, SEED = "bert-base-uncased", 100_000, 2, 32, 2e-5, 256, 42
TAG = os.environ.get("P141_TAG", "bertbase")
POOLS = P99.COLLECTIONS + ("trecdl19", "trecdl20", "trec-covid", "dbpedia-entity")
RAG = ("nq", "hotpotqa", "triviaqa", "popqa")


class Twin(torch.nn.Module):
    """BERT encoder, dropout and a linear layer of two outputs, as ``SentencePairClassifier`` of the authors."""

    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(BASE); self.dropout = torch.nn.Dropout(0.1); self.head = torch.nn.Linear(self.encoder.config.hidden_size, 2)

    def forward(self, **batch):
        with torch.autocast("cuda", dtype=torch.float16):
            pooled = self.encoder(**batch).pooler_output
        return self.head(self.dropout(pooled.float()))


def kl_to_uniform(alpha):
    """Kullback-Leibler divergence from Dirichlet(alpha) to the uniform Dirichlet."""
    s = alpha.sum(1, keepdim=True); ones = torch.ones_like(alpha)
    first = torch.lgamma(s) - torch.lgamma(alpha).sum(1, keepdim=True) - torch.lgamma(ones.sum(1, keepdim=True))
    return first + ((alpha - ones) * (torch.digamma(alpha) - torch.digamma(s))).sum(1, keepdim=True)


def evidential_loss(logits, y, epoch):
    """Type II maximum likelihood plus the divergence of the misleading evidence weighted by min(1, epoch / 10), as ``dir_prior_mult_likelihood_loss``."""
    alpha = F.softplus(logits) + 1; s = alpha.sum(1, keepdim=True)
    return ((y * (torch.log(s) - torch.log(alpha))).sum(1, keepdim=True) + min(1.0, epoch / 10) * kl_to_uniform((alpha - 1) * (1 - y) + 1)).mean()


def checkpoint(kind):
    return P99.B93 / "edrr" / f"{kind}_{TAG}.pt"


def train(kind):
    torch.manual_seed(SEED); np.random.seed(SEED)
    t = pd.read_parquet(P99.B93 / "n16_triples_official.parquet").head(TRIPLES)
    pairs = [(q, p, 1) for q, p in zip(t["query"], t["positive"])] + [(q, n, 0) for q, n in zip(t["query"], t["negative"])]
    tok, model = AutoTokenizer.from_pretrained(BASE), Twin().cuda().train(); opt = torch.optim.AdamW(model.parameters(), lr=LR, eps=1e-8)
    total = EPOCHS * (len(pairs) // BATCH); limit = int(os.environ.get("P141_STEPS", "0")) or total; step = 0; t0 = time.time()
    sched = get_linear_schedule_with_warmup(opt, 0, total); bce = torch.nn.BCEWithLogitsLoss()
    for epoch in range(EPOCHS):
        order = np.random.permutation(len(pairs))
        for i in range(0, len(order) - BATCH + 1, BATCH):
            b = [pairs[j] for j in order[i:i + BATCH]]
            enc = tok([x[0] for x in b], [x[1] for x in b], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to("cuda")
            y = F.one_hot(torch.tensor([x[2] for x in b]), 2).float().cuda(); logits = model(**enc)
            loss = evidential_loss(logits, y, epoch) if kind == "evid" else bce(logits, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
            if step % 500 == 0 or step == limit:
                P99.say(f"{kind} step {step}/{total} loss {loss.item():.4f} mean absolute output {logits.abs().mean().item():.2f} {step / (time.time() - t0):.1f} it/s")
            if step >= limit:
                break
        if step >= limit:
            break
    checkpoint(kind).parent.mkdir(parents=True, exist_ok=True); torch.save(model.state_dict(), checkpoint(kind)); P99.say("TRAIN_DONE", kind, step, "steps")


@torch.no_grad()
def outputs(tok, model, pairs, bs=256):
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1])); Z = np.zeros((len(pairs), 2), "float64")
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        enc = tok([pairs[j][0] for j in idx], [pairs[j][1] for j in idx], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to("cuda")
        Z[idx] = model(**enc).double().cpu().numpy()
    return Z


def table(kind, cand, Z):
    if kind == "twin":
        s = Z[:, 1] - Z[:, 0]; return cand.assign(output0=Z[:, 0], output1=Z[:, 1], ce_deterministic=s, ce_mu=s)
    a = np.logaddexp(0, Z) + 1; a0, a1 = a[:, 0], a[:, 1]; score = np.log(a1 / a0)
    return cand.assign(alpha0=a0, alpha1=a1, ce_deterministic=score, ce_mu=score, ers=(a1 - 1) / np.maximum(a0 + a1 - 2, 1e-12), dirichlet_mean=a1 / (a0 + a1), vacuity=2 / (a0 + a1))


def score(kind):
    tok = AutoTokenizer.from_pretrained(BASE); model = Twin().cuda(); model.load_state_dict(torch.load(checkpoint(kind), map_location="cuda", weights_only=True)); model.eval()
    out = P99.OUT / f"{kind}_{TAG}"; out.mkdir(parents=True, exist_ok=True); pools = os.environ["P141_POOLS"].split(",") if os.environ.get("P141_POOLS") else POOLS
    for name in pools:
        if (out / f"{name}_candidates.csv").exists() or not (P99.B93 / "pools14" / name / "pool_top200.jsonl").exists():
            continue
        cand, pairs = P99.load_pool(name); table(kind, cand, outputs(tok, model, pairs)).to_csv(out / f"{name}_candidates.csv", index=False); P99.say(f"wrote {out.name} {name}: {len(cand)} pairs")
    for rr in ("minilm6", "bgem3"):
        for name in RAG if not os.environ.get("P141_POOLS") else ():
            old_file, new = P99.OUT / f"rag_{rr}" / f"{name}_candidates.csv", P99.OUT / f"rag_{kind}_{TAG}_{rr}" / f"{name}_candidates.csv"
            if new.exists() or not old_file.exists():
                continue
            old = pd.read_csv(old_file, dtype={"query_id": str, "doc_name": str}); cand, pairs = P99.load_pool(name, set(zip(old["query_id"], old["doc_name"]))); new.parent.mkdir(exist_ok=True)
            table(kind, cand, outputs(tok, model, pairs)).to_csv(new, index=False); P99.say(f"wrote {new.parent.name} {name}: {len(cand)} pairs")
    P99.say("SCORE_DONE", kind)


def ndcg10(cand, qrels):
    out = []
    for q, g in cand.groupby("query_id", sort=False):
        o = np.lexsort((g["cand_rank_bm25"].to_numpy(), -g["ce_deterministic"].to_numpy())); gains = g["rel"].to_numpy(float)[o][:10]
        ideal = np.sort(np.array(list(qrels[q].values()), float))[::-1][:10]; disc = 1 / np.log2(np.arange(2, 12))
        out.append((gains * disc[:len(gains)]).sum() / max((ideal * disc[:len(ideal)]).sum(), 1e-12))
    return float(np.mean(out))


def gate():
    """Per pool: nDCG@10 of both models and the largest share of passages that share one value of the uncertainty."""
    ok, n = True, 0
    for name in POOLS:
        e, t = P99.OUT / f"evid_{TAG}" / f"{name}_candidates.csv", P99.OUT / f"twin_{TAG}" / f"{name}_candidates.csv"
        if not (e.exists() and t.exists()):
            continue
        E, T = (pd.read_csv(f, dtype={"query_id": str, "doc_name": str}) for f in (e, t)); qrels = {}
        for a, b, r in pd.read_csv(P99.B93 / "pools14" / name / "qrels.csv", dtype={"query_id": str, "doc_name": str}).itertuples(index=False):
            qrels.setdefault(a, {})[b] = int(r)
        ne, nt = ndcg10(E, qrels), ndcg10(T, qrels); same = float(E["vacuity"].round(4).value_counts(normalize=True).iloc[0]); good = ne >= nt - 0.02 and same <= 0.10; ok &= good; n += 1
        P99.say(f"{name:24s} nDCG@10 evidential {ne:.4f}, twin {nt:.4f} ({ne - nt:+.4f}); most frequent uncertainty covers {same:.3f} of the passages; vacuity percentiles 5, 50, 95: "
                + ", ".join(f"{v:.4f}" for v in np.percentile(E["vacuity"], [5, 50, 95])) + ("" if good else "  <-- fails"))
    P99.say(f"GATE {'PASSED' if ok and n else 'FAILED'}: {n} pools compared")


if __name__ == "__main__":
    {"train": lambda: train(sys.argv[2]), "score": lambda: score(sys.argv[2]), "gate": gate}[sys.argv[1]]()
