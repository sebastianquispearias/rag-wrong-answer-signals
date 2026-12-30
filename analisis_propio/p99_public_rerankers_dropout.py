"""Dropout left active at inference in two public re-rankers (plan: ``p99_NOTA_2026-12-21.md``).

The script scores BM25 pools with a public cross-encoder, once without dropout and T times with every
dropout layer of the published configuration active, and writes candidates files with the columns
``ce_deterministic``, ``ce_mu`` and ``ce_sigma`` that the analyses of ``p93`` read.

Usage (inside the container, B93 = directory with pools14):
    python p99_public_rerankers_dropout.py pilot <minilm6|bgem3>
    python p99_public_rerankers_dropout.py score14 <minilm6|bgem3>
    python p99_public_rerankers_dropout.py rag <minilm6|bgem3>
    python p99_public_rerankers_dropout.py rate <minilm6|bgem3> <p>
The environment variable P99_COLLECTIONS replaces the list of collections of ``score14`` (amendment of 22 December in the note).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

H = Path.home() / "replica_cohen"
B93 = Path(os.environ.get("B93", str(H / "b93")))
OUT, SAMPLES = B93 / "out_public", B93 / "samples_public"
MODELS = {"minilm6": ("cross-encoder/ms-marco-MiniLM-L-6-v2", 150, 512), "bgem3": ("BAAI/bge-reranker-v2-m3", 30, 128)}
"""Hub name, number of stochastic passes and batch size of each re-ranker."""
COLLECTIONS = ("webis-touche2020", "trec-news-all", "signal1m", "bright-biology", "bright-pony", "robust04-all", "bioasq",
               "cqadupstack-webmasters", "miracl-en", "scidocs", "arguana", "climate-fever", "cqadupstack-gaming", "nq")
SUBSET = {"minilm6": COLLECTIONS, "bgem3": COLLECTIONS[:6] + ("miracl-en",)}
RATE_COLLECTIONS = ("webis-touche2020", "signal1m", "robust04-all")
MAXLEN, KEEP = 512, 11


def say(*parts):
    print(time.strftime("%d %H:%M:%S"), *parts, flush=True)


def load_pool(name, keep=None):
    """Candidates and (query, passage) pairs of one collection; ``keep`` restricts them to a set of (query, passage)."""
    P = B93 / "pools14" / name
    queries = json.load(open(P / "queries.json"))
    q = pd.read_csv(P / "qrels.csv", dtype={"query_id": str, "doc_name": str}); qrels = {}
    for a, b, r in q.itertuples(index=False):
        qrels.setdefault(a, {})[b] = int(r)
    rows, pairs = [], []
    for line in open(P / "pool_top200.jsonl"):
        r = json.loads(line); qid, d = str(r["query_id"]), str(r["pid"])
        if keep is not None and (qid, d) not in keep:
            continue
        rel = qrels.get(qid, {}).get(d)
        rows.append({"query_id": qid, "cand_rank_bm25": r["rank"] - 1, "doc_name": d, "bm25_score": r["score"],
                     "judged": 1, "judged_in_qrels": int(rel is not None), "rel": int(rel or 0), "correct": int((rel or 0) >= 2)})
        pairs.append((queries[qid], r["text"]))
    return pd.DataFrame(rows), pairs


def load_model(tag, rate=None):
    """The tokenizer and the model; ``rate`` replaces the dropout rate of every layer."""
    name = MODELS[tag][0]
    tok, model = AutoTokenizer.from_pretrained(name), AutoModelForSequenceClassification.from_pretrained(name).cuda().eval()
    rates = sorted({m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)} | {m.dropout_prob for m in model.modules() if hasattr(m, "dropout_prob")})
    say(f"{name}: dropout rates in the published configuration {rates}")
    if rate is not None:
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = rate
            if hasattr(m, "dropout_prob"):
                m.dropout_prob = rate
    return tok, model


@torch.no_grad()
def score(tok, model, pairs, passes, bs, seed=11):
    """Deterministic scores and ``passes`` stochastic scores of every pair, in batches ordered by passage length."""
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1])); det = np.zeros(len(pairs), "float32"); S = np.zeros((passes, len(pairs)), "float32")
    torch.manual_seed(seed)
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        b = tok([pairs[j][0] for j in idx], [pairs[j][1] for j in idx], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            model.eval(); logit = model(**b).logits
            assert logit.shape[-1] == 1, "the model does not have a single relevance logit"
            det[idx] = logit.float().squeeze(-1).cpu().numpy()
            model.train()
            for t in range(passes):
                S[t, idx] = model(**b).logits.float().squeeze(-1).cpu().numpy()
    model.eval()
    return det, S


def write(folder, name, cand, det, S, seconds):
    """One candidates file, its samples and one line of cost."""
    d = OUT / folder; d.mkdir(parents=True, exist_ok=True); SAMPLES.mkdir(parents=True, exist_ok=True)
    c = cand.copy(); c["ce_deterministic"] = det; c["ce_mu"] = S.mean(0); c["ce_sigma"] = S.std(0, ddof=1)
    np.save(SAMPLES / f"{folder}__{name}.npy", S.astype("float16"))
    c.to_csv(d / f"{name}_candidates.csv", index=False)
    with open(OUT / "cost.jsonl", "a") as f:
        f.write(json.dumps({"method": folder, "collection": name, "pairs": len(c), "passes": int(S.shape[0]), "seconds": round(seconds, 1), "device": torch.cuda.get_device_name(0)}) + "\n")
    say(f"wrote {folder} {name}: {len(c)} pairs, {S.shape[0]} passes, {seconds:.0f} s, {1000 * seconds / len(c):.2f} s per 1000 pairs; median sigma {float(np.median(c['ce_sigma'])):.4f}")


def pilot(tag):
    """Speed on 2,048 pairs of signal1m, to estimate the hours of ``score14`` before it is queued."""
    tok, model = load_model(tag); _, pairs = load_pool("signal1m"); pairs = pairs[:2048]; passes = 5
    t0 = time.time(); score(tok, model, pairs, passes, MODELS[tag][2]); per_pass = (time.time() - t0) / (len(pairs) * (passes + 1))
    total = sum(sum(1 for _ in open(B93 / "pools14" / n / "pool_top200.jsonl")) for n in SUBSET[tag])
    say(f"PILOT {tag}: {1e6 * per_pass:.0f} microseconds per pair and pass; {total} pairs in score14, {MODELS[tag][1]} passes: about {total * (MODELS[tag][1] + 1) * per_pass / 3600:.1f} hours at this speed")


def score14(tag):
    tok, model = load_model(tag)
    for name in (os.environ["P99_COLLECTIONS"].split(",") if os.environ.get("P99_COLLECTIONS") else SUBSET[tag]):
        if (OUT / f"full_{tag}" / f"{name}_candidates.csv").exists():
            continue
        cand, pairs = load_pool(name); t0 = time.time(); det, S = score(tok, model, pairs, MODELS[tag][1], MODELS[tag][2])
        write(f"full_{tag}", name, cand, det, S, time.time() - t0)
    say("SCORE14_DONE", tag)


def rag(tag):
    """The eleven passages that the model ranks first for each query of HotpotQA and Natural Questions (ten delivered and the next one), with the gate of the note."""
    tok, model = load_model(tag)
    for name in ("hotpotqa", "nq"):
        if (OUT / f"rag_{tag}" / f"{name}_candidates.csv").exists():
            continue
        old = pd.read_csv(H / "ood2" / f"out_{tag}" / f"{name}_s1_candidates.csv", dtype={"query_id": str, "doc_name": str})
        top = old.sort_values(["query_id", "ce_deterministic", "cand_rank_bm25"], ascending=[True, False, True], kind="stable").groupby("query_id", sort=False).head(KEEP)
        cand, pairs = load_pool(name, set(zip(top["query_id"], top["doc_name"]))); t0 = time.time(); det, S = score(tok, model, pairs, MODELS[tag][1], MODELS[tag][2])
        m = cand.assign(new=det).merge(old[["query_id", "doc_name", "ce_deterministic"]], on=["query_id", "doc_name"])
        diff, corr = float(np.abs(m["new"] - m["ce_deterministic"]).max()), float(np.corrcoef(m["new"], m["ce_deterministic"])[0, 1])
        say(f"GATE {tag} {name}: {len(m)} of {len(cand)} passages matched; deterministic score against the stored one, largest absolute difference {diff:.3g}, correlation {corr:.6f}")
        assert len(m) == len(cand) == len(top) and corr > 0.9999, "the deterministic scores must reproduce the stored ones"
        write(f"rag_{tag}", name, cand, det, S, time.time() - t0)
    say("RAG_DONE", tag)


def rate(tag, p):
    tok, model = load_model(tag, float(p))
    for name in RATE_COLLECTIONS:
        if (OUT / f"full_{tag}-p{p}" / f"{name}_candidates.csv").exists():
            continue
        cand, pairs = load_pool(name); t0 = time.time(); det, S = score(tok, model, pairs, MODELS[tag][1], MODELS[tag][2])
        write(f"full_{tag}-p{p}", name, cand, det, S, time.time() - t0)
    say("RATE_DONE", tag, p)


if __name__ == "__main__":
    {"pilot": pilot, "score14": score14, "rag": rag, "rate": rate}[sys.argv[1]](*sys.argv[2:])
