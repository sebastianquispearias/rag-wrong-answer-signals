"""Scores for the comparison of sources of uncertainty (plan: ``p93_NOTA_2026-12-20.md``).

The script re-uses the model, training and scoring code of the replication
(``run_n16_cohen_head.py``, imported unchanged) and writes, for fourteen collections outside
MS MARCO and for TREC DL 2019 and 2020, one candidates file per method with the columns
``ce_deterministic``, ``ce_mu`` and ``ce_sigma`` that ``local/extras_after_replica.analyse`` reads.

Methods: ``head`` is the head-only sampling of Cohen et al. (150 samples, encoder run once);
``full_B`` and ``full_D`` are 150 passes with dropout active in every layer, on the model trained
with Concrete Dropout in the head and on the deterministic model; ``ens`` keeps the deterministic
scores of five models trained with different seeds.  The stage ``train`` trains the head and the
loss of Cohen et al. on a larger encoder, after a pilot that measures the speed.

Usage (inside the container, B93 = directory with bc-rag-app, ckpt, pools14 and the triples):
    python p93_sources_of_uncertainty.py gate
    python p93_sources_of_uncertainty.py score14 [l2|l4]
    python p93_sources_of_uncertainty.py train <l8|base> [max hours for the pair D and B]
    python p93_sources_of_uncertainty.py score_new <l8|base>
    python p93_sources_of_uncertainty.py latency
The environment variables P93_CKPT, P93_SEED and P93_TAG select another checkpoint folder and seed for
``score14`` and add a suffix to the method folders (second note, ``p93_NOTA_2_2026-12-21.md``).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

B93 = Path(os.environ.get("B93", str(Path.home() / "replica_cohen" / "b93")))
REPO = B93 / "bc-rag-app"
OUT, SAMPLES, NEWCK = B93 / "out", B93 / "samples", B93 / "ckpt_new"
COLLECTIONS = ("webis-touche2020", "trec-news-all", "signal1m", "bright-biology", "bright-pony", "robust04-all", "bioasq",
               "cqadupstack-webmasters", "miracl-en", "scidocs", "arguana", "climate-fever", "cqadupstack-gaming", "nq")
if os.environ.get("P93_COLLECTIONS"):
    COLLECTIONS = tuple(os.environ["P93_COLLECTIONS"].split(","))    # other pools placed in pools14, e.g. hotpotqa for the RAG experiment
LARGER = {"l8": "google/bert_uncased_L-8_H-512_A-8", "base": "bert-base-uncased"}
T = 150
CKPT_DIR = Path(os.environ.get("P93_CKPT", str(B93 / "ckpt")))
SEED = int(os.environ.get("P93_SEED", "1"))
TAG = os.environ.get("P93_TAG", "")
"""Checkpoint folder, seed and suffix of the method folders (second note: other seeds and the BERT-L4 pairs of ``vast_l4``)."""

STAGE, ARGS = sys.argv[1], sys.argv[2:]
os.environ.setdefault("CKPT", str(NEWCK))
os.environ.setdefault("TRIPLES", str(B93 / "n16_triples_official.parquet"))
for d in (OUT, SAMPLES, NEWCK):
    d.mkdir(parents=True, exist_ok=True)
sys.argv = [sys.argv[0], "--repo", str(REPO)]
sys.path.insert(0, str(REPO))
import run_n16_cohen_head as R  # noqa: E402
torch = R.torch
R.MODELS.update(LARGER)


def say(*parts):
    print(time.strftime("%d %H:%M:%S"), *parts, flush=True)


def load_pool(name):
    """Candidates and (query, passage) pairs of one collection, as in ``p14_out_of_domain.load_pool``."""
    P = B93 / "pools14" / name
    queries = json.load(open(P / "queries.json"))
    q = pd.read_csv(P / "qrels.csv", dtype={"query_id": str, "doc_name": str}); qrels = {}
    for a, b, r in q.itertuples(index=False):
        qrels.setdefault(a, {})[b] = int(r)
    rows, pairs = [], []
    for line in open(P / "pool_top200.jsonl"):
        r = json.loads(line); qid, d = str(r["query_id"]), str(r["pid"]); rel = qrels.get(qid, {}).get(d)
        rows.append({"query_id": qid, "cand_rank_bm25": r["rank"] - 1, "doc_name": d, "bm25_score": r["score"],
                     "judged": 1, "judged_in_qrels": int(rel is not None), "rel": int(rel or 0), "correct": int((rel or 0) >= 2)})
        pairs.append((queries[qid], r["text"]))
    return pd.DataFrame(rows), pairs


def dl_pool(year):
    """Candidates and pairs of TREC DL 2019 or 2020, as in ``local/extras_after_replica.py``."""
    if year == 19:
        return R.trec_pool()
    P = REPO / "results" / "ecir" / "trecdl20" / "bm25_pool"
    queries = json.load(open(P / "dl20_queries.json"))
    q = pd.read_csv(P / "dl20_qrels.csv", dtype={"query_id": str, "doc_name": str}); qrels = {}
    for a, b, r in q.itertuples(index=False):
        qrels.setdefault(a, {})[b] = int(r)
    rows, txt = [], {}
    for line in open(P / "dl20_pool_top200.jsonl"):
        r = json.loads(line); qid, d = str(r["query_id"]), str(r["pid"]); txt[d] = r["text"]; rel = qrels[qid].get(d)
        rows.append({"query_id": qid, "cand_rank_bm25": r["rank"] - 1, "doc_name": d, "bm25_score": r["score"],
                     "judged": int(rel is not None), "rel": int(rel or 0), "correct": int((rel or 0) >= 2)})
    cand = pd.DataFrame(rows)
    return cand, [(queries[qid], txt[d]) for qid, d in zip(cand["query_id"], cand["doc_name"])]


def load_model(key, kind, seed, folder):
    model = R.build(key, kind, seed, R.STEPS * R.BATCH)
    model.load_state_dict(torch.load(Path(folder) / f"bert-{key}-{kind}-s{seed}.pt", map_location=R.DEV)); model.eval()
    return model


@torch.no_grad()
def full_network(model, pairs, seed=11, bs=512):
    """T stochastic passes with dropout active in every layer, as in ``local/extras_after_replica.py``."""
    model.train(); torch.manual_seed(seed); out = []
    for i in range(0, len(pairs), bs):
        b = {k: v.to(R.DEV) for k, v in R.tok_pairs([x[0] for x in pairs[i:i + bs]], [x[1] for x in pairs[i:i + bs]]).items()}
        out.append(torch.stack([model.head(model.encode(b), sample=True)[0] for _ in range(T)]).float().cpu())
    model.eval()
    return torch.cat(out, 1).numpy()


def write(method, name, cand, det, S, seconds, extra=None):
    """One candidates file, its samples and one line of cost."""
    d = OUT / method; d.mkdir(parents=True, exist_ok=True)
    c = cand.copy(); c["ce_deterministic"] = det; c["ce_mu"] = S.mean(0); c["ce_sigma"] = S.std(0, ddof=1)
    for k, v in (extra or {}).items():
        c[k] = v
    if S.shape[0] == T:
        np.save(SAMPLES / f"{method}__{name}.npy", S.astype("float32"))
    c.to_csv(d / f"{name}_candidates.csv", index=False)
    with open(OUT / "cost.jsonl", "a") as f:
        f.write(json.dumps({"method": method, "collection": name, "pairs": len(c), "seconds": round(seconds, 1),
                            "device": torch.cuda.get_device_name(0)}) + "\n")
    say(f"wrote {method} {name}: {len(c)} pairs, {seconds:.0f} s, {1000 * seconds / len(c):.2f} s per 1000 pairs")


def done(method, name):
    return (OUT / method / f"{name}_candidates.csv").exists()


def gate():
    """Head-only scoring of webis-touche2020 with the BERT-L2 models of seed 1 against the file of the earlier scoring."""
    ref = pd.read_csv(B93 / "ref" / "webis-touche2020_s1_candidates.csv", dtype={"query_id": str, "doc_name": str})
    cand, pairs = load_pool("webis-touche2020")
    mD, mB = load_model("l2", "D", 1, B93 / "ckpt"), load_model("l2", "B", 1, B93 / "ckpt")
    det, _ = R.score(mD, pairs); _, S = R.score(mB, pairs, T=T, seed=11)
    same = bool((cand["query_id"].values == ref["query_id"].values).all() and (cand["doc_name"].values == ref["doc_name"].values).all())
    worst = 0.0
    for col, new in (("ce_deterministic", det), ("ce_mu", S.mean(0)), ("ce_sigma", S.std(0, ddof=1))):
        diff = float(np.abs(new - ref[col].to_numpy()).max()); corr = float(np.corrcoef(new, ref[col].to_numpy())[0, 1])
        worst = max(worst, diff if col != "ce_sigma" else 0.0)
        say(f"{col}: largest absolute difference {diff:.3g}, correlation {corr:.8f}")
    say("same passages in the same order:", same)
    say("GATE", "PASSED" if same and worst < 5e-3 else "FAILED", f"(largest difference of score and mean {worst:.3g}; another GPU than the reference)")


def score14(key):
    """Head-only, whole-network and ensemble scores of the trained models on the fourteen collections."""
    folder = CKPT_DIR
    ensemble = key == "l2" and SEED == 1 and not TAG
    seeds = (1, 2, 3, 4, 5) if ensemble else (SEED,)
    k0, key = key, key + TAG
    for name in COLLECTIONS:
        todo = [m for m in (f"head_{key}", f"full_B_{key}", f"full_D_{key}") + ((f"ens_{key}",) if ensemble else ()) if not done(m, name)]
        if not todo:
            continue
        cand, pairs = load_pool(name)
        mD, mB = load_model(k0, "D", SEED, folder), load_model(k0, "B", SEED, folder)
        t0 = time.time(); detD, _ = R.score(mD, pairs); t_det = time.time() - t0
        detB, _ = R.score(mB, pairs)
        if f"head_{key}" in todo:
            t0 = time.time(); _, S = R.score(mB, pairs, T=T, seed=11)
            write(f"head_{key}", name, cand, detD, S, time.time() - t0, {"ce_deterministic_B": detB})
        if f"full_B_{key}" in todo:
            t0 = time.time(); S = full_network(mB, pairs); write(f"full_B_{key}", name, cand, detB, S, time.time() - t0)
        if f"full_D_{key}" in todo:
            t0 = time.time(); S = full_network(mD, pairs); write(f"full_D_{key}", name, cand, detD, S, time.time() - t0)
        if f"ens_{key}" in todo:
            t0 = time.time(); members = [detD] + [R.score(load_model(k0, "D", s, folder), pairs)[0] for s in seeds[1:]]
            M = np.stack(members)
            write(f"ens_{key}", name, cand, detD, M, time.time() - t0, {f"ce_det_s{s}": m for s, m in zip(seeds, members)})
        with open(OUT / "cost.jsonl", "a") as f:
            f.write(json.dumps({"method": f"deterministic_{key}", "collection": name, "pairs": len(cand), "seconds": round(t_det, 1),
                                "device": torch.cuda.get_device_name(0)}) + "\n")
    say("SCORE14_DONE", key)


@torch.no_grad()
def latency():
    """Milliseconds per pair of one deterministic pass, 150 head samples and 150 whole-network passes, on an idle GPU."""
    _, pairs = load_pool("webis-touche2020"); sub = pairs[:1024]
    encs = [{k: v.to(R.DEV) for k, v in R.tok_pairs([x[0] for x in sub[i:i + 512]], [x[1] for x in sub[i:i + 512]]).items()} for i in range(0, 1024, 512)]

    def timed(fn, reps):
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize(); t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        return 1000 * float(np.median(ts)) / len(sub)

    res = {"device": torch.cuda.get_device_name(0), "pairs": len(sub), "batch": 512, "samples": T, "bf16_encoder": bool(R.AMP)}
    for key, folder in (("l2", B93 / "ckpt"), ("l4", B93 / "ckpt_l4"), ("l8", NEWCK), ("base", NEWCK)):
        if not (Path(folder) / f"bert-{key}-B-s1.pt").exists():
            continue
        m = load_model(key, "B", 1, folder)

        def det():
            for e in encs: m.head(m.encode(e), sample=False)

        def head():
            for e in encs:
                h = m.encode(e)
                for _ in range(T): m.head(h, sample=True)

        def full():
            m.train()
            for e in encs:
                for _ in range(T): m.head(m.encode(e), sample=True)
            m.eval()

        det(); r = {"deterministic_ms": timed(det, 3), "head_150_ms": timed(head, 3), "full_150_ms": timed(full, 1)}
        r["head_x"] = r["head_150_ms"] / r["deterministic_ms"]; r["full_x"] = r["full_150_ms"] / r["deterministic_ms"]
        res[key] = r; say("latency", key, json.dumps({k: round(v, 4) for k, v in r.items()}))
    json.dump(res, open(OUT / "latency.json", "w"), indent=1)
    say("LATENCY_DONE")


def train(key, max_hours):
    """Pilot of 300 steps, then models D and B of seed 1 with the unchanged training of the replication."""
    table = R.triples_table()
    steps = R.STEPS
    R.STEPS, R.args.pilot = 300, 300
    t0 = time.time(); R.train(key, "B", 1, table); rate = 300 / (time.time() - t0)
    R.STEPS, R.args.pilot = steps, 0
    hours = 2 * steps / rate / 3600
    say(f"pilot {key}: {rate:.2f} steps per second with the data loader warm-up included, about {hours:.1f} h for D and B")
    if hours > max_hours:
        say("TRAIN_SKIPPED", key, f"(more than {max_hours} h)"); return
    for kind in ("D", "B"):
        _, meta = R.train(key, kind, 1, table)
        say("trained", key, kind, json.dumps(meta)[:400])
    say("TRAIN_DONE", key)


def score_new(key):
    """Head-only scores of a newly trained pair on MS MARCO dev, TREC DL 2019 and 2020 and the fourteen collections."""
    mD, mB = load_model(key, "D", 1, NEWCK), load_model(key, "B", 1, NEWCK)
    dev = R.dev_subset(10 ** 9)
    if dev is not None:
        cand, pairs = dev
        res = {}
        for kind, model in (("D", mD), ("B", mB)):
            det, _ = R.score(model, pairs); res[kind] = float(R.mrr_at(cand, det, 10).mean())
        res["BM25"] = float(R.mrr_at(cand, -cand["rank"].to_numpy(float), 10).mean())
        json.dump({"key": key, "queries": int(cand["query_id"].nunique()), "mrr10": res}, open(OUT / f"msmarco_dev_{key}.json", "w"))
        say(f"MS MARCO dev {key}: MRR@10 D {res['D']:.4f}, B deterministic {res['B']:.4f}, BM25 {res['BM25']:.4f}")
    pools = [("trecdl19", lambda: dl_pool(19)), ("trecdl20", lambda: dl_pool(20))] + [(n, (lambda n=n: load_pool(n))) for n in COLLECTIONS]
    for name, get in pools:
        if done(f"head_{key}", name):
            continue
        cand, pairs = get()
        detD, _ = R.score(mD, pairs); detB, _ = R.score(mB, pairs)
        t0 = time.time(); _, S = R.score(mB, pairs, T=T, seed=11)
        write(f"head_{key}", name, cand, detD, S, time.time() - t0, {"ce_deterministic_B": detB})
    say("SCORE_NEW_DONE", key)


if __name__ == "__main__":
    if STAGE == "gate":
        gate()
    elif STAGE == "score14":
        score14(ARGS[0] if ARGS else "l2")
    elif STAGE == "train":
        train(ARGS[0], float(ARGS[1]) if len(ARGS) > 1 else 12.0)
    elif STAGE == "score_new":
        score_new(ARGS[0])
    elif STAGE == "latency":
        latency()
