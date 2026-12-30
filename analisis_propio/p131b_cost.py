"""Cost of every signal on one card, with the Laplace block corrected (plan: ``p131b_NOTA_2026-12-25.md``).

Replaces ``p131_cost.py`` before any measurement was taken with it.  The reader blocks and the clock are those
of ``p131_cost.py``, imported unchanged.  The re-ranker blocks differ in three ways: the Laplace block uses the
real posterior of ``p105b_laplace_posterior.py`` (unit weights, prior precision 1) instead of an identity
matrix; its text is tokenized before the clock starts, as in the deterministic and dropout blocks; and the
quadratic form is computed with matrix products.  The standard deviations obtained are compared with the
stored ones, the construction of the posterior is timed apart, and three blocks are repeated one question at a
time.

Usage: python p131b_cost.py [output json]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

if len(sys.argv) < 2:
    sys.argv.append(str(Path.home() / "replica_cohen" / "p131" / "cost_b.json"))
import p131_cost as C  # noqa: E402

R, P99, RES, H, N, REPS, DATA, say, timed, save = C.R, C.P99, C.RES, C.H, C.N, C.REPS, C.DATA, C.say, C.timed, C.save
LAPLACE = "last-layer Laplace on the first passages"


def order_of(pairs):
    """Order in which ``p131_cost.batches`` places the pairs: by passage length."""
    return sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))


@torch.no_grad()
def features(model, B):
    """One deterministic pass over tokenized batches that keeps the input of the last linear layer."""
    last = [m for m in model.modules() if isinstance(m, torch.nn.Linear) and m.out_features == 1][-1]; kept, out = [], []
    hook = last.register_forward_pre_hook(lambda module, args: kept.append(args[0].float().cpu().numpy()))
    for b in B:
        kept.clear()
        with torch.autocast("cuda", dtype=torch.float16):
            model(**b).logits.float().cpu()
        out.append(kept[0].reshape(len(b["input_ids"]), -1))
    hook.remove()
    return np.concatenate(out)


def variance(F, Hinv):
    """Diagonal of X H^-1 X' with a constant column appended to the features, by matrix products."""
    X = np.column_stack([F.astype("float64"), np.ones(len(F))])
    return ((X @ Hinv) * X).sum(1)


def posterior(tag):
    """Inverse of X'X + I over the training pairs of ``p105``: the unit-weight posterior with prior precision 1."""
    T = np.load(H / "b93" / "laplace" / tag / "train_features.npy").astype("float64"); X = np.column_stack([T, np.ones(len(T))])
    return np.linalg.inv(X.T @ X + np.eye(X.shape[1])), len(T)


def reranker(tag):
    import pandas as pd
    t0 = time.perf_counter(); tok, model = P99.load_model(tag); C.sync(); RES["blocks"][f"{tag}: load"] = {"seconds": time.perf_counter() - t0}
    plan = json.load(open(H / f"p98_{tag}" / DATA / "plan.json"))["queries"][:N]; qids = [q["qid"] for q in plan]; bs = P99.MODELS[tag][2]
    first = {(q["qid"], d) for q in plan for d in q["docs"]}
    stored = pd.read_csv(H / "ood2" / f"out_{tag}" / f"{DATA}_s1_candidates.csv", dtype={"query_id": str, "doc_name": str})
    top = stored[stored.query_id.isin(qids)].sort_values(["query_id", "ce_deterministic", "cand_rank_bm25"], ascending=[True, False, True], kind="stable").groupby("query_id", sort=False).head(P99.KEEP)
    cand200, pairs200 = P99.load_pool(DATA, set(zip(stored[stored.query_id.isin(qids)].query_id, stored[stored.query_id.isin(qids)].doc_name)))
    cand11, pairs11 = P99.load_pool(DATA, set(zip(top.query_id, top.doc_name)) | first)
    say(f"{tag}: {len(pairs200)} pairs of the 200 candidates, {len(pairs11)} pairs of the first passages, {N} questions")
    B200, t200 = C.batches(tok, pairs200, bs); B11, t11 = C.batches(tok, pairs11, bs)
    RES["blocks"][f"{tag}: tokenization of the 200 candidates"] = {"seconds_per_question": t200 / N}; RES["blocks"][f"{tag}: tokenization of the first passages"] = {"seconds_per_question": t11 / N}
    timed(f"{tag}: deterministic score of the 200 candidates", lambda: C.forward(model, B200, 1, False), N)
    timed(f"{tag}: deterministic score of the first passages", lambda: C.forward(model, B11, 1, False), N)
    for passes in (10, 30, 150):
        timed(f"{tag}: dropout, {passes} passes on the first passages", lambda: C.forward(model, B11, passes, True), N, reps=REPS if passes < 150 else 3)

    t0 = time.perf_counter(); Hinv, n_train = posterior(tag)
    RES["blocks"][f"{tag}: Laplace, posterior built from the stored training features (once, CPU)"] = {"seconds": time.perf_counter() - t0, "training_pairs": n_train, "parameters": len(Hinv)}
    say(f"{tag}: posterior of {len(Hinv)} parameters from {n_train} training pairs in {time.perf_counter() - t0:.1f} s (once; the pass that stored those features is not included)")
    kept = {}

    def laplace():
        kept["F"] = features(model, B11); kept["var"] = variance(kept["F"], Hinv)
    timed(f"{tag}: {LAPLACE}", laplace, N)
    timed(f"{tag}: quadratic form of the Laplace alone (CPU)", lambda: variance(kept["F"], Hinv), N)
    ref = pd.read_csv(H / "b93" / "out_public" / f"rag_laplace_{tag}" / f"{DATA}_candidates.csv", dtype={"query_id": str, "doc_name": str}, usecols=["query_id", "doc_name", "sigma_unit_tau1"])
    got = cand11.iloc[order_of(pairs11)][["query_id", "doc_name"]].astype(str).assign(sigma=np.sqrt(np.maximum(kept["var"], 0))).merge(ref, on=["query_id", "doc_name"])
    gate = {"pairs": int(len(got)), "of": int(len(pairs11)), "largest_absolute_difference": float(np.abs(got.sigma - got.sigma_unit_tau1).max()) if len(got) else None,
            "median_stored_sigma": float(got.sigma_unit_tau1.median()) if len(got) else None}
    RES["blocks"][f"{tag}: Laplace, agreement with the stored standard deviations"] = gate; say(f"GATE {tag}: {gate}"); save()

    cut = lambda cand, pairs: [[pairs[i] for i in np.flatnonzero(cand["query_id"].astype(str).to_numpy() == q)] for q in qids]
    Q200 = [b for p in cut(cand200, pairs200) if p for b in C.batches(tok, p, bs)[0]]; Q11 = [b for p in cut(cand11, pairs11) if p for b in C.batches(tok, p, bs)[0]]
    timed(f"{tag}: one question at a time, deterministic score of the 200 candidates", lambda: C.forward(model, Q200, 1, False), N)
    timed(f"{tag}: one question at a time, deterministic score of the first passages", lambda: C.forward(model, Q11, 1, False), N)
    timed(f"{tag}: one question at a time, {LAPLACE}", lambda: [variance(features(model, [b]), Hinv) for b in Q11], N)
    del model; torch.cuda.empty_cache()


def main():
    RES["device"] = torch.cuda.get_device_name(0); RES["questions"] = N; RES["script"] = "p131b_cost.py"
    say(f"cost on {RES['device']}; {N} questions of {DATA}; {REPS} repetitions")
    jobs = [("minilm6", lambda: reranker("minilm6")), ("bgem3", lambda: reranker("bgem3")), ("qwen7b", lambda: C.reader("qwen7b", "Qwen/Qwen2.5-7B-Instruct")), ("phi35", lambda: C.reader("phi35", "microsoft/Phi-3.5-mini-instruct"))]
    only = os.environ.get("P131_ONLY", "").split(",") if os.environ.get("P131_ONLY") else None
    for name, job in jobs:
        if only and name not in only:
            continue
        try:
            job()
        except Exception:
            RES["errors"][name] = C.traceback.format_exc()[-1500:]; say(f"{name} FAILED: {RES['errors'][name][-300:]}")
        save()
    B = RES["blocks"]; g = lambda n: B.get(n, {}).get("seconds_per_question")
    for rr in ("minilm6", "bgem3"):
        base = g(f"{rr}: deterministic score of the 200 candidates"); call = g("qwen7b: generation, 5 passages")
        for n in [f"{rr}: dropout, {p} passes on the first passages" for p in (10, 30, 150)] + [f"{rr}: {LAPLACE}"]:
            if g(n) and base:
                say(f"RATIO {n}: {g(n) / base:.2f} of the deterministic re-ranking of the 200 candidates" + (f"; {g(n) / call:.3f} of one call to the reader (Qwen2.5-7B, 5 passages)" if call else ""))
    for rd in ("qwen7b", "phi35"):
        for k in (5, 10):
            a, b = g(f"{rd}: confidence by a second pass, {k} passages"), g(f"{rd}: generation, {k} passages")
            if a and b:
                say(f"RATIO {rd} k{k}: the second pass costs {a / b:.3f} of the generation; generation with logits {g(f'{rd}: generation that returns the logits, {k} passages') / b:.3f} of plain generation")
    say("COST_DONE" if not RES["errors"] else f"COST_DONE_WITH_ERRORS {list(RES['errors'])}")


if __name__ == "__main__":
    main()
