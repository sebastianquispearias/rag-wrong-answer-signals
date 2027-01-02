"""Scores, plan and texts of the two collections of ``p110_NOTA_2026-12-23.md`` on the server.

The pools written by ``p110_pools.py`` are read from ``B93/pools14/<collection>/`` with the functions of
``p99_public_rerankers_dropout.py``, which is imported and not modified.  Three stages, one re-ranker at a time:

    det   deterministic score of the 200 passages of every question, in the file and format that the plan and the
          reports read (``~/replica_cohen/ood2/out_<re-ranker>/<collection>_s1_candidates.csv``);
    plan  the first ten passages of every question under that score, with the reference answers and the texts, in
          ``~/replica_cohen/p98_<re-ranker>/<collection>/`` (``plan.json`` and ``texts.json``); no question is
          left out; the readers are then run with ``p101_rag_answers_public.py`` and ``p104_second_reader.py``;
    rag   the eleven first passages with dropout left active, as the stage ``rag`` of ``p99`` does for the two
          earlier collections, with the same gate on the deterministic score.

Usage: python p110_server.py det|plan|rag <minilm6|bgem3> [collection ...]
"""
import json
import sys
import time

import numpy as np
import pandas as pd

STAGE, TAG, NAMES = sys.argv[1], sys.argv[2], sys.argv[3:] or ["triviaqa", "popqa"]
import p99_public_rerankers_dropout as P  # noqa: E402

H = P.H


def stored(name):
    return H / "ood2" / f"out_{TAG}" / f"{name}_s1_candidates.csv"


def det():
    tok, model = P.load_model(TAG)
    for name in NAMES:
        if stored(name).exists():
            continue
        cand, pairs = P.load_pool(name); t0 = time.time(); score, _ = P.score(tok, model, pairs, 0, P.MODELS[TAG][2])
        stored(name).parent.mkdir(parents=True, exist_ok=True)
        cand.assign(ce_deterministic=score, ce_mu=score, ce_sigma=0.0).to_csv(stored(name), index=False)
        P.say(f"wrote {stored(name).name} for {TAG}: {len(cand)} pairs, {time.time() - t0:.0f} s")
    P.say("DET_DONE", TAG)


def plan():
    for name in NAMES:
        pool = P.B93 / "pools14" / name; cand = pd.read_csv(stored(name), dtype={"query_id": str, "doc_name": str})
        queries, gold, Q = json.load(open(pool / "queries.json")), json.load(open(pool / "gold.json")), []
        for q, g in cand.groupby("query_id", sort=False):
            s = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -s))
            Q.append({"qid": q, "question": queries[q], "gold": gold[q], "docs": list(g["doc_name"].to_numpy()[o][:10])})
        assert len(Q) == len(queries) and all(q["gold"] for q in Q), "every question of the pool must be in the plan with its answers"
        need, T = {(q["qid"], d) for q in Q for d in q["docs"]}, {}
        for line in open(pool / "pool_top200.jsonl"):
            r = json.loads(line)
            if (str(r["query_id"]), str(r["pid"])) in need:
                T[str(r["pid"])] = {"title": r["title"], "text": r["body"]}
        W = H / f"p98_{TAG}" / name; W.mkdir(parents=True, exist_ok=True)
        assert {d for q in Q for d in q["docs"]} <= set(T); json.dump({"queries": Q}, open(W / "plan.json", "w")); json.dump(T, open(W / "texts.json", "w"))
        P.say(f"PLAN {TAG} {name}: {len(Q)} questions, {len(T)} distinct passages; a relevant passage among the first ten in {np.mean([cand[(cand.query_id == q['qid']) & cand.doc_name.isin(q['docs'])]['rel'].max() >= 1 for q in Q[:500]]):.3f} of the first 500 questions")
    P.say("PLAN_DONE", TAG)


def rag():
    tok, model = P.load_model(TAG)
    for name in NAMES:
        if (P.OUT / f"rag_{TAG}" / f"{name}_candidates.csv").exists():
            continue
        old = pd.read_csv(stored(name), dtype={"query_id": str, "doc_name": str})
        top = old.sort_values(["query_id", "ce_deterministic", "cand_rank_bm25"], ascending=[True, False, True], kind="stable").groupby("query_id", sort=False).head(P.KEEP)
        cand, pairs = P.load_pool(name, set(zip(top["query_id"], top["doc_name"]))); t0 = time.time(); score, S = P.score(tok, model, pairs, P.MODELS[TAG][1], P.MODELS[TAG][2])
        m = cand.assign(new=score).merge(old[["query_id", "doc_name", "ce_deterministic"]], on=["query_id", "doc_name"])
        diff, corr = float(np.abs(m["new"] - m["ce_deterministic"]).max()), float(np.corrcoef(m["new"], m["ce_deterministic"])[0, 1])
        P.say(f"GATE {TAG} {name}: {len(m)} of {len(cand)} passages matched; deterministic score against the stored one, largest absolute difference {diff:.3g}, correlation {corr:.6f}")
        assert len(m) == len(cand) == len(top) and corr > 0.9999, "the deterministic scores must reproduce the stored ones"
        P.write(f"rag_{TAG}", name, cand, score, S, time.time() - t0)
    P.say("RAG_DONE", TAG)


if __name__ == "__main__":
    {"det": det, "plan": plan, "rag": rag}[STAGE]()
