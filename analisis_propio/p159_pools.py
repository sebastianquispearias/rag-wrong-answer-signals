"""Pools of 200 passages from the dense search and from its fusion with BM25 (plan: ``p159_NOTA_2026-12-27.md``).

The dense lists come from ``p159_dense_search.py`` (one line per question with the first 1,000 passages).  The
texts, the label "the passage contains a reference answer" and the files written are those of
``p110_pools.py``, whose functions are imported and not modified.  The questions keep the identifiers of the
pools of ``p110``.  ``gate`` checks that the BM25 side of the fusion, cut at 200, is the pool of ``p110``.

Usage (Pyserini environment): python p159_pools.py <folder with the pools of p110> <folder with the dense lists> [gate]
"""
import csv
import json
import sys
import time
from pathlib import Path

import p110_pools as B

POOLS, DENSE = Path(sys.argv[1]), Path(sys.argv[2])
DEPTH, DEEP, RRF = B.DEPTH, 1000, 60


def bm25(name, deep):
    queries = json.load(open(POOLS / name / "queries.json")); ids = sorted(queries, key=int)
    s = B.LuceneSearcher.from_prebuilt_index(B.INDEX); s.set_bm25(0.9, 0.4)
    hits = s.batch_search([queries[q] for q in ids], ids, k=deep, threads=8)
    return s, ids, {q: [h.docid for h in hits[q]] for q in ids}


def dense(name):
    return {r["query_id"]: list(zip(r["pid"], r["score"])) for r in map(json.loads, open(DENSE / f"dense_top{DEEP}_{name}.jsonl"))}


def fusion(a, b):
    """Reciprocal rank fusion of two lists of identifiers; ties broken by the identifier."""
    score = {}
    for lst in (a, b):
        for rank, d in enumerate(lst, 1):
            score[d] = score.get(d, 0.0) + 1.0 / (RRF + rank)
    return sorted(score.items(), key=lambda t: (-t[1], t[0]))


def write(name, kind, s, ids, lists):
    t0 = time.time(); out = POOLS / f"{name}_{kind}"; out.mkdir(parents=True, exist_ok=True); gold = json.load(open(POOLS / name / "gold.json")); rows, labels = [], {}
    for q in ids:
        assert len(lists[q]) >= DEPTH, "fewer than 200 passages"
        answers = [g for g in (B.norm(a) for a in gold[q]) if g]
        for rank, (d, sc) in enumerate(lists[q][:DEPTH], 1):
            title, body = B.title_body(s.doc(d)); text = f"{title} {body}".strip(); padded = f" {B.norm(text)} "
            labels[(q, d)] = 2 * int(any(f" {g} " in padded for g in answers))
            rows.append({"query_id": q, "rank": rank, "pid": d, "score": float(sc), "text": text, "title": title, "body": body})
    assert all(r["text"] for r in rows), "passages without text"
    with open(out / f"pool_top{DEPTH}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for file in ("queries.json", "qid_map.json", "gold.json"):
        (out / file).write_text((POOLS / name / file).read_text())
    with open(out / "qrels.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["query_id", "doc_name", "rel"])
        for (q, d), r in labels.items():
            w.writerow([q, d, r])
    old = {json.loads(line)["query_id"] + "\t" + json.loads(line)["pid"] for line in open(POOLS / name / f"pool_top{DEPTH}.jsonl")}
    meta = {"collection": f"{name}_{kind}", "index": B.INDEX, "first_stage": kind, "questions": "those of the pool of p110, same identifiers", "depth": DEPTH,
            "queries_kept": len(ids), "queries_with_an_answer_in_the_pool": len({q for (q, d), r in labels.items() if r}),
            "share_of_pairs_also_in_the_bm25_pool": round(sum(f"{r['query_id']}\t{r['pid']}" in old for r in rows) / len(rows), 4), "pairs": len(rows),
            "score": "inner product of DPR" if kind == "dense" else f"reciprocal rank fusion, constant {RRF}, of the first {DEEP} of BM25 and of DPR",
            "minutes": round((time.time() - t0) / 60, 2)}
    json.dump(meta, open(out / "meta.json", "w"), indent=1); print(json.dumps(meta), flush=True)


def gate():
    ok = True
    for name in ("triviaqa", "popqa"):
        stored = {}
        for line in open(POOLS / name / f"pool_top{DEPTH}.jsonl"):
            r = json.loads(line); stored.setdefault(r["query_id"], []).append(r["pid"])
        _, ids, lists = bm25(name, DEPTH); same = sum(lists[q] == stored[q] for q in ids); ok &= same == len(ids) == len(stored)
        print(f"{name}: {same} of {len(ids)} questions with the same 200 passages of BM25 in the same order as the pool of p110", flush=True)
    print("GATE PASSED" if ok else "GATE FAILED", flush=True)


if __name__ == "__main__":
    if sys.argv[3:] == ["gate"]:
        gate(); sys.exit()
    for name in ("triviaqa", "popqa"):
        s, ids, lex = bm25(name, DEEP); den = dense(name); assert set(den) == set(ids), "the dense lists must cover the questions of the pool"
        write(name, "dense", s, ids, den)
        write(name, "hybrid", s, ids, {q: fusion(lex[q], [d for d, _ in den[q]]) for q in ids})
    print("POOLS_DONE", flush=True)
