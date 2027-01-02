"""BM25 pool of DeclineCraft in the format of ``p110_pools.py`` (plan: ``p152_NOTA_2026-12-27.md``).

Usage (Pyserini environment): python p152_pools.py <directory with questions.jsonl, references.jsonl and c_pre.jsonl> <output directory of the pool>
"""
import ast
import csv
import json
import subprocess
import sys
from pathlib import Path

from pyserini.search.lucene import LuceneSearcher

DEPTH = 200
SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); docs, index = SRC / "bm25_docs", SRC / "bm25_index"; C = {}
    for line in open(SRC / "c_pre.jsonl"):
        c = json.loads(line); body = c["text"].split("\n", 1)[1] if c["text"].startswith("[Page:") and "\n" in c["text"] else c["text"]; C[c["chunk_id"]] = (c["title"], body.strip())
    if not index.exists():
        docs.mkdir(exist_ok=True)
        with open(docs / "docs.jsonl", "w") as f:
            for i, (t, b) in C.items():
                f.write(json.dumps({"id": i, "contents": f"{t}\n{b}"}) + "\n")
        subprocess.run([sys.executable, "-m", "pyserini.index.lucene", "--collection", "JsonCollection", "--input", str(docs), "--index", str(index), "--generator", "DefaultLuceneDocumentGenerator", "--threads", "4", "--storeRaw"], check=True)
    Q = [json.loads(l) for l in open(SRC / "questions.jsonl")]; R = {r["id"]: r["reference_answer"] for r in map(json.loads, open(SRC / "references.jsonl"))}
    s = LuceneSearcher(str(index)); s.set_bm25(0.9, 0.4); hits = s.batch_search([q["question"] for q in Q], [q["id"] for q in Q], k=DEPTH, threads=8)
    assert all(len(hits[q["id"]]) == DEPTH for q in Q), "every question must have 200 passages"
    new = {q["id"]: str(i) for i, q in enumerate(Q, 1)}; target = {q["id"]: set(ast.literal_eval(q["target_chunk_ids"]) if isinstance(q["target_chunk_ids"], str) else q["target_chunk_ids"]) if str(q["answerable"]) == "True" else set() for q in Q}
    with open(OUT / f"pool_top{DEPTH}.jsonl", "w") as f, open(OUT / "qrels.csv", "w", newline="") as g:
        w = csv.writer(g); w.writerow(["query_id", "doc_name", "rel"])
        for q in Q:
            for rank, h in enumerate(hits[q["id"]], 1):
                t, b = C[h.docid]; f.write(json.dumps({"query_id": new[q["id"]], "rank": rank, "pid": h.docid, "score": float(h.score), "text": f"{t} {b}".strip(), "title": t, "body": b}) + "\n")
                w.writerow([new[q["id"]], h.docid, 2 * int(h.docid in target[q["id"]])])
    json.dump({new[q["id"]]: q["question"] for q in Q}, open(OUT / "queries.json", "w"), indent=1); json.dump({new[q["id"]]: q["id"] for q in Q}, open(OUT / "qid_map.json", "w"), indent=1)
    json.dump({new[q["id"]]: [R[q["id"]]] for q in Q}, open(OUT / "gold.json", "w"), indent=1); json.dump({new[q["id"]]: str(q["answerable"]) == "True" for q in Q}, open(OUT / "answerable.json", "w"), indent=1)
    found = sum(any(h.docid in target[q["id"]] for h in hits[q["id"]]) for q in Q if target[q["id"]]); top10 = sum(any(h.docid in target[q["id"]] for h in hits[q["id"]][:10]) for q in Q if target[q["id"]])
    meta = {"collection": "declinecraft", "source": "huggingface.co/datasets/AtharvaT/DeclineCraft (CC BY-NC-SA 3.0)", "chunks": len(C), "bm25": {"k1": 0.9, "b": 0.4}, "depth": DEPTH, "queries_kept": len(Q),
            "answerable": sum(bool(t) for t in target.values()), "unanswerable": sum(not t for t in target.values()), "answerable_with_a_target_chunk_in_the_pool": found, "answerable_with_a_target_chunk_in_the_first_ten_of_bm25": top10,
            "relevance": "grade 2 when the passage is one of the target chunks of an answerable question", "pairs": DEPTH * len(Q)}
    json.dump(meta, open(OUT / "meta.json", "w"), indent=1); print(json.dumps(meta), flush=True); print("POOLS_DONE", flush=True)
