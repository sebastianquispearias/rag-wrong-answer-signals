"""BM25 pools of two question-answering collections on the Wikipedia passages of DPR (plan: ``p110_NOTA_2026-12-23.md``).

The output has the format of ``colab/beir_pools.py`` (``pool_top200.jsonl``, ``queries.json``, ``qid_map.json``,
``qrels.csv``, ``meta.json``), so that the scripts that score a pool read it unchanged.  Two things differ: the
relevance label is not a human judgment but "the passage contains one of the reference answers" (grade 2), and
``gold.json`` keeps the reference answers of every question.  Every row of the pool also carries the title and the
body of the passage apart, for the prompt of the reader.

Usage (Pyserini environment): python p110_pools.py build <output directory> [triviaqa] [popqa]
                              python p110_pools.py gate <existing pool directory of nq with text>
"""
import ast
import csv
import json
import random
import re
import string
import sys
import time
from pathlib import Path

from pyserini.search import get_topics
from pyserini.search.lucene import LuceneSearcher

DEPTH, SAMPLE, SEED, INDEX = 200, 3000, 110, "wikipedia-dpr-100w"


def norm(s):
    """The normalization of ``p34_rag_answers.norm``: lower case, no punctuation, no articles, single spaces."""
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def trivia():
    """Questions and answer aliases; the topics file stores the list of aliases as its printed form."""
    out = {}
    for q, v in get_topics("dpr-trivia-test").items():
        a = v["answers"]; a = ast.literal_eval(a) if isinstance(a, str) else a
        out[str(q)] = (v["title"], [str(x) for x in a])
    return out


def popqa():
    import pandas as pd
    from huggingface_hub import hf_hub_download
    d = pd.read_csv(hf_hub_download("akariasai/PopQA", "test.tsv", repo_type="dataset"), sep="\t")
    return {str(i): (str(q), [str(a) for a in json.loads(a)]) for i, q, a in zip(d["id"], d["question"], d["possible_answers"])}


def title_body(doc):
    """Title and body of a passage of the index, whose contents are the quoted title, a line break and the text."""
    j = json.loads(doc.raw()); c = str(j.get("contents") or j.get("text") or "")
    title, _, body = c.partition("\n")
    return (title.strip().strip('"'), body.strip()) if body else ("", c.strip())


def search(index, questions, qids):
    s = LuceneSearcher.from_prebuilt_index(index); s.set_bm25(0.9, 0.4)
    return s, s.batch_search([questions[q][0] for q in qids], qids, k=DEPTH + 1, threads=8)


def build(name, out):
    t0 = time.time(); out.mkdir(parents=True, exist_ok=True)
    questions = {"triviaqa": trivia, "popqa": popqa}[name](); total = len(questions)
    qids = sorted(random.Random(SEED).sample(sorted(questions), SAMPLE)); s, hits = search(INDEX, questions, qids)
    rows, kept, short, labels = [], [], 0, {}
    for q in qids:
        lst = hits[q][:DEPTH]
        if len(lst) < DEPTH:
            short += 1; continue
        kept.append(q); new = str(len(kept)); gold = [g for g in (norm(a) for a in questions[q][1]) if g]
        for rank, h in enumerate(lst, 1):
            title, body = title_body(s.doc(h.docid)); text = f"{title} {body}".strip(); padded = f" {norm(text)} "
            labels[(new, h.docid)] = 2 * int(any(f" {g} " in padded for g in gold))
            rows.append({"query_id": new, "rank": rank, "pid": h.docid, "score": float(h.score), "text": text, "title": title, "body": body})
    assert rows and all(r["text"] for r in rows), "passages without text"
    with open(out / f"pool_top{DEPTH}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    new_id = {q: str(i) for i, q in enumerate(kept, 1)}
    json.dump({new_id[q]: questions[q][0] for q in kept}, open(out / "queries.json", "w"), indent=1)
    json.dump({new_id[q]: q for q in kept}, open(out / "qid_map.json", "w"), indent=1)
    json.dump({new_id[q]: questions[q][1] for q in kept}, open(out / "gold.json", "w"), indent=1)
    with open(out / "qrels.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["query_id", "doc_name", "rel"])
        for (q, d), r in labels.items():
            w.writerow([q, d, r])
    with_answer = len({q for (q, d), r in labels.items() if r})
    meta = {"collection": name, "index": INDEX, "questions_total": total, "sample": SAMPLE, "seed": SEED, "bm25": {"k1": 0.9, "b": 0.4}, "depth": DEPTH,
            "queries_kept": len(kept), "dropped_fewer_hits": short, "queries_with_an_answer_in_the_pool": with_answer,
            "relevance": "grade 2 when the normalized passage contains a normalized reference answer as whole words", "pairs": len(rows),
            "minutes": round((time.time() - t0) / 60, 2)}
    json.dump(meta, open(out / "meta.json", "w"), indent=1); print(json.dumps(meta), flush=True)


def gate(old):
    """The search of this file on 50 questions of Natural Questions against the pool written by ``colab/beir_pools.py``."""
    queries = json.load(open(old / "queries.json")); qids = sorted(queries, key=int)[:50]; stored = {q: [] for q in qids}
    for line in open(old / "pool_top200.jsonl"):
        r = json.loads(line)
        if r["query_id"] in stored:
            stored[r["query_id"]].append(r["pid"])
    original = json.load(open(old / "qid_map.json")); _, hits = search("beir-v1.0.0-nq.flat", {q: (queries[q], []) for q in qids}, qids)
    same = sum([h.docid for h in hits[q] if h.docid != original[q]][:DEPTH] == stored[q] for q in qids)
    print(f"GATE {'PASSED' if same == len(qids) else 'FAILED'}: {same} of {len(qids)} questions with the same 200 passages in the same order", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "gate":
        gate(Path(sys.argv[2]))
    else:
        for name in (sys.argv[3:] or ["triviaqa", "popqa"]):
            if (Path(sys.argv[2]) / name / "meta.json").exists():
                print("already built:", name, flush=True); continue
            build(name, Path(sys.argv[2]) / name)
