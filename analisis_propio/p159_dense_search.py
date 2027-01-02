"""Dense search of the questions of ``p110`` on the Wikipedia passages of DPR (plan: ``p159_NOTA_2026-12-27.md``).

Runs on the server, where the index fits in memory.  The questions are those of the pools of ``p110``
(``B93/pools14/<collection>/queries.json``); they are encoded with the question encoder of DPR trained on several
collections and searched by exact inner product in the passage vectors of the index of Pyserini
``wikipedia-dpr-100w.dpr-multi`` (the files ``index`` and ``docid`` of its archive).  One line per question is
written with the identifiers and scores of the first passages; the texts are added on the laptop by
``p159_pools.py``.

Usage: python p159_dense_search.py encode | search <folder of the index>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

B93 = Path(os.environ.get("B93", str(Path.home() / "replica_cohen" / "b93")))
OUT = B93 / "p159"
COLLECTIONS, DEPTH, ENCODER = ("triviaqa", "popqa"), 1000, "facebook/dpr-question_encoder-multiset-base"


def encode():
    """Vectors of the questions (pooled output of the encoder, as ``pyserini.encode.DprQueryEncoder``)."""
    import torch
    from transformers import DPRQuestionEncoder, DPRQuestionEncoderTokenizer
    tok = DPRQuestionEncoderTokenizer.from_pretrained(ENCODER); model = DPRQuestionEncoder.from_pretrained(ENCODER).eval(); OUT.mkdir(parents=True, exist_ok=True)
    for name in COLLECTIONS:
        queries = json.load(open(B93 / "pools14" / name / "queries.json")); ids = sorted(queries, key=int); vec = []
        with torch.no_grad():
            for q in ids:
                vec.append(model(**tok(queries[q], return_tensors="pt")).pooler_output[0].numpy())
        np.savez(OUT / f"questions_{name}.npz", ids=np.array(ids), vectors=np.stack(vec).astype("float32"))
        print(f"{name}: {len(ids)} questions encoded, dimension {len(vec[0])}", flush=True)
    print("ENCODE_DONE", flush=True)


def search(folder):
    import faiss
    folder = Path(folder); index = faiss.read_index(str(folder / "index")); docid = [line.rstrip("\n") for line in open(folder / "docid")]
    assert index.ntotal == len(docid), "one identifier per vector"
    print(f"index with {index.ntotal} passages of dimension {index.d}", flush=True)
    for name in COLLECTIONS:
        z = np.load(OUT / f"questions_{name}.npz"); D, I = index.search(z["vectors"], DEPTH)
        with open(OUT / f"dense_top{DEPTH}_{name}.jsonl", "w") as f:
            for q, d, i in zip(z["ids"], D, I):
                f.write(json.dumps({"query_id": str(q), "pid": [docid[j] for j in i], "score": [round(float(x), 4) for x in d]}) + "\n")
        print(f"{name}: {len(z['ids'])} questions searched, first {DEPTH} passages each", flush=True)
    print("SEARCH_DONE", flush=True)


if __name__ == "__main__":
    {"encode": encode, "search": lambda: search(sys.argv[2])}[sys.argv[1]]()
