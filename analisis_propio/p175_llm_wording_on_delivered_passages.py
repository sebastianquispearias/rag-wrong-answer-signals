"""The five wordings of the language-model re-ranker of ``p108`` on the delivered passages of the answer study (plan: ``p175_NOTA_2026-12-30.md``).

Usage (B93 = directory with pools14): python p175_llm_wording_on_delivered_passages.py [collection ...]

For each collection and each re-ranker of the answer study, the eleven first passages of every question, read from
``rag_<re-ranker>/<collection>_candidates.csv``, are scored with the function, the model and the wordings of ``p108``. A pair
selected by both re-rankers is scored once. Output: ``rag_llm_qwen7b_<re-ranker>/<collection>_candidates.csv`` with the five
scores, their mean (``ce_mu``) and their standard deviation (``ce_sigma``).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

argv, sys.argv = sys.argv, sys.argv[:1]
import p108_llm_reranker as L  # noqa: E402
sys.argv = argv
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

P99 = L.P99
DEFAULT, RERANKERS = ("triviaqa2", "popqa2", "triviaqa", "popqa", "nq", "hotpotqa"), ("minilm6", "bgem3")
LIMIT = int(os.environ.get("P175_LIMIT", "0"))  # smoke test: the first rows of each file, written to a folder with the suffix _smoke

if __name__ == "__main__":
    names = sys.argv[1:] or DEFAULT
    tok = AutoTokenizer.from_pretrained(L.MODEL); tok.padding_side = "left"; tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(L.MODEL, dtype=torch.float16).cuda().eval()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]; no = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]
    P99.say("tokens of yes", yes, "and of no", no)
    for name in names:
        done = {}
        for rr in RERANKERS:
            out = P99.OUT / (f"rag_llm_qwen7b_{rr}" + ("_smoke" if LIMIT else "")); out.mkdir(parents=True, exist_ok=True)
            if (out / f"{name}_candidates.csv").exists():
                old = pd.read_csv(out / f"{name}_candidates.csv", dtype={"query_id": str, "doc_name": str})
                done.update({(q, d): s for q, d, *s in old[["query_id", "doc_name"] + [f"wording{k}" for k in range(len(L.WORDINGS))]].itertuples(index=False)})
                continue
            top = pd.read_csv(P99.OUT / f"rag_{rr}" / f"{name}_candidates.csv", dtype={"query_id": str, "doc_name": str}); top = top.head(LIMIT) if LIMIT else top
            cand, pairs = P99.load_pool(name, set(zip(top["query_id"], top["doc_name"]))); keys = list(zip(cand["query_id"].astype(str), cand["doc_name"].astype(str)))
            assert len(cand) == len(top), "every selected passage must be found in the pool"
            new = [i for i, k in enumerate(keys) if k not in done]; t0 = time.time()
            if new:
                S = np.stack([L.scores(tok, model, [pairs[i] for i in new], w, yes, no) for w in L.WORDINGS])
                done.update({keys[i]: [float(x) for x in S[:, j]] for j, i in enumerate(new)})
            S = np.array([done[k] for k in keys], "float32").T
            for k in range(len(L.WORDINGS)):
                cand[f"wording{k}"] = S[k]
            cand["ce_deterministic"] = S[0]; cand["ce_mu"] = S.mean(0); cand["ce_sigma"] = S.std(0, ddof=1); cand.to_csv(out / f"{name}_candidates.csv", index=False)
            P99.say(f"wrote rag_llm_qwen7b_{rr} {name}: {len(cand)} pairs, {len(new)} scored now, {time.time() - t0:.0f} s; median sigma {float(np.median(cand['ce_sigma'])):.3f}")
    P99.say("LLM_RAG_DONE")
