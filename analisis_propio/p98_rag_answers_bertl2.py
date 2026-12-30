"""Answers of the reader with the passages of the BERT-L2 re-ranker (plan: ``p98_NOTA_2026-12-21.md``).

The script prepares the RAG experiment of article B.  It orders the 200 BM25 candidates of every question
with the deterministic score of the BERT-L2 re-ranker, hands the first passages to the reader and stores
the answer and the log-probability that the reader gives to it.  The prompt and the generation call are
those of ``p34_rag_answers.py``, ``p40_rag_nq.py`` and ``p62_confirmation.py``.

Stages:
  prepare <collection>     (pandas)    questions, reference answers and the first ten passages
  texts <collection>       (pyserini for hotpotqa, the pool with text for nq) title and text of the passages
  generate <collection>    (torch)     one answer per question and depth; resumable
  confidence <collection>  (torch)     one forward pass per stored answer; resumable

<collection> is hotpotqa or nq.  P98_LIMIT keeps the first questions (smoke test) and P98_DIR changes the folder.

Usage: python p98_rag_answers_bertl2.py prepare|texts|generate|confidence hotpotqa|nq
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

STAGE, DATA = sys.argv[1], sys.argv[2]; sys.argv = sys.argv[:1]
import p34_rag_answers as base  # noqa: E402

H = base.H; W = H / os.environ.get("P98_DIR", "p98") / DATA; READER = "Qwen/Qwen2.5-7B-Instruct"; DEPTHS, KEEP = (5, 10), 10
LIMIT = int(os.environ.get("P98_LIMIT", "0")); CAND = H / "ood2" / "out" / f"{DATA}_s1_candidates.csv"
ANSWERS, SCORES = W / "answers_qwen7b.jsonl", W / "confidence_qwen7b.jsonl"


def prepare():
    """Writes the plan: every question with its reference answers and its first ten passages under BERT-L2."""
    import pandas as pd
    cand = pd.read_csv(CAND, dtype={"query_id": str, "doc_name": str}); G = {}
    for q, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det))
        G[q] = (list(g["doc_name"].to_numpy()[o][:KEEP]), bool((g["rel"] >= 1).any()))
    if DATA == "hotpotqa":
        Q = [{"qid": q["qid"], "question": q["question"], "gold": q["gold"]} for q in json.load(open(H / "p62" / "hotpotqa__bgem3" / "plan.json"))["queries"]]
    else:
        queries = json.load(open(H / "ood2" / "pools" / "nq" / "queries.json"))
        gold_file = next((Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub").glob("datasets--google-research-datasets--nq_open/snapshots/*/nq_open/validation-*.parquet"))
        nq = pd.read_parquet(gold_file); gold = {base.norm(q): [str(a) for a in ans] for q, ans in zip(nq["question"], nq["answer"])}
        Q = [{"qid": q, "question": queries[q], "gold": gold[base.norm(queries[q])]} for q in G if G[q][1] and base.norm(queries[q]) in gold]
        old = {q["qid"]: q["gold"] for q in json.load(open(H / "rag_nq" / "plan_nq.json"))["queries"]}; new = {q["qid"]: q["gold"] for q in Q}
        assert set(old) <= set(new) and all(new[k] == v for k, v in old.items()), "the 1 000 questions of p40 must be included with the same answers"
    assert all(G[q["qid"]][1] and q["gold"] for q in Q)
    for q in Q:
        q["docs"] = G[q["qid"]][0]
    W.mkdir(parents=True, exist_ok=True); json.dump({"queries": Q}, open(W / "plan.json", "w"))
    print(f"{DATA}: {len(Q)} questions; {len({d for q in Q for d in q['docs']})} distinct passages in the first {KEEP}")


def texts():
    """Writes the text of every passage of the plan in the format that the prompt of the collection expects."""
    P = json.load(open(W / "plan.json"))["queries"]; T = {}
    if DATA == "nq":
        pairs = {(q["qid"], d) for q in P for d in q["docs"]}
        for line in open(H / "ood2" / "pools_text" / "nq" / "pool_top200.jsonl"):
            r = json.loads(line)
            if (r["query_id"], r["pid"]) in pairs:
                T[r["pid"]] = r["text"]
    else:
        from pyserini.search.lucene import LuceneSearcher
        s = LuceneSearcher.from_prebuilt_index("beir-v1.0.0-hotpotqa.flat")
        for d in sorted({d for q in P for d in q["docs"]}):
            raw = json.loads(s.doc(d).raw()); T[d] = {"title": raw.get("title", ""), "text": raw.get("text", raw.get("contents", ""))}
    assert {d for q in P for d in q["docs"]} <= set(T); json.dump(T, open(W / "texts.json", "w")); print(f"{DATA}: {len(T)} passages written")


def chat(tok, q, k, T):
    """Prompt of p34 (HotpotQA, with titles) or of p40 (Natural Questions, without), in the chat format of the reader."""
    if DATA == "nq":
        user = base.prompt(q["question"], [{"title": "", "text": T[d]} for d in q["docs"][:k]]).replace("] : ", "] ")
    else:
        user = base.prompt(q["question"], [T[d] for d in q["docs"][:k]])
    return tok.apply_chat_template([{"role": "system", "content": base.SYSTEM}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


def read(path):
    return {(x["qid"], x["k"]): x for x in map(json.loads, open(path))} if path.exists() else {}


def load_reader():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(READER); tok.padding_side = "left"; tok.pad_token = tok.pad_token or tok.eos_token
    return tok, AutoModelForCausalLM.from_pretrained(READER, dtype=torch.float16).cuda().eval(), torch


def questions():
    Q = json.load(open(W / "plan.json"))["queries"]
    return Q[:LIMIT] if LIMIT else Q


def generate():
    """Answers every missing (question, depth) with the generation call of p62."""
    Q, T, done = questions(), json.load(open(W / "texts.json")), read(ANSWERS)
    jobs = [(q, k) for k in DEPTHS for q in Q if (q["qid"], k) not in done]; print(DATA, len(jobs), "generations to do,", len(done), "done", flush=True)
    if jobs:
        tok, model, torch = load_reader(); b = 0
        with open(ANSWERS, "a") as f:
            while b < len(jobs):
                size = 8 if jobs[b][1] <= 5 else 4; batch = jobs[b:b + size]; b += size
                enc = tok([chat(tok, q, k, T) for q, k in batch], return_tensors="pt", padding=True).to("cuda")
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
                for (q, k), g, m in zip(batch, gen, enc["attention_mask"]):
                    f.write(json.dumps({"qid": q["qid"], "k": k, "tokens": int(m.sum()), "answer": tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()}) + "\n")
                f.flush()
                if b % 1000 < size:
                    print(b, "of", len(jobs), "passages", batch[0][1], flush=True)
    A = read(ANSWERS); f1 = {k: np.mean([max(base.answer_f1(A[(q["qid"], k)]["answer"], x) for x in q["gold"]) for q in Q]) for k in DEPTHS}
    print("GENERATION_DONE", DATA, len(A), "answers; answer F1 " + ", ".join(f"{k} passages {v:.4f}" for k, v in f1.items()), flush=True)


def confidence():
    """Scores every stored answer with the function of p89: log-probabilities of its tokens after its prompt."""
    argv, sys.argv = sys.argv, [sys.argv[0], "report"]
    from p89_reader_confidence import score_batch
    sys.argv = argv
    Q, T, A, done = questions(), json.load(open(W / "texts.json")), read(ANSWERS), read(SCORES)
    jobs = [(q, k) for k in DEPTHS for q in Q if (q["qid"], k) not in done]; print(DATA, len(jobs), "answers to score,", len(done), "done", flush=True)
    if jobs:
        tok, model, _ = load_reader()
        with open(SCORES, "a") as f:
            b = 0
            while b < len(jobs):
                size = 8 if jobs[b][1] <= 5 else 2; batch = jobs[b:b + size]; b += size; rows = score_batch(model, tok, [chat(tok, q, k, T) for q, k in batch], [A[(q["qid"], k)]["answer"] for q, k in batch])
                for (q, k), r in zip(batch, rows):
                    f.write(json.dumps({"qid": q["qid"], "k": k, **r}) + "\n")
                f.flush()
                if b % 2000 < size:
                    print(b, "of", len(jobs), flush=True)
    S = read(SCORES); ok = [r["greedy"] for r in S.values() if r["n"]]
    print(f"SCORING_DONE {DATA} {len(S)} answers, {sum(not r['n'] for r in S.values())} empty, every token the most probable one in {np.mean(ok):.4f}", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "texts": texts, "generate": generate, "confidence": confidence}[STAGE]()
