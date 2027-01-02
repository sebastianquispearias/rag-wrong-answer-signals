"""Answers of the reader with the passages of a public re-ranker, on the questions of ``p98`` (plan: ``p101_NOTA_2026-12-22.md``).

The functions of ``p98_rag_answers_bertl2.py`` are called without modification; this script points their
module variables to the scores of the public re-ranker and to a folder of its own, ``~/replica_cohen/p98_<model>/``.
Two stages are added: ``seed`` copies stored answers of the same reader for the same question, depth and
passages, and ``recheck`` generates some of them again to verify that the copy equals a new generation.

Usage: python p101_rag_answers_public.py prepare|texts|seed|recheck|generate|confidence hotpotqa|nq minilm6|bgem3
"""
import json
import sys

import numpy as np

STAGE, DATA, RR = sys.argv[1:4]; sys.argv = [sys.argv[0], STAGE, DATA]
import p98_rag_answers_bertl2 as m  # noqa: E402

H = m.H; m.W = H / f"p98_{RR}" / DATA; m.CAND = H / "ood2" / f"out_{RR}" / f"{DATA}_s1_candidates.csv"
m.ANSWERS, m.SCORES = m.W / "answers_qwen7b.jsonl", m.W / "confidence_qwen7b.jsonl"
SOURCES = {("hotpotqa", "bgem3"): (H / "p62" / "hotpotqa__bgem3" / "plan.json", H / "p82" / "answers_qwen7b.jsonl"),
           ("hotpotqa", "minilm6"): (H / "p62" / "hotpotqa__minilm6" / "plan.json", H / "p62" / "hotpotqa__minilm6" / "answers_qwen7b.jsonl"),
           ("nq", "bgem3"): (H / "ragv" / "nq__bgem3" / "plan.json", H / "ragv" / "nq__bgem3" / "answers_qwen7b.jsonl"),
           ("nq", "minilm6"): (H / "ragv" / "nq__minilm6" / "plan.json", H / "ragv" / "nq__minilm6" / "answers_qwen7b.jsonl")}
"""Plan and answers of the earlier experiments with the same reader, by collection and re-ranker."""
RECHECK = 200


def seed():
    """Copies the stored answers whose question, depth and passages in order are those of this plan."""
    plan, answers = SOURCES[(DATA, RR)]; assert not m.ANSWERS.exists(), "the answers file already exists"
    old = {q["qid"]: q["docs"] for q in json.load(open(plan))["queries"]}; A = m.read(answers); Q = m.questions(); rows = []
    for q in Q:
        for k in m.DEPTHS:
            if (q["qid"], k) in A and old.get(q["qid"], [])[:k] == q["docs"][:k]:
                rows.append(A[(q["qid"], k)])
    with open(m.ANSWERS, "w") as f:
        for r in rows:
            f.write(json.dumps({"qid": r["qid"], "k": r["k"], "tokens": r["tokens"], "answer": r["answer"]}) + "\n")
    json.dump(sorted([r["qid"], r["k"]] for r in rows), open(m.W / "seeded.json", "w"))
    print(f"{DATA} {RR}: {len(rows)} of {len(Q) * len(m.DEPTHS)} answers copied; by depth " + ", ".join(f"{k}: {sum(r['k'] == k for r in rows)}" for k in m.DEPTHS))


def recheck():
    """Generates again a sample of the copied answers and counts the identical ones."""
    S = [tuple(x) for x in json.load(open(m.W / "seeded.json"))]; A = m.read(m.ANSWERS); byq = {q["qid"]: q for q in m.questions()}; T = json.load(open(m.W / "texts.json"))
    pick = [S[i] for i in np.random.RandomState(0).permutation(len(S))[:RECHECK]]; tok, model, torch = m.load_reader(); same = tokens = 0
    for b in range(0, len(pick), 4):
        batch = pick[b:b + 4]; enc = tok([m.chat(tok, byq[q], k, T) for q, k in batch], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
        for (q, k), g, mask in zip(batch, gen, enc["attention_mask"]):
            same += tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() == A[(q, k)]["answer"]; tokens += int(mask.sum()) == A[(q, k)]["tokens"]
    print(f"RECHECK_DONE {DATA} {RR}: {same} of {len(pick)} copied answers identical when generated again; equal prompt tokens in {tokens}", flush=True)


if __name__ == "__main__":
    {"prepare": m.prepare, "texts": m.texts, "seed": seed, "recheck": recheck, "generate": m.generate, "confidence": m.confidence}[STAGE]()
