"""Answers of the Gemma readers of ``p145`` that no judge file holds yet (plan: ``p170_NOTA_2026-12-29.md``).

Usage: python p170_items.py

Writes ``~/replica_cohen/p170/items.json`` with the distinct (question, references, answer) triples of Gemma-2 and Gemma-4 on
the four collections with MiniLM-L6, and ``items_all.json`` with every distinct triple, for a judge that has seen none.
"""
import json
import sys
from pathlib import Path

sys.argv = sys.argv[:1] + ["table"]
import p147_judge_label as J  # noqa: E402

H = Path.home() / "replica_cohen"; W = H / "p170"


def triples():
    """Identifier, question, references and answer of every stored answer of the two readers."""
    for data in ("nq", "hotpotqa", "triviaqa", "popqa"):
        Q = {q["qid"]: q for q in json.load(open(H / "p98_minilm6" / data / "plan.json"))["queries"]}
        for tag in ("gemma2", "gemma4"):
            for r in map(json.loads, open(H / "p98_minilm6" / data / f"answers_{tag}.jsonl")):
                q = Q[r["qid"]]; yield J.key(q["question"], q["gold"], r["answer"]), q, r["answer"]


if __name__ == "__main__":
    W.mkdir(exist_ok=True); seen = {r["id"] for f in (J.W / "judge.jsonl", H / "p157" / "judge.jsonl", H / "p162" / "judge.jsonl", H / "p159" / "judge.jsonl") if f.exists() for r in map(json.loads, open(f))}
    U, total = {}, 0
    for h, q, a in triples():
        total += 1; U.setdefault(h, {"id": h, "question": q["question"], "gold": list(q["gold"]), "answer": a})
    new = [x for x in U.values() if x["id"] not in seen]
    json.dump(new, open(W / "items.json", "w")); json.dump(list(U.values()), open(W / "items_all.json", "w"))
    print(total, "stored answers;", len(U), "distinct;", len(new), "that the judge of p146 has not seen")
