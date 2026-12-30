"""Answers of the intervention of ``p162_NOTA_2026-12-27.md`` that the judge of ``p146`` has not labelled yet.

Reads ``~/replica_cohen/p162/jobs_<collection>.json`` and ``answers_<collection>.jsonl`` and writes ``items.json`` with the
distinct (question, references, answer) triples whose verdict is in none of the stored files of the judge.

Usage: python p162_items.py
"""
import json
import sys
from pathlib import Path

sys.argv = sys.argv[:1] + ["table"]
import p147_judge_label as J  # noqa: E402

H = Path.home() / "replica_cohen"; W = H / "p162"


def seen():
    """Verdicts already stored by p147, p157 and this folder, by identifier."""
    return {r["id"]: r["correct"] for f in (J.W / "judge.jsonl", H / "p157" / "judge.jsonl", W / "judge.jsonl") if f.exists() for r in map(json.loads, open(f))}


def triples(data):
    """Identifier, question, references and answer of every stored answer of one collection."""
    jobs = {j["qid"]: j for j in json.load(open(W / f"jobs_{data}.json"))}
    for r in map(json.loads, open(W / f"answers_{data}.jsonl")):
        j = jobs[r["qid"]]; yield r, J.key(j["question"], j["gold"], r["answer"]), j


if __name__ == "__main__":
    V, U, total = seen(), {}, 0
    for data in ("popqa", "triviaqa"):
        for r, h, j in triples(data):
            total += 1
            if h not in V:
                U.setdefault(h, {"id": h, "question": j["question"], "gold": list(j["gold"]), "answer": r["answer"]})
    json.dump(list(U.values()), open(W / "items.json", "w")); print(total, "stored answers;", len(U), "distinct answers that the judge has not seen")
