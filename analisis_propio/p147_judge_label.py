"""The analyses of ``p135``, ``p139`` and ``p140`` with the label of the judge model (plan: ``p147_NOTA_2026-12-26.md``).

``items`` writes the distinct (question, reference answers, answer) of the 56 conditions for ``p146_judge.py``.  The
other subcommands do what ``p144_second_label.py`` does, with the label "the judge says the answer is not correct".

Usage: python p147_judge_label.py items | run <re-ranker> <reader> <collection> <depth> | all [workers] | table
"""
import contextlib
import hashlib
import io
import json
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

import p144_second_label as P144

ARGS, H, F, P134, P135, P139, P140 = P144.ARGS, P144.H, P144.F, P144.P134, P144.P135, P144.P139, P144.P140
W = H / "p147"; (W / "out").mkdir(parents=True, exist_ok=True)


def key(question, gold, answer):
    return hashlib.sha1(json.dumps((question, tuple(gold), answer)).encode()).hexdigest()[:16]


@lru_cache(maxsize=None)
def questions(rr, data):
    return {x["qid"]: x["question"] for x in json.load(open(H / f"p98_{rr}" / data / "plan.json"))["queries"]}


@lru_cache(maxsize=None)
def verdicts():
    return {r["id"]: r["correct"] for r in map(json.loads, open(W / "judge.jsonl"))}


def keys(rr, reader, data, k, qids):
    A, G = P144.material(rr, reader, data); Q = questions(rr, data)
    return [(key(Q[str(q)], G[str(q)], A[(str(q), int(k))]), Q[str(q)], G[str(q)], A[(str(q), int(k))]) for q in qids]


def items():
    U = {}
    for rr, reader, data, k in P134.every():
        for h, q, g, a in keys(rr, reader, data, k, P144.ORIGINAL(rr, reader, data, int(k))["qid"]):
            U.setdefault(h, {"id": h, "question": q, "gold": list(g), "answer": a})
    json.dump(list(U.values()), open(W / "items.json", "w")); print(len(U), "distinct answers to judge")


def load(rr, reader, data, k):
    """The stored condition with the label replaced by "the judge says the answer is not correct"."""
    z = P144.ORIGINAL(rr, reader, data, int(k)); V = verdicts()
    z["y_exact_match"] = z["y"]; z["y"] = np.array([not V[h] for h, *_ in keys(rr, reader, data, k, z["qid"])]).astype(z["y"].dtype); return z


F.load = load
P135.ROWS, P139.ROWS, P140.ROWS = W / "p135", W / "p139", W / "p140"; P139.HERE = P140.HERE = W
P134.NAME, P134.ROWS = "p147_certified_cuts", "p147_rows"


def run(rr, reader, data, k):
    z = load(rr, reader, data, k); both = float(np.mean(z["y"] == z["y_exact_match"]))
    P139.run(rr, reader, data, k); P140.detect(rr, reader, data, k); P134.run(rr, reader, data, k); P135.run(rr, reader, data, k)
    return f"{rr} {reader} {data} k{k}: wrong by the judge {float(z['y'].mean()):.4f}, by exact match {float(z['y_exact_match'].mean()):.4f}, the two labels agree in {both:.4f}"


def star(c):
    return run(*c)


if __name__ == "__main__":
    if ARGS[0] == "items":
        items()
    elif ARGS[0] == "run":
        print(run(*ARGS[1:5]))
    elif ARGS[0] == "all":
        done = {f.stem for f in (W / "p135").glob("rows_*.json")} if (W / "p135").exists() else set(); todo = [c for c in P134.every() if f"rows_{c[0]}_{c[1]}_{c[2]}_k{c[3]}" not in done]
        with Pool(int(ARGS[1]) if len(ARGS) > 1 else 5) as pool:
            for h in pool.imap_unordered(star, todo):
                print(h, flush=True)
    else:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            P144.table()
        print(out.getvalue().replace("LABEL: word F1 below 0.5.", "LABEL: the judge model says the answer is not correct.", 1), end="")
