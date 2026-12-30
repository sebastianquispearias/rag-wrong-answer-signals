"""The analyses of ``p135``, ``p139`` and ``p140`` with the label "word F1 below 0.5" (plan: ``p144_NOTA_2026-12-26.md``).

The three scripts are imported and run unchanged; this file replaces the label that ``p114_features.load`` returns and
points their outputs to files of its own.

Usage: python p144_second_label.py run <re-ranker> <reader> <collection> <depth> | all [workers] | table
"""
import json
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import p134_certified_cuts as P134

ARGS = P134.ARGS
import p114_features as F  # noqa: E402
import p135_sigma_against_stronger_cheap_control as P135  # noqa: E402
import p139_reader_signals_and_length as P139  # noqa: E402
import p140_strong_signals_both_sides as P140  # noqa: E402
import p34_rag_answers as base  # noqa: E402
from p1_erce_holm import holm  # noqa: E402
from p97_sigma_predicted_from_mean import label  # noqa: E402

HERE = Path(__file__).resolve().parent; H = Path.home() / "replica_cohen"; W = H / "p144"; ORIGINAL = F.load
READER_FILE = {"qwen14bmb": "qwen14b_mb", "qwen7bmb": "qwen7b_mb"}


@lru_cache(maxsize=None)
def material(rr, reader, data):
    f = H / f"p98_{rr}" / data / f"answers_{READER_FILE.get(reader, reader)}.jsonl"
    if not f.exists():
        f = H / f"p98_{rr}" / data / f"answers_{reader}.jsonl"
    return {(r["qid"], r["k"]): r["answer"] for r in map(json.loads, open(f))}, {q["qid"]: q["gold"] for q in json.load(open(H / f"p98_{rr}" / data / "plan.json"))["queries"]}


def load(rr, reader, data, k):
    """The stored condition with the label replaced by "word F1 below 0.5 with every reference answer"."""
    z = ORIGINAL(rr, reader, data, int(k)); A, G = material(rr, reader, data)
    f1 = np.array([max(base.answer_f1(A[(str(q), int(k))], g) for g in G[str(q)]) for q in z["qid"]])
    z["y_exact_match"] = z["y"]; z["y"] = (f1 < 0.5).astype(z["y"].dtype); return z


F.load = load
(W / "out").mkdir(parents=True, exist_ok=True)
P135.ROWS, P139.ROWS, P140.ROWS = W / "p135", W / "p139", W / "p140"; P139.HERE = P140.HERE = W
P134.NAME, P134.ROWS = "p144_certified_cuts", "p144_rows"


def run(rr, reader, data, k):
    z = load(rr, reader, data, k); both = float(np.mean(z["y"] == z["y_exact_match"]))
    P139.run(rr, reader, data, k); P140.detect(rr, reader, data, k); P134.run(rr, reader, data, k); P135.run(rr, reader, data, k)
    return f"{rr} {reader} {data} k{k}: wrong by F1 {float(z['y'].mean()):.4f}, by exact match {float(z['y_exact_match'].mean()):.4f}, the two labels agree in {both:.4f}"


def star(c):
    return run(*c)


def table():
    print("LABEL: word F1 below 0.5.  The tables below are those of p139, p140 and p135 with that label.\n")
    print("################ p139 ################"); P139.table()
    print("\n################ p140 ################"); P140.table()
    print("\n################ p135, dispersion over the stronger control ################")
    d = P135.frame(); d["family"] = np.where(d.reader.isin(P135.FIRST), "first two readers", "later reader configurations"); d["reading"] = [label(e, lo, hi, P135.MARGIN) for e, lo, hi in zip(d.delta, d.lo, d.hi)]
    for (rr, fam), g in d.groupby(["reranker", "family"], sort=True):
        print(f"{rr}, {fam}")
        for src in P135.SOURCES:
            for c in ("stronger control over score + mean + statistics", "sigma over the stronger control, logistic", "sigma over the stronger control, boosted trees", "sigma over the stronger control, logistic, transfer"):
                x = g[(g.source == src) & (g.comparison == c)]
                if len(x) == 0 or (c.startswith("stronger") and src != "laplace_unit"):
                    continue
                ok = (holm(x.p.to_numpy()) < 0.05) & (x.reading == "higher").to_numpy()
                print(f"  {src:13s} {c:52s} " + " | ".join(f"{t} {int(ok[(x.data == t).to_numpy()].sum())} of {int((x.data == t).sum())} (mean {x[x.data == t].delta.mean():+.4f})" for t in P135.DATA))
        print()


if __name__ == "__main__":
    if ARGS[0] == "run":
        print(run(*ARGS[1:5]))
    elif ARGS[0] == "all":
        done = {f.stem for f in (W / "p135").glob("rows_*.json")} if (W / "p135").exists() else set(); todo = [c for c in P134.every() if f"rows_{c[0]}_{c[1]}_{c[2]}_k{c[3]}" not in done]
        with Pool(int(ARGS[1]) if len(ARGS) > 1 else 5) as pool:
            for h in pool.imap_unordered(star, todo):
                print(h, flush=True)
    else:
        table()
