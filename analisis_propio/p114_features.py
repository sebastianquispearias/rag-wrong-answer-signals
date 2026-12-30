"""Features, labels and out-of-fold predictors of one condition of ``p98c``, written to a file (plan: ``p114_NOTA_2026-12-24.md``).

The report of ``p98c`` is run unchanged for the condition; the matrices that it hands to its logistic
regression are intercepted and cut into their blocks (score, reader confidence and, per source, mean, sigma,
predicted sigma and curve).  The run stops after the primary label.  ``check`` compares the AUROC of the
stored predictors with the committed report of ``p98c``.

Usage: [P98_RR=minilm6|bgem3] [P98_READER=qwen7b|phi35] python p114_features.py <collection> <depth>
       python p114_features.py check
"""
import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STORE = Path.home() / "replica_cohen" / "p114"


class Stop(Exception):
    """Raised after the primary label, to leave the report."""


def path(rr, reader, data, k):
    return STORE / f"{rr}_{reader}_{data}_k{k}.npz"


def load(rr, reader, data, k):
    """The stored condition as a dictionary; the blocks of a source are under '<source>/<block>'."""
    z = np.load(path(rr, reader, data, k), allow_pickle=False)
    return {n: z[n] for n in z.files}


def extract(data, k):
    os.environ.setdefault("P98_RR", "minilm6"); sys.argv = ["p98c_report_more_sources.py", data, str(k)]
    sys.path.insert(0, str(HERE))
    import pandas as pd
    import p98c_report_more_sources as C
    import p98b_report_wrong_answers_corrected as M
    calls, kept, inner = [], {}, M.out_of_fold

    def fit(X, y, fold):
        z = inner(X, y, fold); calls.append((np.asarray(X, float).reshape(len(y), -1).copy(), np.asarray(y, float).copy(), np.asarray(fold).copy(), z.copy()))
        return z

    def keep(scores, y, idx):
        kept.update({n: np.asarray(s, float).copy() for n, s in scores.items()}); raise Stop

    M.out_of_fold, M.auroc_sets = fit, keep
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            C.report()
        except Stop:
            pass
    y, fold = calls[0][1], calls[0][2]; assert all((c[1] == y).all() for c in calls)
    sources = list(dict.fromkeys(re.findall(r"^(\w+): score \+ mean \+ sigma signals$", "\n".join(kept), re.M)))
    has_conf = "single: reader confidence (low = wrong)" in kept; per = 7 if has_conf else 5
    assert len(calls) == 1 + has_conf + per * len(sources), "the order of the fits of p98b is not the expected one"
    out = {"y": y, "fold": fold, "score": calls[0][0], "sources": np.array(sources)}
    if has_conf:
        out["conf"] = calls[1][0][:, 3]
    for i, src in enumerate(sources):
        c = calls[1 + has_conf + per * i:]                       # score+mean | +sigma | +curve | +curve+sigma | +hat | conf+mean | conf+mean+sigma
        out[f"{src}/mu"], out[f"{src}/sigma"], out[f"{src}/curve"], out[f"{src}/hat"] = c[0][0][:, 3:6], c[1][0][:, 6:8], c[2][0][:, 6:8], c[4][0][:, 6:8]
        assert (c[1][0][:, :6] == c[0][0]).all() and (c[3][0][:, 8:10] == out[f"{src}/sigma"]).all()
    for n, s in kept.items():
        out["oof/" + n] = s
    P = json.load(open(M.W / "plan.json"))["queries"]
    A = {(r["qid"], r["k"]) for r in map(json.loads, open(M.W / f"answers_{M.READER}.jsonl"))}; P = [q for q in P if (q["qid"], k) in A]; assert len(P) == len(y)
    plan = M.ranked(pd.read_csv(M.PLAN_SCORES, dtype={"query_id": str, "doc_name": str}))
    out["qid"] = np.array([q["qid"] for q in P]); out["answer_in_pool"] = np.array([bool(plan[q["qid"]][2].any()) for q in P])
    out["answer_in_delivered"] = np.array([bool(plan[q["qid"]][2][:k].any()) for q in P])
    STORE.mkdir(parents=True, exist_ok=True); np.savez_compressed(path(M.RR, M.READER, data, k), **out)
    print(f"{M.RR} {M.READER} {data} k{k}: {len(y)} questions, {int(y.sum())} wrong, sources {', '.join(sources)}; answer in the pool {int(out['answer_in_pool'].sum())}, among the delivered {int(out['answer_in_delivered'].sum())}")


def check():
    sys.path.insert(0, str(HERE))
    from p2_sigma_information import auroc
    worst, n = 0.0, 0
    for f in sorted(STORE.glob("*.npz")):
        rr, reader, data, k = f.stem.split("_"); rep = HERE / "out" / f"p98c_report_{rr}_{reader}_{data}_{k}.txt"
        if not rep.exists():
            print(f"{f.stem}: no committed report of p98c"); continue
        block = rep.read_text().split("== wrong answer: exact match = 0 (primary)")[1].split("== wrong answer")[0]; z = np.load(f); y = z["y"].astype(bool)
        for name in [x for x in z.files if x.startswith("oof/")]:
            m = re.search(rf"\n  {re.escape(name[4:])}\s+AUROC (\S+)", block)
            if m:
                worst = max(worst, abs(float(m[1]) - round(float(auroc(z[name], y)), 4))); n += 1
    print(f"{n} AUROC of stored predictors compared with the committed reports of p98c; largest difference {worst:.4f}")
    print("GATE PASSED" if n and worst < 5e-5 else "GATE FAILED")


if __name__ == "__main__":
    check() if sys.argv[1:2] == ["check"] else extract(sys.argv[1], int(sys.argv[2]))
