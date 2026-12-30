"""The readings of ``p159_NOTA_2026-12-27.md``: the confirmation of ``p143`` and ``p157`` with a dense and a hybrid first stage.

The 3,000 questions of TriviaQA and of PopQA drawn by ``p110`` keep their identifiers; their 200 candidates come from the
dense search or from its fusion with BM25 instead of BM25.  Everything is fitted on the old questions (first stage BM25), as
in ``p143``, and evaluated on these; the functions are those of ``p143_confirmation.py`` and ``p157_confirmation_with_the_judge.py``,
called with the name of the collection changed.  Reader: Qwen2.5-7B.  Label: the judge.

Usage: python p159b_confirmation_other_first_stage.py features | items | all [workers] | table
"""
import json
import os
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import pandas as pd

ARG = sys.argv[1:]; sys.argv = sys.argv[:1] + ["table"]
import p147_judge_label as J  # noqa: E402
import p143_confirmation as C  # noqa: E402

W = J.H / "p159"; W.mkdir(exist_ok=True); STORE = W / "features"; STAGES, READER, TARGET = ("dense", "hybrid"), "qwen7b", C.TARGET
FIT = os.environ.get("P159_FIT", "other")
"""Questions that fit the combinations and the cuts: "other" = the 3,000 of p143 (main, amendment of 28 December), "same" = the evaluated questions with BM25."""
CONDITIONS = [(s, rr, data, k) for s in STAGES for rr in C.RERANKERS for data in C.DATA for k in C.DEPTHS]


@lru_cache(maxsize=None)
def verdicts():
    return {r["id"]: r["correct"] for f in (J.W / "judge.jsonl", J.H / "p157" / "judge.jsonl", W / "judge.jsonl") if f.exists() for r in map(json.loads, open(f))}


J.verdicts = verdicts


def features():
    """Runs ``p114_features.extract`` for every condition, one process each, writing to the folder of this analysis."""
    STORE.mkdir(parents=True, exist_ok=True)
    for s, rr, data, k in CONDITIONS:
        name = f"{data}_{s}"
        if not (STORE / f"{rr}_{READER}_{name}_k{k}.npz").exists():
            code = f"import p114_features as F; from pathlib import Path; F.STORE = Path({str(STORE)!r}); F.extract({name!r}, {k})"
            r = subprocess.run([sys.executable, "-c", code], cwd=C.HERE, env={**os.environ, "P98_RR": rr, "P98_READER": READER}, capture_output=True, text=True)
            print((r.stdout.strip() or r.stderr.strip()[-600:]), flush=True)
    print("FEATURES_DONE", flush=True)


def new(rr, name, k):
    """The stored condition of one collection of this analysis, with the label of the judge."""
    C.F.STORE = STORE
    try:
        return C.P140.load(rr, READER, name, k)
    finally:
        C.F.STORE = C.OLD_STORE


def fit_set(rr, data, k):
    """The questions on which everything is fitted, with the BM25 first stage and the label of the judge."""
    if FIT == "same":
        return C.P140.load(rr, READER, data, k)
    C.F.STORE = C.NEW_STORE
    try:
        return C.P140.load(rr, READER, data + "2", k)
    finally:
        C.F.STORE = C.OLD_STORE


def items():
    old = set(verdicts()); U = {}; C.F.STORE = STORE
    for s, rr, data, k in CONDITIONS:
        name = f"{data}_{s}"
        for h, q, g, a in J.keys(rr, READER, name, k, J.P144.ORIGINAL(rr, READER, name, k)["qid"]):
            if h not in old:
                U.setdefault(h, {"id": h, "question": q, "gold": list(g), "answer": a})
    json.dump(list(U.values()), open(W / "items.json", "w")); print(len(U), "distinct answers that the judge has not seen")


def run(s, rr, data, k):
    """One condition with the code of ``p143.run``: old questions with BM25, new ones with the first stage ``s``."""
    C.ROWS = W / f"rows_{s}_{FIT}"; C.pair = lambda rr_, reader, data_, k_: (fit_set(rr_, data_, k_), new(rr_, f"{data_}_{s}", k_))
    z = new(rr, f"{data}_{s}", int(k)); extra = {"stage": s, "reranker": rr, "data": data, "k": int(k), "wrong": float(z["y"].mean())}
    C.ROWS.mkdir(parents=True, exist_ok=True); json.dump(extra, open(C.ROWS / f"extra_{rr}_{data}_k{k}.json", "w")); return s + " " + C.run(rr, READER, data, k)


def table():
    print("LABEL: the judge model says the answer is not correct. Reader Qwen2.5-7B. Evaluated on the 3,000 questions of each collection with the first stage named.")
    print("FITTED ON: " + ("the other 3,000 questions of the collection (those of p143, BM25); 126 texts of PopQA are shared by the two sets, none of TriviaQA." if FIT == "other" else "the same questions with their BM25 passages (secondary analysis)."))
    print("DPR-multi was trained with the training questions of TriviaQA and not with PopQA: TriviaQA is the favourable case for the dense stage.\n")
    ref = pd.DataFrame([r for f in sorted((J.H / "p157" / "rows").glob(f"rows_*_{READER}_*.json")) for r in json.load(open(f))["rows"]]); ref["stage"] = "bm25 (p157, other 3,000 questions)"
    frames = [ref]
    for s in STAGES:
        d = pd.DataFrame([r for f in sorted((W / f"rows_{s}_{FIT}").glob("rows_*.json")) for r in json.load(open(f))["rows"]]); d["stage"] = s; frames.append(d)
    d = pd.concat(frames); det, dec = d[d.kind == "detection"], d[d.kind == "decision"]; verdict = lambda ok: "HOLDS" if ok else "DOES NOT HOLD"
    def count(x):
        return int((x.reading == "higher").sum()), len(x), float(x.delta.mean()) if len(x) else float("nan")
    for s in [ref.stage.iloc[0]] + list(STAGES):
        x = det[det.stage == s]; print(f"== first stage: {s} ==")
        h, n, m = count(x[x.name.str.startswith("claim 1")]); print(f"  reading 1, five reader signals over the mean log-probability: higher in {h} of {n} (mean {m:+.4f}); needs 6 of 8: {verdict(h >= 6 and n == 8)}")
        h, n, m = count(x[x.name.str.startswith("claim 3") & (x.data == "popqa")]); print(f"  reading 2, signals before generation add to those of the reader, popqa: higher in {h} of {n} (mean {m:+.4f}); needs 3 of 4: {verdict(h >= 3 and n == 4)}")
        h, n, m = count(x[x.name.str.startswith("claim 3") & (x.data == "triviaqa")]); print(f"             triviaqa (no prediction): higher in {h} of {n} (mean {m:+.4f})")
        h, n, m = count(x[x.name == "claim 4: public over the strong set before generation"]); print(f"  reading 3, dropout over the signals before generation: higher in {h} of {n} (mean {m:+.4f}); needs at most 1 of 8: {verdict(h <= 1 and n == 8)}")
        for src in ("laplace", "laplace_unit"):
            h, n, m = count(x[x.name == f"claim 4: {src} over the strong set before generation"]); print(f"             {src} (no prediction): higher in {h} of {n} (mean {m:+.4f})")
        y = dec[(dec.stage == s) & (dec.signals == "strong")]
        for name in C.P134.POLICIES[:4]:
            v = y[y.name == name]; ok = (v.error <= TARGET) | (v.error_lower_bound <= TARGET) | (v.delivered == 0)
            print(f"  reading 4, {name}: error at most {TARGET} or not significantly above in {int(ok.sum())} of {len(v)}; delivers nothing in {int((v.delivered == 0).sum())}; largest error {v.error.max():.4f}; needs 7 of 8: {verdict(ok.sum() >= 7 and len(v) == 8)}")
        f, r0 = "score filter, then score + confidence", "reference: score + confidence"
        for data in C.DATA:
            p = y[y.data == data].pivot_table(index=["reranker", "k"], columns="name", values=["calls_avoided", "correct", "error"]); share = p[("correct", f)] / p[("correct", r0)]
            useful = (p[("calls_avoided", f)] >= 0.10) & (share >= 0.93) & (p[("correct", f)] > 0); need = f"; needs 3 of 4: {verdict(useful.sum() >= 3)}" if (s, data) == ("hybrid", "popqa") else " (no prediction)"
            print(f"  reading 6, {f}, {data}: useful in {int(useful.sum())} of {len(p)}; calls avoided {p[('calls_avoided', f)].min():.3f} to {p[('calls_avoided', f)].max():.3f}; correct over the reference {share.min():.3f} to {share.max():.3f}; error {p[('error', f)].min():.3f} to {p[('error', f)].max():.3f}{need}")
        print()
    print("== reading 5, described without a prediction ==")
    E = pd.DataFrame([json.load(open(f)) for s in STAGES for f in sorted((W / f"rows_{s}_{FIT}").glob("extra_*.json"))])
    for s in STAGES:
        for data in C.DATA:
            pool = json.load(open(J.H / "b93" / "pools14" / f"{data}_{s}" / "meta.json")); e = E[(E.stage == s) & (E.data == data)]
            print(f"  {s:6s} {data:8s} pool: {json.dumps(pool)[:200]}")
            for _, r in e.iterrows():
                x = det[(det.stage == s) & (det.data == data) & (det.reranker == r.reranker) & (det.k == r.k)]; a = x[x.name.str.startswith("claim 2")].iloc[0]
                print(f"         {r.reranker:8s} {int(r.k):2d} passages: wrong by the judge {r.wrong:.4f}; AUROC strong reader set {a['with']:.4f}, strong set before generation {a['without']:.4f}")
    print("\nEvery condition:"); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(det[det.stage.isin(STAGES)][["stage", "data", "reranker", "k", "name", "with", "without", "delta", "lo", "hi", "reading"]].round(4).to_string(index=False))


if __name__ == "__main__":
    if ARG[0] == "features":
        features()
    elif ARG[0] == "items":
        items()
    elif ARG[0] == "all":
        with Pool(int(ARG[1]) if len(ARG) > 1 else 4) as pool:
            for h in pool.starmap(run, CONDITIONS):
                print(h, flush=True)
    else:
        table()
