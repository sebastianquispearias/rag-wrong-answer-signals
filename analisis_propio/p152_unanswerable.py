"""The three measurements of ``p152_NOTA_2026-12-27.md`` on DeclineCraft: signals before generation, the reader, and the certified first cut.

``features`` stores what ``p114_features.py`` stores for the other collections, in a folder of this analysis.  The label is
"the question is unanswerable", read from ``answerable.json`` of the pool.  The extraction of ``p114`` stops at the label
"exact match", which here is zero for every answer (the references are long), so for the extraction only the reference of
an answerable question is replaced by the answer of the reader: the stored label is then "unanswerable" and the features,
which do not depend on the label, are those of ``p114``.

Usage: python p152_unanswerable.py features | run <re-ranker> <depth> | all | table
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

import p134_certified_cuts as P134

ARGS = P134.ARGS
HERE = Path(__file__).resolve().parent
import p114_abstention_three_groups as A  # noqa: E402
import p114_features as F  # noqa: E402
import p135_sigma_against_stronger_cheap_control as P135  # noqa: E402
import p140_strong_signals_both_sides as P140  # noqa: E402
from p2_sigma_information import auroc  # noqa: E402
from p97_sigma_predicted_from_mean import label  # noqa: E402

H = Path.home() / "replica_cohen"; STORE, ROWS, NAME, READER = H / "p152" / "features", H / "p152" / "rows", "declinecraft", "qwen7b"
RERANKERS, DEPTHS, SOURCES, BOOT, MARGIN, SEED, SPLITS, LOSS, DELTA, SKIPS = ("minilm6", "bgem3"), (5, 10), ("public", "laplace", "laplace_unit"), 2000, 0.01, 152, 100, 0.10, 0.05, np.arange(1, 10) / 10
DECLINES = re.compile(r"\b(i don'?t know|do(es)? not (provide|mention|contain|specify|say|state)|not (provided|mentioned|specified|stated|enough|available)|cannot (be )?(determine|answer)|can'?t (determine|answer)|no (information|answer|mention)|unknown|unanswerable|not clear from)\b", re.I)


def features():
    STORE.mkdir(parents=True, exist_ok=True)
    for rr in RERANKERS:
        for k in DEPTHS:
            if not (STORE / f"{rr}_{READER}_{NAME}_k{k}.npz").exists():
                code = (f"import json, sys; sys.argv = ['x', {NAME!r}, '{k}']; import p114_features as F; from pathlib import Path; import p98b_report_wrong_answers_corrected as M\n"
                        f"ans = json.load(open({str(H / 'b93' / 'pools14' / NAME / 'answerable.json')!r})); A = {{(r['qid'], r['k']): r['answer'] for r in map(json.loads, open(M.W / f'answers_{{M.READER}}.jsonl'))}}\n"
                        "class Shim:\n"
                        "    loads, dumps = staticmethod(json.loads), staticmethod(json.dumps)\n"
                        "    @staticmethod\n"
                        "    def load(f):\n"
                        "        d = json.load(f)\n"
                        "        if isinstance(d, dict) and 'queries' in d:\n"
                        f"            for q in d['queries']: q['gold'] = [A.get((q['qid'], {k}), '')] if ans[q['qid']] else ['\\x00 no reference']\n"
                        "        return d\n"
                        f"M.json = Shim; F.STORE = Path({str(STORE)!r}); F.extract({NAME!r}, {k})")
                r = subprocess.run([sys.executable, "-c", code], cwd=HERE, env={**os.environ, "P98_RR": rr, "P98_READER": READER}, capture_output=True, text=True); print((r.stdout.strip() or r.stderr.strip()[-300:]), flush=True)
    print("FEATURES_DONE", flush=True)


def condition(rr, k):
    F.STORE = STORE; z = P140.load(rr, READER, NAME, k); ans = json.load(open(H / "b93" / "pools14" / NAME / "answerable.json")); z["u"] = np.array([not ans[str(q)] for q in z["qid"]], float)
    A_ = {(r["qid"], r["k"]): r["answer"] for r in map(json.loads, open(H / f"p98_{rr}" / NAME / f"answers_{READER}.jsonl"))}; z["declined"] = np.array([bool(DECLINES.search(A_[(str(q), k)])) for q in z["qid"]]); return z


def run(rr, k):
    k = int(k); z = condition(rr, k); u, ub, fold, n = z["u"], z["u"].astype(bool), z["fold"], len(z["u"]); rows = []; oof = lambda X: P135.inside(lambda M, y, fit: A.combination(M, y, fit)[0], np.asarray(X, float).reshape(n, -1), u, fold)
    S, R, w3, c1 = z["score"], z["conf"], z["weak_score"], z["weak_conf"]
    P = {"best score (low = unanswerable)": -np.asarray(w3, float).reshape(n, -1)[:, 0], "three score signals": oof(w3), "stronger control": oof(S), "reader confidence (low = unanswerable)": -np.asarray(c1, float).reshape(n, -1)[:, 0],
         "five reader signals": oof(R), "stronger control + five reader signals": oof(np.column_stack([S, R]))}
    comps = {"stronger control over the three score signals": ("stronger control", "three score signals"), "five reader signals over the stronger control": ("five reader signals", "stronger control"),
             "stronger control + reader signals over the reader signals": ("stronger control + five reader signals", "five reader signals")}
    for src in SOURCES:
        if f"{src}/sigma" in z:
            base = np.column_stack([S, z[f"{src}/mu"]]); P[f"{src}: control"] = oof(base); P[f"{src}: control + dispersion"] = oof(np.column_stack([base, z[f"{src}/sigma"]])); comps[f"dispersion of {src} over the stronger control"] = (f"{src}: control + dispersion", f"{src}: control")
    head = {"reranker": rr, "k": k}; idx = np.random.default_rng(98).integers(0, n, (BOOT, n))
    for name, p in P.items():
        rows.append({**head, "kind": "auroc", "name": name, "value": float(auroc(p, ub))})
    for c, (a, b) in comps.items():
        dd = np.array([auroc(P[a][i], ub[i]) - auroc(P[b][i], ub[i]) for i in idx]); est = auroc(P[a], ub) - auroc(P[b], ub); lo, hi = np.percentile(dd, [2.5, 97.5]); rows.append({**head, "kind": "difference", "name": c, "value": float(est), "lo": float(lo), "hi": float(hi), "reading": label(est, lo, hi, MARGIN)})
    rows.append({**head, "kind": "reader", "name": "share of unanswerable questions with an answer that does not decline", "value": float(1 - z["declined"][ub].mean())})
    rows.append({**head, "kind": "reader", "name": "share of answerable questions with an answer that declines", "value": float(z["declined"][~ub].mean())})
    rng = np.random.default_rng(SEED); a, b = int(0.4 * n), int(0.7 * n); acc = []
    for _ in range(SPLITS):
        perm = rng.permutation(n); fit, cal, test = perm[:a], perm[a:b], perm[b:]; risk = A.combination(np.asarray(S, float).reshape(n, -1), u, fit)[0]; best = None
        for share in SKIPS:                                   # the cut stops the given share of the fitting questions with the highest predicted risk
            c = np.quantile(risk[fit], 1 - share); ca = cal[~ub[cal]]; w = int((risk[ca] >= c).sum())
            if len(ca) and (1.0 if w >= len(ca) else beta.ppf(1 - DELTA / len(SKIPS), w + 1, len(ca) - w)) <= LOSS:
                best = c
        stop = risk[test] >= best if best is not None else np.zeros(len(test), bool); acc.append((float(stop[ub[test]].mean()), float(stop[~ub[test]].mean()), best is not None))
    acc = np.array(acc, float); rows += [{**head, "kind": "filter", "name": "unanswerable questions stopped before the reader", "value": float(acc[:, 0].mean())}, {**head, "kind": "filter", "name": "answerable questions stopped (bound 0.10)", "value": float(acc[:, 1].mean())},
                                         {**head, "kind": "filter", "name": "splits where a cut passes", "value": float(acc[:, 2].mean())}, {**head, "kind": "filter", "name": "splits where more than 0.10 of the answerable are stopped", "value": float((acc[:, 1] > LOSS).mean())}]
    ROWS.mkdir(parents=True, exist_ok=True); json.dump(rows, open(ROWS / f"rows_{rr}_k{k}.json", "w")); return f"{rr} k{k}: {n} questions, {int(u.sum())} unanswerable"


def table():
    d = pd.DataFrame([r for f in sorted(ROWS.glob("rows_*.json")) for r in json.load(open(f))]); print("DeclineCraft, reader Qwen2.5-7B; label: the question is unanswerable (300 of 1,000)\n")
    for (rr, k), g in d.groupby(["reranker", "k"]):
        print(f"{rr}, first {k} passages")
        for _, r in g.iterrows():
            print(f"  [{r['kind']:10s}] {r['name']:70s} " + (f"{r['value']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] {r['reading']}" if r["kind"] == "difference" else f"{r['value']:.4f}"))
        print()
    f = d[(d.kind == "filter") & (d.name == "unanswerable questions stopped before the reader")]; b = d[(d.kind == "auroc") & d.name.str.startswith("best score")]
    print("reading of the note: the filter serves (stops at least a quarter of the unanswerable in both re-rankers):", bool((f.groupby("reranker").value.min() >= 0.25).all()), "| AUROC of the best score below 0.6 somewhere:", bool((b.value < 0.6).any()))


if __name__ == "__main__":
    if ARGS[0] == "features":
        features()
    elif ARGS[0] == "run":
        print(run(ARGS[1], ARGS[2]))
    elif ARGS[0] == "all":
        for rr in RERANKERS:
            for k in DEPTHS:
                print(run(rr, k), flush=True)
    else:
        table()
