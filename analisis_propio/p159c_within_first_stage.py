"""The comparisons of ``p159`` fitted inside each first stage (note: ``p159c_NOTA_2026-12-28.md``; not planned).

Each of the 16 conditions (dense or hybrid first stage, two re-rankers, TriviaQA and PopQA, 5 and 10 passages, reader
Qwen2.5-7B, label of the judge) is analysed with its own 3,000 questions: detection with the combinations fitted out of fold,
and the certified decision of ``p134`` on 100 splits.  ``gate`` runs the detection on one development condition and compares
it with the areas stored by ``p147``.

Usage: python p159c_within_first_stage.py gate | all [workers] | table
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

ARG = sys.argv[1:]; sys.argv = sys.argv[:1] + ["table"]
import p159b_confirmation_other_first_stage as B  # noqa: E402

C, J = B.C, B.J; P134, P135, A, auroc, label = C.P134, J.P135, C.A, C.auroc, C.label
ROWS, BOOT, MARGIN, TARGET, SOURCES = B.W / "rows_within", 2000, 0.01, 0.30, ("public", "laplace", "laplace_unit")


def detection(z):
    """Areas and paired differences of one condition, every combination fitted out of fold."""
    y = z["y"].astype(float); yb = y.astype(bool); fit = lambda X: P135.inside(lambda Q, yy, f: A.combination(Q, yy, f)[0], X, y, z["fold"])
    P = {"after": -np.asarray(z["weak_conf"], float).reshape(len(y), -1)[:, 0], "after strong": fit(z["conf"]), "before strong": fit(z["score"]), "both strong": fit(np.column_stack([z["score"], z["conf"]]))}
    comps = {"reader set over the mean log-probability": ("after strong", "after"), "reader set minus set before generation": ("after strong", "before strong"), "both sets over the reader set": ("both strong", "after strong")}
    for src in SOURCES:
        if f"{src}/sigma" in z:
            base = np.column_stack([z["score"], z[f"{src}/mu"]]); P[f"{src} base"] = fit(base); P[f"{src} sigma"] = fit(np.column_stack([base, z[f"{src}/sigma"]])); comps[f"{src} over the set before generation"] = (f"{src} sigma", f"{src} base")
    idx = np.random.default_rng(159).integers(0, len(y), (BOOT, len(y))); rows = []
    for c, (a, b) in comps.items():
        d = np.array([auroc(P[a][i], yb[i]) - auroc(P[b][i], yb[i]) for i in idx]); est = auroc(P[a], yb) - auroc(P[b], yb); lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"kind": "detection", "name": c, "with": float(auroc(P[a], yb)), "without": float(auroc(P[b], yb)), "delta": float(est), "lo": float(lo), "hi": float(hi), "reading": label(est, lo, hi, MARGIN)})
    return rows


def decision(z):
    """The certified rule of ``p134`` at the target, all the calibration group, on its 100 splits."""
    y = z["y"].astype(float); R, S = z["conf"], z["score"]; n = len(y); a, b = int(0.4 * n), int(0.7 * n); rng = np.random.default_rng(P134.SEED); inf = np.array([np.inf]); acc = {}
    for _ in range(P134.SPLITS):
        perm = rng.permutation(n); fit, cal, test = perm[:a], perm[a:b], perm[b:]; rng.random(n)
        risk = A.combination(S, y, fit)[0]; combo = -A.combination(np.column_stack([S, R]), y, fit)[0]; conf = -A.combination(R, y, fit)[0]
        cuts1 = np.array([np.inf] + [np.quantile(risk[fit], 1 - s) for s in P134.SKIPS[1:]]); sig = {"conf": conf, "combo": combo}; cuts2 = {s: np.quantile(v[fit], 1 - P134.SHARES) for s, v in sig.items()}
        for name, s in zip(P134.POLICIES[:2], ("conf", "combo")):
            c = P134.choose(*P134.counts(risk, sig[s], y, cal, inf, cuts2[s]), TARGET, P134.DELTA / len(P134.SHARES)); acc.setdefault(name, []).append(P134.measure(risk, sig[s], y, test, np.inf, cuts2[s][c[1]]) if c else (0.0, 0.0, 0.0, 0))
        for name, s in zip(P134.POLICIES[2:4], ("conf", "combo")):
            c = P134.choose(*P134.counts(risk, sig[s], y, cal, cuts1, cuts2[s]), TARGET, P134.DELTA / (len(P134.SKIPS) * len(P134.SHARES))); acc.setdefault(name, []).append(P134.measure(risk, sig[s], y, test, cuts1[c[0]], cuts2[s][c[1]]) if c else (0.0, 0.0, 0.0, 0))
    rows = []
    for name, v in acc.items():
        v = np.array(v, float); avoided, correct, wrong, delivered = v.T; some = delivered > 0
        rows.append({"kind": "decision", "name": name, "calls_avoided": float(avoided.mean()), "correct": float(correct.mean()), "empty": float(1 - some.mean()), "error": float(wrong.sum() / delivered.sum()) if delivered.sum() else float("nan"),
                     "above": float(np.mean(wrong[some] / delivered[some] > TARGET)) if some.any() else 0.0})
    return rows


def run(s, rr, data, k):
    z = B.new(rr, f"{data}_{s}", int(k)); head = {"stage": s, "reranker": rr, "data": data, "k": int(k)}
    ROWS.mkdir(parents=True, exist_ok=True); json.dump([dict(head, **r) for r in detection(z) + decision(z)], open(ROWS / f"rows_{s}_{rr}_{data}_k{k}.json", "w")); return f"{s} {rr} {data} k{k}"


def gate():
    """The detection code on a development condition must give the areas stored by ``p147`` for ``p140``."""
    worst = 0.0
    for rr, reader, data, k in (("minilm6", "qwen7b", "popqa", 5), ("bgem3", "qwen7b", "triviaqa", 10)):
        got = {r["name"]: r for r in detection(C.P140.load(rr, reader, data, k))}; S = json.load(open(J.W / "p140" / f"detect_{rr}_{reader}_{data}_k{k}.json")); S = S["rows"] if isinstance(S, dict) else S
        for r in S:
            for mine, theirs in (("reader set minus set before generation", "after strong minus before strong"), ("both sets over the reader set", "both strong minus after strong")):
                if r.get("comparison", r.get("name")) == theirs:
                    worst = max(worst, abs(r["delta"] - got[mine]["delta"]))
    print(f"largest difference with the differences stored by p147: {worst:.2e}"); print("GATE PASSED" if 0 < worst + 1 and worst < 1e-12 else "GATE FAILED")


def table():
    gate(); d = pd.DataFrame([r for f in sorted(ROWS.glob("rows_*.json")) for r in json.load(open(f))]); det, dec = d[d.kind == "detection"], d[d.kind == "decision"]
    print("\nNOT PLANNED (chosen after reading out/p159b_report.txt). Everything fitted inside the 3,000 questions of each first stage: detection out of fold, decision on 100 splits. Reader Qwen2.5-7B, label of the judge.\n")
    cnt = lambda x: f"higher in {int((x.reading == 'higher').sum())} of {len(x)}, lower in {int((x.reading == 'lower').sum())} (mean {x.delta.mean():+.4f})"
    for s in B.STAGES:
        x = det[det.stage == s]; print(f"== first stage: {s} ==")
        for name in list(dict.fromkeys(x.name)):
            for data in C.DATA:
                v = x[(x.name == name) & (x.data == data)]; print(f"  {name:44s} {data:8s} {cnt(v)}; areas {v['without'].mean():.4f} -> {v['with'].mean():.4f}")
        for name in P134.POLICIES[:4]:
            for data in C.DATA:
                v = dec[(dec.stage == s) & (dec.name == name) & (dec.data == data)]
                print(f"  decision, {name:40s} {data:8s} pooled error above {TARGET} in {int((v.error > TARGET).sum())} of {len(v)} (largest {v.error.max():.4f}); splits above the target: largest share {v.above.max():.2f}; splits that deliver nothing {v['empty'].mean():.2f}; calls avoided {v.calls_avoided.mean():.3f}; correct {v.correct.mean():.3f}")
        print()
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); print("Every condition:"); print(det[["stage", "data", "reranker", "k", "name", "with", "without", "delta", "lo", "hi", "reading"]].round(4).to_string(index=False))


if __name__ == "__main__":
    if ARG[0] == "all":
        with Pool(int(ARG[1]) if len(ARG) > 1 else 4) as pool:
            for h in pool.starmap(run, B.CONDITIONS):
                print(h, flush=True)
    else:
        {"gate": gate, "table": table}[ARG[0]]()
