"""The dispersion against the stronger control of ``p135`` extended with features of the shape of the score list (plan: ``p149_NOTA_2026-12-26.md``).

Usage: python p149_shape_features_in_the_control.py run <re-ranker> <reader> <collection> <depth> | all [workers] | table
"""
import json
import string
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import skew

import p135_sigma_against_stronger_cheap_control as P

ARGS, H, DATA, BOOT, SOURCES, FIRST, A, F, auroc, label, holm = P.ARGS, P.H, P.DATA, P.BOOT, P.SOURCES, P.FIRST, P.A, P.F, P.auroc, P.label, P.holm
ROWS = H / "p149"
COMPARISONS = {"shape features over the stronger control, logistic": ("L3", "L2"), "shape features over the stronger control, boosted trees": ("G3", "G2"),
               "sigma over the control with shape features, logistic": ("L3s", "L3"), "sigma over the control with shape features, boosted trees": ("G3s", "G3"),
               "sigma over the control with shape features + reader confidence, logistic": ("L3cs", "L3c"), "sigma over the control with shape features + reader confidence, boosted trees": ("G3cs", "G3c"),
               "sigma over the control with shape features, logistic, transfer": ("T3s", "T3")}


def shape(rr, data, qid):
    """The 15 features of the shape of the score list and the 5 of the surface of the query, per question in the order of ``qid``."""
    c = pd.read_csv(H / "ood2" / f"out_{rr}" / f"{data}_s1_candidates.csv", dtype={"query_id": str}, usecols=["query_id", "ce_deterministic"])
    plan = {q["qid"]: q["question"] for q in json.load(open(H / f"p98_{rr}" / data / "plan.json"))["queries"]}
    G = {q: np.sort(g.to_numpy(float))[::-1] for q, g in c.groupby("query_id", sort=False)["ce_deterministic"]}
    tau = np.percentile([G[q][0] for q in map(str, qid)], 90); out = []
    for q in map(str, qid):
        s = G[q]; p = 1 / (1 + np.exp(-s)); t, r = s[:50], np.arange(min(50, len(s)))
        rate = -np.polyfit(r, np.log(np.maximum(p[:len(r)], 1e-12)), 1)[0]; text = plan[q]; words = text.split()
        out.append([s[0] - np.percentile(s, 99), s[0] - s[9], s[:10].std(), np.polyfit(r, t, 1)[0], s[:3].mean() - s[9:30].mean(), rate, np.percentile(s, 99), (p > 0.8).sum(), (p > 0.7).sum(),
                    skew(t), p[:5].sum() / (p[:100].sum() + 1e-12), np.abs(np.diff(t, 2)).max(), (s > tau).sum(), s[0] - tau, (s[0] - s[1]) / (s[0] - s[9] + 1e-9),
                    len(text), len(words), float(any(ch.isdigit() for ch in text)), sum(ch in string.punctuation for ch in text), float(np.mean([len(w) for w in words]))])
    return np.array(out, float)


def load(rr, reader, data, k):
    z = P.load(rr, reader, data, k); z["shape"] = shape(rr, data, z["qid"]); return z


def run(rr, reader, data, k):
    k = int(k); z = load(rr, reader, data, k); y = z["y"].astype(float); yb = y.astype(bool); logit = lambda X, yy, fit: A.combination(X, yy, fit)[0]; rows = []
    others = [load(rr, reader, o, k) for o in DATA if o != data]; yo = np.concatenate([o["y"] for o in others]).astype(float)
    idx = np.random.default_rng(98).integers(0, len(y), (BOOT, len(y)))
    for src in SOURCES:
        if f"{src}/sigma" not in z or any(f"{src}/sigma" not in o for o in others):
            continue
        b2 = lambda q: np.column_stack([q["score"], q[f"{src}/mu"], q["stats"], q["more"]]); b3 = lambda q: np.column_stack([b2(q), q["shape"]]); sd = lambda q: q[f"{src}/sigma"]; cf = z["conf"]
        M = {"L2": (logit, b2(z)), "G2": (P.trees, b2(z)), "L3": (logit, b3(z)), "G3": (P.trees, b3(z)), "L3s": (logit, np.column_stack([b3(z), sd(z)])), "G3s": (P.trees, np.column_stack([b3(z), sd(z)])),
             "L3c": (logit, np.column_stack([b3(z), cf])), "L3cs": (logit, np.column_stack([b3(z), cf, sd(z)])), "G3c": (P.trees, np.column_stack([b3(z), cf])), "G3cs": (P.trees, np.column_stack([b3(z), cf, sd(z)]))}
        Q = {n: P.inside(fn, X, y, z["fold"]) for n, (fn, X) in M.items()}
        for n, with_sd in (("T3", False), ("T3s", True)):
            build = lambda q: np.column_stack([b3(q), sd(q)]) if with_sd else b3(q)
            Q[n] = logit(np.vstack([build(o) for o in others] + [build(z)]), np.concatenate([yo, y]), np.arange(len(yo)))[len(yo):]
        for c, (a, b) in COMPARISONS.items():
            dd = np.array([auroc(Q[a][i], yb[i]) - auroc(Q[b][i], yb[i]) for i in idx]); est = auroc(Q[a], yb) - auroc(Q[b], yb); lo, hi = np.percentile(dd, [2.5, 97.5])
            rows.append({"reranker": rr, "reader": reader, "data": data, "k": k, "source": src, "comparison": c, "auroc_with": float(auroc(Q[a], yb)), "auroc_without": float(auroc(Q[b], yb)),
                         "delta": float(est), "lo": float(lo), "hi": float(hi), "p": float(min(max(2 * min(np.mean(dd <= 0), np.mean(dd >= 0)), 1 / BOOT), 1.0))})
    ROWS.mkdir(parents=True, exist_ok=True); json.dump(rows, open(ROWS / f"rows_{rr}_{reader}_{data}_k{k}.json", "w")); return f"{rr} {reader} {data} k{k}: {len(rows)} comparisons"


def star(c):
    return run(*c)


def table():
    d = pd.DataFrame([r for f in sorted(ROWS.glob("rows_*.json")) for r in json.load(open(f))]); d["family"] = np.where(d.reader.isin(FIRST), "first two readers", "later reader configurations")
    d["reading"] = [label(e, lo, hi, P.MARGIN) for e, lo, hi in zip(d.delta, d.lo, d.hi)]; print(f"{d.groupby(['reranker', 'reader', 'data', 'k']).ngroups} conditions; label: exact match; 'higher' after Holm inside each family, with the margin of {P.MARGIN}\n")
    for (rr, fam), g in d.groupby(["reranker", "family"], sort=True):
        print(f"{rr}, {fam}")
        for src in SOURCES:
            for c in COMPARISONS:
                x = g[(g.source == src) & (g.comparison == c)]
                if len(x) == 0 or (c.startswith("shape") and src != "laplace_unit"):
                    continue
                ok = (holm(x.p.to_numpy()) < 0.05) & (x.reading == "higher").to_numpy()
                print(f"  {src if not c.startswith('shape') else '':13s} {c:78s} " + " | ".join(f"{t} {int(ok[(x.data == t).to_numpy()].sum())} of {int((x.data == t).sum())} (mean {x[x.data == t].delta.mean():+.4f})" for t in DATA))
        print()


if __name__ == "__main__":
    if ARGS[0] == "run":
        print(run(*ARGS[1:5]))
    elif ARGS[0] == "all":
        import p134_certified_cuts as P134
        done = {f.stem for f in ROWS.glob("rows_*.json")} if ROWS.exists() else set(); todo = [c for c in P134.every() if f"rows_{c[0]}_{c[1]}_{c[2]}_k{c[3]}" not in done]
        with Pool(int(ARGS[1]) if len(ARGS) > 1 else 4) as pool:
            for h in pool.imap_unordered(star, todo):
                print(h, flush=True)
    else:
        table()
