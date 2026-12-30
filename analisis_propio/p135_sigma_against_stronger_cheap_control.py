"""The dispersion of a source against a stronger cheap control built from the scores (plan: ``p135_NOTA_2026-12-25.md``).

The control adds to the features of ``p127`` the sorted list of deterministic scores, BM25 and lengths.  A logistic
regression (that of ``p98b``) and gradient-boosted trees are fitted on it with and without the dispersion.

Usage: python p135_sigma_against_stronger_cheap_control.py run <re-ranker> <reader> <collection> <depth> | all [workers] | gate | table
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
sys.path.insert(0, str(HERE))
import p114_abstention_three_groups as A  # noqa: E402
import p114_features as F  # noqa: E402
import p127_laplace_against_score_statistics as P127  # noqa: E402
from p1_erce_holm import holm  # noqa: E402
from p2_sigma_information import auroc  # noqa: E402
from p97_sigma_predicted_from_mean import label  # noqa: E402

DATA, BOOT, MARGIN, SEED = ("nq", "hotpotqa", "triviaqa", "popqa"), 2000, 0.01, 135
SOURCES, FIRST = ("public", "laplace", "laplace_unit"), ("qwen7b", "phi35")
H = Path.home() / "replica_cohen"; ROWS = H / "p135"
RANKS = list(range(25)) + list(range(29, 200, 10))
COMPARISONS = {"stronger control over score + mean + statistics": ("L2", "L1"), "sigma over score + mean + statistics (p127)": ("L1s", "L1"),
               "sigma over the stronger control, logistic": ("L2s", "L2"), "sigma over the stronger control, boosted trees": ("G2s", "G2"),
               "sigma over the stronger control + reader confidence, logistic": ("L2cs", "L2c"), "sigma over the stronger control + reader confidence, boosted trees": ("G2cs", "G2c"),
               "sigma over the stronger control, logistic, transfer": ("T2s", "T2")}


def control(rr, data, qid, k):
    """Features of the stronger control beyond those of ``p127``, per question in the order of ``qid``."""
    c = pd.read_csv(H / "ood2" / f"out_{rr}" / f"{data}_s1_candidates.csv", dtype={"query_id": str, "doc_name": str}, usecols=["query_id", "doc_name", "cand_rank_bm25", "bm25_score", "ce_deterministic"])
    plan = {q["qid"]: q for q in json.load(open(H / f"p98_{rr}" / data / "plan.json"))["queries"]}; T = json.load(open(H / f"p98_{rr}" / data / "texts.json"))
    text = lambda d: T[d] if isinstance(T[d], str) else T[d]["title"] + " " + T[d]["text"]            # NQ stores title and text as one string
    words = lambda d: len(text(d).split()) if d in T else 0
    G = {q: g for q, g in c.groupby("query_id", sort=False)}; out = []
    for q in map(str, qid):
        g = G[q]; det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); s = det[o]; d = s[:k]
        bm, rank, docs = g["bm25_score"].to_numpy(float)[o], g["cand_rank_bm25"].to_numpy(float)[o], g["doc_name"].to_numpy()[o]
        full = np.full(200, s[-1]); full[:min(200, len(s))] = s[:200]; lens = [words(x) for x in docs[:k]]
        out.append([d.std() / (np.abs(d).mean() + 1e-9), s.std() / (np.abs(s).mean() + 1e-9)] + list(full[RANKS])
                   + [bm[0], bm[:k].mean(), bm.max(), bm.std(), rank[0], rank[:k].mean(), len(plan[q]["question"].split()), lens[0], float(np.mean(lens))])
    return np.array(out)


def trees(X, y, fit):
    """Predicted probability of a wrong answer for every question, from boosted trees fitted on ``fit`` only."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=1.0, max_iter=500, early_stopping=True,
                                       validation_fraction=0.2, n_iter_no_change=20, random_state=SEED).fit(X[fit], y[fit])
    return m.predict_proba(X)[:, 1]


def inside(fn, X, y, fold):
    z = np.zeros(len(y))
    for f in np.unique(fold):
        z[fold == f] = fn(X, y, np.flatnonzero(fold != f))[fold == f]
    return z


def load(rr, reader, data, k):
    z = F.load(rr, reader, data, k); z["stats"] = P127.statistics(rr, data, z["qid"], k); z["more"] = control(rr, data, z["qid"], k); return z


def run(rr, reader, data, k):
    k = int(k); z = load(rr, reader, data, k); y = z["y"].astype(float); yb = y.astype(bool); logit = lambda X, yy, fit: A.combination(X, yy, fit)[0]; rows = []
    others = [load(rr, reader, o, k) for o in DATA if o != data]; yo = np.concatenate([o["y"] for o in others]).astype(float)
    idx = np.random.default_rng(98).integers(0, len(y), (BOOT, len(y)))
    for src in SOURCES:
        if f"{src}/sigma" not in z or any(f"{src}/sigma" not in o for o in others):
            continue
        b1 = lambda q: np.column_stack([q["score"], q[f"{src}/mu"], q["stats"]]); b2 = lambda q: np.column_stack([b1(q), q["more"]]); sd = lambda q: q[f"{src}/sigma"]; cf = z["conf"]
        M = {"L1": (logit, b1(z)), "L1s": (logit, np.column_stack([b1(z), sd(z)])), "L2": (logit, b2(z)), "L2s": (logit, np.column_stack([b2(z), sd(z)])),
             "L2c": (logit, np.column_stack([b2(z), cf])), "L2cs": (logit, np.column_stack([b2(z), cf, sd(z)])),
             "G2": (trees, b2(z)), "G2s": (trees, np.column_stack([b2(z), sd(z)])), "G2c": (trees, np.column_stack([b2(z), cf])), "G2cs": (trees, np.column_stack([b2(z), cf, sd(z)]))}
        P = {n: inside(fn, X, y, z["fold"]) for n, (fn, X) in M.items()}
        for n, with_sd in (("T2", False), ("T2s", True)):
            build = lambda q: np.column_stack([b2(q), sd(q)]) if with_sd else b2(q)
            P[n] = logit(np.vstack([build(o) for o in others] + [build(z)]), np.concatenate([yo, y]), np.arange(len(yo)))[len(yo):]
        for c, (a, b) in COMPARISONS.items():
            dd = np.array([auroc(P[a][i], yb[i]) - auroc(P[b][i], yb[i]) for i in idx]); est = auroc(P[a], yb) - auroc(P[b], yb); lo, hi = np.percentile(dd, [2.5, 97.5])
            rows.append({"reranker": rr, "reader": reader, "data": data, "k": k, "source": src, "comparison": c, "auroc_with": float(auroc(P[a], yb)), "auroc_without": float(auroc(P[b], yb)),
                         "delta": float(est), "lo": float(lo), "hi": float(hi), "p": float(min(max(2 * min(np.mean(dd <= 0), np.mean(dd >= 0)), 1 / BOOT), 1.0))})
    ROWS.mkdir(parents=True, exist_ok=True); json.dump(rows, open(ROWS / f"rows_{rr}_{reader}_{data}_k{k}.json", "w")); return f"{rr} {reader} {data} k{k}: {len(rows)} comparisons"


def star(c):
    return run(*c)


def every():
    return sorted(tuple(f.stem.split("_")[:3]) + (f.stem.split("_")[3][1:],) for f in F.STORE.glob("*.npz"))


def frame():
    return pd.DataFrame([r for f in sorted(ROWS.glob("rows_*.json")) for r in json.load(open(f))])


def gate():
    import re
    d = frame(); d = d[(d.comparison == "sigma over score + mean + statistics (p127)") & d.reader.isin(FIRST)]; worst, n = 0.0, 0
    for rr in d.reranker.unique():
        text = (HERE / "out" / f"p127_laplace_against_statistics_{rr}.txt").read_text()
        for src in SOURCES:
            if f"== {src} ==" not in text:
                continue
            block = text.split(f"== {src} ==")[1].split("\n== ")[0]
            for m in re.finditer(r"sigma over score \+ mean \+ statistics\s+(\w+)\s+(\w+)\s+k(\d+)\s+(\S+) \[", block):
                r = d[(d.reranker == rr) & (d.source == src) & (d.data == m[1]) & (d.reader == m[2]) & (d.k == int(m[3]))]
                if len(r):
                    worst = max(worst, abs(float(m[4]) - round(float(r.delta.iloc[0]), 4))); n += 1
    print(f"{n} differences 'sigma over score + mean + statistics' compared with the committed outputs of p127; largest absolute difference {worst:.3g}")
    print("GATE PASSED" if n and worst < 5e-5 else "GATE FAILED"); return bool(n) and worst < 5e-5


def table():
    if not gate():
        return
    d = frame(); d["family"] = np.where(d.reader.isin(FIRST), "first two readers", "later reader configurations")
    d["reading"] = [label(e, lo, hi, MARGIN) for e, lo, hi in zip(d.delta, d.lo, d.hi)]
    print(f"\n{d[['reranker', 'reader', 'data', 'k']].drop_duplicates().shape[0]} conditions.  Gain in AUROC for detecting wrong answers; per collection: conditions 'higher' after Holm at 0.05 inside the family, of the conditions, and mean gain.\n")
    for (rr, fam), g in d.groupby(["reranker", "family"], sort=True):
        print(f"{rr}, {fam}: {g[['reader', 'data', 'k']].drop_duplicates().shape[0]} conditions")
        for src in SOURCES:
            for c in COMPARISONS:
                x = g[(g.source == src) & (g.comparison == c)]
                if len(x) == 0 or (src != SOURCES[0] and c == "stronger control over score + mean + statistics" and src != "laplace_unit"):
                    continue
                ok = (holm(x.p.to_numpy()) < 0.05) & (x.reading == "higher").to_numpy()
                print(f"  {src:13s} {c:66s} " + " | ".join(f"{t} {int(ok[(x.data == t).to_numpy()].sum())} of {int((x.data == t).sum())} (mean {x[x.data == t].delta.mean():+.4f})" for t in DATA))
        print()
    x = d[(d.source == "laplace_unit") & d.comparison.str.startswith("sigma over the stronger control") & (d.data == "popqa")].sort_values(["reranker", "reader", "k", "comparison"])
    print("Laplace with unit weights on PopQA, every condition:")
    for _, r in x.iterrows():
        print(f"  {r.reranker:8s} {r.reader:10s} k{r.k:<3d} {r.comparison:66s} {r.auroc_without:.4f} -> {r.auroc_with:.4f}  {r.delta:+.4f} [{r.lo:+.4f}; {r.hi:+.4f}] {r.reading}")
    d.to_csv(HERE / "out" / "p135_summary.csv", index=False)


if __name__ == "__main__":
    if ARGS[0] == "run":
        print(run(*ARGS[1:5]))
    elif ARGS[0] == "all":
        with Pool(int(ARGS[1]) if len(ARGS) > 1 else 6) as pool:
            todo = [c for c in every() if not (ROWS / f"rows_{c[0]}_{c[1]}_{c[2]}_k{c[3]}.json").exists()]
            for h in pool.imap_unordered(star, todo):
                print(h, flush=True)
    else:
        {"gate": gate, "table": table}[ARGS[0]]()
