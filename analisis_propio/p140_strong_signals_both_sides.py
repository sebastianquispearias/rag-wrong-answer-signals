"""Detection and certified decision with the strong sets of signals before and after generation (plan: ``p140_NOTA_2026-12-26.md``).

Usage: python p140_strong_signals_both_sides.py detect <re-ranker> <reader> <collection> <depth> | decide <...> | all [workers] | table
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import p134_certified_cuts as P134

ARGS = P134.ARGS
HERE = Path(__file__).resolve().parent
import p114_abstention_three_groups as A  # noqa: E402
import p114_features as F  # noqa: E402
import p135_sigma_against_stronger_cheap_control as P135  # noqa: E402
import p139_reader_signals_and_length as P139  # noqa: E402
from p1_erce_holm import holm  # noqa: E402
from p2_sigma_information import auroc  # noqa: E402
from p97_sigma_predicted_from_mean import label  # noqa: E402

H = Path.home() / "replica_cohen"; ROWS = H / "p140"; BOOT, MARGIN = 2000, 0.01
P134.NAME, P134.ROWS = "p140_certified_cuts", "p140_rows"


def reader_signals(rr, reader, data, k, qid):
    """The five probability signals and the number of tokens of ``p139``, per question, a higher value meaning a riskier answer."""
    f = H / f"p98_{rr}" / data / f"confidence_{P139.FILE.get(reader, reader)}.jsonl"
    if not f.exists():
        f = H / f"p98_{rr}" / data / f"confidence_{reader}.jsonl"
    C = {(r["qid"], r["k"]): r for r in map(json.loads, open(f))}; R = [C.get((str(q), k), {}) for q in qid]; cols = []
    for field, sign in P139.SIGNALS.values():
        v = np.array([r.get(field, np.nan) for r in R], float); worst = np.nanmin(v) if sign < 0 else np.nanmax(v); cols.append(sign * np.where(np.isfinite(v), v, worst))
    return np.column_stack(cols)


def load(rr, reader, data, k):
    """A condition with the strong set before generation under ``score`` and the strong reader set under ``conf``."""
    z = P135.load(rr, reader, data, int(k)); z["weak_score"], z["weak_conf"] = z["score"], z["conf"]
    z["score"] = np.column_stack([z["score"], z["stats"], z["more"]]); z["conf"] = reader_signals(rr, reader, data, int(k), z["qid"]); return z


P134.LOAD = load


def detect(rr, reader, data, k):
    k = int(k); z = load(rr, reader, data, k); y = z["y"].astype(float); yb = y.astype(bool); fit = lambda X: P135.inside(lambda Q, yy, f: A.combination(Q, yy, f)[0], X, y, z["fold"])
    P = {"before": fit(z["weak_score"]), "before strong": fit(z["score"]), "after": -z["weak_conf"], "after strong": fit(z["conf"]),
         "both": fit(np.column_stack([z["weak_score"], z["weak_conf"]])), "both strong": fit(np.column_stack([z["score"], z["conf"]]))}
    comps = {"after minus before (p98b)": ("after", "before"), "after strong minus before strong": ("after strong", "before strong"), "before strong minus after (p98b)": ("before strong", "after"),
             "both strong minus after strong": ("both strong", "after strong"), "both strong minus both (p98b)": ("both strong", "both")}
    idx = np.random.default_rng(98).integers(0, len(y), (BOOT, len(y))); rows = []
    for c, (a, b) in comps.items():
        dd = np.array([auroc(P[a][i], yb[i]) - auroc(P[b][i], yb[i]) for i in idx]); est = auroc(P[a], yb) - auroc(P[b], yb); lo, hi = np.percentile(dd, [2.5, 97.5])
        rows.append({"reranker": rr, "reader": reader, "data": data, "k": k, "comparison": c, "delta": float(est), "lo": float(lo), "hi": float(hi), "p": float(min(max(2 * min(np.mean(dd <= 0), np.mean(dd >= 0)), 1 / BOOT), 1.0)),
                     **{f"auroc {n}": float(auroc(v, yb)) for n, v in P.items()}})
    ROWS.mkdir(parents=True, exist_ok=True); json.dump(rows, open(ROWS / f"detect_{rr}_{reader}_{data}_k{k}.json", "w")); return f"detect {rr} {reader} {data} k{k}"


def one(c):
    return detect(*c) + " | " + P134.run(*c)[:40]


def table():
    d = pd.DataFrame([r for f in sorted(ROWS.glob("detect_*.json")) for r in json.load(open(f))]); d["family"] = np.where(d.reader.isin(P135.FIRST), "first two readers", "later reader configurations")
    d["reading"] = [label(e, lo, hi, MARGIN) for e, lo, hi in zip(d.delta, d.lo, d.hi)]; cols = [c for c in d.columns if c.startswith("auroc ")]
    print(f"A. Detection of wrong answers, {d[['reranker', 'reader', 'data', 'k']].drop_duplicates().shape[0]} conditions.  Mean AUROC by collection:")
    m = d.drop_duplicates(["reranker", "reader", "data", "k"]).groupby(["reranker", "data"])[cols].mean().round(4); print(m.to_string()); print()
    print("Per collection: conditions 'higher' / 'lower' after Holm at 0.05 inside the family, of the conditions, and mean difference.\n")
    for (rr, fam), g in d.groupby(["reranker", "family"], sort=True):
        print(f"{rr}, {fam}")
        for c in dict.fromkeys(d.comparison):
            x = g[g.comparison == c]; h = holm(x.p.to_numpy()) < 0.05; up = h & (x.reading == "higher").to_numpy(); down = h & (x.reading == "lower").to_numpy()
            print(f"  {c:36s} " + " | ".join(f"{t} {int(up[(x.data == t).to_numpy()].sum())}/{int(down[(x.data == t).to_numpy()].sum())} of {int((x.data == t).sum())} ({x[x.data == t].delta.mean():+.4f})" for t in P135.DATA))
        print()
    d.to_csv(HERE / "out" / "p140_detection_summary.csv", index=False)
    print("B. Certified decision with the strong signals (protocol of p134):\n"); P134.table()


if __name__ == "__main__":
    if ARGS[0] == "detect":
        print(detect(*ARGS[1:5]))
    elif ARGS[0] == "decide":
        print(P134.run(*ARGS[1:5]))
    elif ARGS[0] == "all":
        with Pool(int(ARGS[1]) if len(ARGS) > 1 else 6) as pool:
            for h in pool.imap_unordered(one, P134.every()):
                print(h, flush=True)
    else:
        table()
