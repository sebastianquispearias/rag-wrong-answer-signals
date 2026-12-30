"""Stored signals of the reader other than the mean log-probability, the length of the answer and the token check (plan: ``p139_NOTA_2026-12-26.md``).

Usage: python p139_reader_signals_and_length.py run <re-ranker> <reader> <collection> <depth> | all [workers] | table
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
from p1_erce_holm import holm  # noqa: E402
from p2_sigma_information import auroc  # noqa: E402
from p97_sigma_predicted_from_mean import label  # noqa: E402

H = Path.home() / "replica_cohen"; ROWS = H / "p139"; BOOT, MARGIN, FIRST = 2000, 0.01, ("qwen7b", "phi35")
DATA = ("nq", "hotpotqa", "triviaqa", "popqa"); FILE = {"qwen14bmb": "qwen14b_mb", "qwen7bmb": "qwen7b_mb"}
SIGNALS = {"mean log-probability": ("lp_mean", -1), "lowest log-probability of a token": ("lp_min", -1), "probability of the first token": ("p_first", -1),
           "entropy of the first token": ("neg_entropy_first", -1), "margin of the first token": ("margin_first", -1), "number of tokens": ("n", 1)}
"""Name: stored field and the sign that makes a higher value mean a riskier answer."""


def run(rr, reader, data, k):
    k = int(k); z = F.load(rr, reader, data, k); y = z["y"].astype(float); yb = y.astype(bool); f = H / f"p98_{rr}" / data / f"confidence_{FILE.get(reader, reader)}.jsonl"
    if not f.exists():
        f = H / f"p98_{rr}" / data / f"confidence_{reader}.jsonl"
    C = {(r["qid"], r["k"]): r for r in map(json.loads, open(f))}; R = [C.get((str(q), k), {}) for q in z["qid"]]
    X = {}
    for name, (field, sign) in SIGNALS.items():
        v = np.array([r.get(field, np.nan) for r in R], float); worst = np.nanmin(v) if sign < 0 else np.nanmax(v); X[name] = sign * np.where(np.isfinite(v), v, worst)
    same = float(np.abs(-X["mean log-probability"] - z["conf"]).max()); greedy = np.array([bool(r.get("greedy", False)) for r in R])
    idx = np.random.default_rng(98).integers(0, len(y), (BOOT, len(y))); inside = lambda M: np.concatenate([[0.0]]) if M is None else _inside(M, y, z["fold"])
    P = dict(X); five = np.column_stack([X[n] for n in list(SIGNALS)[:5]]); length = X["number of tokens"]
    P["fit: mean log-probability"] = inside(X["mean log-probability"]); P["fit: length"] = inside(length); P["fit: mean log-probability + length"] = inside(np.column_stack([X["mean log-probability"], length]))
    P["fit: five probability signals"] = inside(five); P["fit: five probability signals + length"] = inside(np.column_stack([five, length]))
    comps = {**{f"{n} minus mean log-probability": (n, "mean log-probability") for n in list(SIGNALS)[1:]}, "five probability signals over mean log-probability": ("fit: five probability signals", "fit: mean log-probability"),
             "mean log-probability over length": ("fit: mean log-probability + length", "fit: length"), "five + length over mean log-probability + length": ("fit: five probability signals + length", "fit: mean log-probability + length")}
    rows = []
    for c, (a, b) in comps.items():
        dd = np.array([auroc(P[a][i], yb[i]) - auroc(P[b][i], yb[i]) for i in idx]); est = auroc(P[a], yb) - auroc(P[b], yb); lo, hi = np.percentile(dd, [2.5, 97.5])
        rows.append({"comparison": c, "auroc_a": float(auroc(P[a], yb)), "auroc_b": float(auroc(P[b], yb)), "delta": float(est), "lo": float(lo), "hi": float(hi), "p": float(min(max(2 * min(np.mean(dd <= 0), np.mean(dd >= 0)), 1 / BOOT), 1.0))})
    score = z["oof/score signals"]; g = greedy
    extra = {"largest_difference_with_stored_confidence": same, "share_token_check": float(g.mean()), "share_exactly_zero": float(np.mean(X["mean log-probability"] == 0)),
             "auroc_conf_all": float(auroc(X["mean log-probability"], yb)), "auroc_score_all": float(auroc(score, yb)),
             "auroc_conf_checked": float(auroc(X["mean log-probability"][g], yb[g])) if g.any() and yb[g].min() != yb[g].max() else float("nan"),
             "auroc_score_checked": float(auroc(score[g], yb[g])) if g.any() and yb[g].min() != yb[g].max() else float("nan"), "wrong_all": float(y.mean()), "wrong_checked": float(y[g].mean()) if g.any() else float("nan")}
    head = {"reranker": rr, "reader": reader, "data": data, "k": k}
    ROWS.mkdir(parents=True, exist_ok=True); json.dump({"rows": [dict(head, **r) for r in rows], "extra": dict(head, **extra)}, open(ROWS / f"rows_{rr}_{reader}_{data}_k{k}.json", "w")); return f"{rr} {reader} {data} k{k}"


def _inside(X, y, fold):
    z = np.zeros(len(y))
    for f in np.unique(fold):
        z[fold == f] = A.combination(X, y, np.flatnonzero(fold != f))[0][fold == f]
    return z


def star(c):
    return run(*c)


def every():
    return sorted(tuple(f.stem.split("_")[:3]) + (f.stem.split("_")[3][1:],) for f in F.STORE.glob("*.npz"))


def table():
    J = [json.load(open(f)) for f in sorted(ROWS.glob("rows_*.json"))]; d = pd.DataFrame([r for j in J for r in j["rows"]]); e = pd.DataFrame([j["extra"] for j in J])
    d["family"] = np.where(d.reader.isin(FIRST), "first two readers", "later reader configurations"); d["reading"] = [label(a, lo, hi, MARGIN) for a, lo, hi in zip(d.delta, d.lo, d.hi)]
    print(f"{len(e)} conditions; largest difference between the mean log-probability read here and the confidence stored in p114: {e.largest_difference_with_stored_confidence.max():.3g}")
    print("GATE PASSED" if e.largest_difference_with_stored_confidence.max() < 1e-9 else "GATE FAILED")
    print("\nAUROC for detecting wrong answers.  Per collection: conditions 'higher' / 'lower' after Holm at 0.05 inside the family, of the conditions, and mean difference.\n")
    for (rr, fam), g in d.groupby(["reranker", "family"], sort=True):
        print(f"{rr}, {fam}")
        for c in dict.fromkeys(d.comparison):
            x = g[g.comparison == c]; h = holm(x.p.to_numpy()) < 0.05; up = h & (x.reading == "higher").to_numpy(); down = h & (x.reading == "lower").to_numpy()
            print(f"  {c:56s} " + " | ".join(f"{t} {int(up[(x.data == t).to_numpy()].sum())}/{int(down[(x.data == t).to_numpy()].sum())} of {int((x.data == t).sum())} ({x[x.data == t].delta.mean():+.4f})" for t in DATA))
        print()
    print("Token check (every token of the answer is the most probable one) and the comparison of confidence with the score predictor on the answers that pass it:")
    e["gap_all"] = e.auroc_conf_all - e.auroc_score_all; e["gap_checked"] = e.auroc_conf_checked - e.auroc_score_checked
    print(f"  conditions with a share below 0.9: {int((e.share_token_check < 0.9).sum())}; sign of 'confidence minus score predictor' differs between all the answers and the checked ones in {int((np.sign(e.gap_all) != np.sign(e.gap_checked)).sum())} conditions")
    for _, r in e.sort_values("share_token_check").head(8).iterrows():
        print(f"  {r.reranker:8s} {r.reader:10s} {r['data']:9s} k{r.k:<3d} share that passes {r.share_token_check:.4f} | confidence exactly 0 in {r.share_exactly_zero:.4f} | all: confidence {r.auroc_conf_all:.4f}, score {r.auroc_score_all:.4f} | passing only: confidence {r.auroc_conf_checked:.4f}, score {r.auroc_score_checked:.4f}")
    d.to_csv(HERE / "out" / "p139_summary.csv", index=False); e.to_csv(HERE / "out" / "p139_token_check.csv", index=False)


if __name__ == "__main__":
    if ARGS[0] == "run":
        print(run(*ARGS[1:5]))
    elif ARGS[0] == "all":
        with Pool(int(ARGS[1]) if len(ARGS) > 1 else 4) as pool:
            for h in pool.imap_unordered(star, every()):
                print(h, flush=True)
    else:
        table()
