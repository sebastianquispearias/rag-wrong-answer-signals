"""The dispersion of a source against cheap statistics of the list of scores (plan: ``p127_NOTA_2026-12-25.md``).

Features of ``p114_features.py``; the statistics are computed from the deterministic scores of the 200
candidates of each question.  Logistic regression of ``p98b`` in its five folds, and fitted on the other
three collections for the transfer.

Usage: python p127_laplace_against_score_statistics.py <re-ranker>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p114_abstention_three_groups as A  # noqa: E402
import p114_features as F  # noqa: E402
from p1_erce_holm import holm  # noqa: E402
from p2_sigma_information import auroc  # noqa: E402
from p97_sigma_predicted_from_mean import label  # noqa: E402

DATA, READERS, DEPTHS, BOOT, MARGIN = ("nq", "hotpotqa", "triviaqa", "popqa"), ("qwen7b", "phi35"), (5, 10), 2000, 0.01
SOURCES = ("public", "laplace", "laplace_unit")
H = Path.home() / "replica_cohen"


def statistics(rr, data, qid, k):
    """Six statistics of the deterministic scores of the 200 candidates, per question, in the order of ``qid``."""
    c = pd.read_csv(H / "ood2" / f"out_{rr}" / f"{data}_s1_candidates.csv", dtype={"query_id": str}, usecols=["query_id", "ce_deterministic"])
    S = {q: np.sort(g.to_numpy(float))[::-1] for q, g in c.groupby("query_id", sort=False)["ce_deterministic"]}; out = []
    for q in qid:
        s = S[str(q)]; d = s[:k]; n = min(25, len(s))
        out.append([d.std(), d.std() / (abs(d.mean()) + 1e-9), d[0] - d[-1], s[0] - s[n - 1], s.std(), s.std() / (abs(s.mean()) + 1e-9)])
    return np.array(out)


def inside(X, y, fold):
    z = np.zeros(len(y))
    for f in np.unique(fold):
        z[fold == f] = A.combination(X, y, np.flatnonzero(fold != f))[0][fold == f]
    return z


def main(rr):
    Z = {}
    for d in DATA:
        for r in READERS:
            for k in DEPTHS:
                z = F.load(rr, r, d, k); z["stats"] = statistics(rr, d, z["qid"], k); Z[(d, r, k)] = z
    print(f"{rr}: gain in AUROC for detecting wrong answers; Holm at 0.05 over the 16 results of each line of the summary.  'stats' = six statistics of the list of deterministic scores.\n")
    for src in SOURCES:
        if not all(src in z["sources"] for z in Z.values()):
            continue
        comps = {"statistics over score + mean": ("B1", "B0"), "sigma over score + mean": ("B0s", "B0"), "sigma over score + mean + statistics": ("B1s", "B1"),
                 "sigma over score + mean + statistics + reader confidence": ("C1s", "C1"), "sigma over score + mean + statistics, transfer": ("T1s", "T1")}
        rows = {c: [] for c in comps}
        for (d, r, k), z in Z.items():
            y = z["y"].astype(float); yb = y.astype(bool); S, mu, sd, st, cf = z["score"], z[f"{src}/mu"], z[f"{src}/sigma"], z["stats"], z["conf"]
            M = {"B0": np.column_stack([S, mu]), "B0s": np.column_stack([S, mu, sd]), "B1": np.column_stack([S, mu, st]), "B1s": np.column_stack([S, mu, st, sd]),
                 "C1": np.column_stack([S, mu, st, cf]), "C1s": np.column_stack([S, mu, st, cf, sd])}
            P = {n: inside(X, y, z["fold"]) for n, X in M.items()}
            others = [(o, r, k) for o in DATA if o != d]; yo = np.concatenate([Z[o]["y"] for o in others]).astype(float)
            for n, cols in (("T1", ("stats",)), ("T1s", ("stats", "sd"))):
                build = lambda q: np.column_stack([q["score"], q[f"{src}/mu"], q["stats"]] + ([q[f"{src}/sigma"]] if "sd" in cols else []))
                P[n] = A.combination(np.vstack([build(Z[o]) for o in others] + [build(z)]), np.concatenate([yo, y]), np.arange(len(yo)))[0][len(yo):]
            idx = np.random.default_rng(98).integers(0, len(y), (BOOT, len(y)))
            for c, (a, b) in comps.items():
                dd = np.array([auroc(P[a][i], yb[i]) - auroc(P[b][i], yb[i]) for i in idx]); est = auroc(P[a], yb) - auroc(P[b], yb); lo, hi = np.percentile(dd, [2.5, 97.5])
                rows[c].append((d, r, k, est, lo, hi, min(max(2 * min(np.mean(dd <= 0), np.mean(dd >= 0)), 1 / BOOT), 1.0)))
        print(f"== {src} ==")
        for c, R in rows.items():
            h = holm(np.array([x[6] for x in R])); per = {}
            for x, hh in zip(R, h):
                ok = hh < 0.05 and label(x[3], x[4], x[5], MARGIN) == "higher"; per.setdefault(x[0], []).append((ok, x[3]))
            print(f"  {c:58s} " + " | ".join(f"{d} {sum(o for o, _ in v)} of {len(v)} (mean {np.mean([e for _, e in v]):+.4f})" for d, v in per.items()))
        for c in ("sigma over score + mean", "sigma over score + mean + statistics"):
            for x in rows[c]:
                if x[0] in ("hotpotqa", "popqa"):
                    print(f"      {c:38s} {x[0]:9s} {x[1]:7s} k{x[2]:<3d} {x[3]:+.4f} [{x[4]:+.4f}; {x[5]:+.4f}] {label(x[3], x[4], x[5], MARGIN)}")
        print()


if __name__ == "__main__":
    main(sys.argv[1])
