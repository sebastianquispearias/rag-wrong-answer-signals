"""The whole decision of ``p126`` against a reference that also uses the score, and against a random filter (plan: ``p127_NOTA_2026-12-25.md``, p128).

Usage: python p128_whole_decision_stronger_references.py <re-ranker> <reader> <collection> <depth>
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARGS = sys.argv[1:5]; sys.argv = sys.argv[:1]
sys.path.insert(0, str(HERE))
import p114_abstention_three_groups as A  # noqa: E402
import p114_features as F  # noqa: E402
import p126_whole_decision as P  # noqa: E402

SEED = 128


def choose(risk, sig, y, cal, good0):
    """Largest skipped share of ``p126`` and its cut on the delivery signal ``sig`` (high = deliver)."""
    order = cal[np.argsort(-risk[cal], kind="stable")]; chosen = (None, P.best_cut(sig, y, cal)[0], 0.0)
    for s in P.SKIPS[1:]:
        m = int(round(s * len(cal))); cut = risk[order[m - 1]]; sent = cal[risk[cal] < cut]; c, good = P.best_cut(sig, y, sent)
        if c is not None and good0 > 0 and good >= (1 - P.LOSS) * good0:
            chosen = (cut, c, s)
    return chosen


def main(rr, reader, data, k):
    z = F.load(rr, reader, data, int(k)); y = z["y"].astype(float); conf = z["conf"]; S = z["score"]; n = len(y); a, b = int(0.4 * n), int(0.7 * n)
    rng = np.random.default_rng(SEED); names = ("reference: confidence", "reference: score + confidence", "score filter, then confidence", "score filter, then score + confidence", "random filter, then confidence"); acc = {m: [] for m in names}
    for _ in range(P.SPLITS):
        perm = rng.permutation(n); fit, cal, test = perm[:a], perm[a:b], perm[b:]
        risk = A.combination(S, y, fit)[0]; combo = -A.combination(np.column_stack([S, conf]), y, fit)[0]; zero = np.zeros(n)
        c0, g0 = P.best_cut(conf, y, cal); c1, g1 = P.best_cut(combo, y, cal)
        acc[names[0]].append(P.apply(zero, conf, y, test, None, c0)); acc[names[1]].append(P.apply(zero, combo, y, test, None, c1))
        cut, c, s = choose(risk, conf, y, cal, g0); acc[names[2]].append(P.apply(risk, conf, y, test, cut, c))
        cut2, c2, _ = choose(risk, combo, y, cal, g1); acc[names[3]].append(P.apply(risk, combo, y, test, cut2, c2))
        r = rng.random(n); rcut = np.quantile(r[cal], 1 - s) if s > 0 else None; cr, _ = P.best_cut(conf, y, cal[r[cal] < rcut] if s > 0 else cal)
        acc[names[4]].append(P.apply(r, conf, y, test, rcut, cr))
    R = {m: np.array([(x[0], x[1] / len(test), x[2]) for x in v]) for m, v in acc.items()}
    print(f"{data}, {rr}, first {k} passages, reader {reader}: {n} questions, wrong {y.mean():.4f}; target error {P.TARGET}, admitted loss {P.LOSS}; {P.SPLITS} splits; per policy on the measurement group")
    for m in names:
        r = R[m]; print(f"  {m:40s} calls avoided {r[:, 0].mean():.4f} | correct answers delivered per question {r[:, 1].mean():.4f} | error among the delivered {np.nanmean(r[:, 2]):.4f} | splits with error above {P.TARGET}: {np.mean(np.nan_to_num(r[:, 2]) > P.TARGET):.2f}")


if __name__ == "__main__":
    main(*ARGS)
