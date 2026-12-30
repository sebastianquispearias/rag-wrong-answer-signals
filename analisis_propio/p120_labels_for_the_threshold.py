"""Labelled questions of a new collection needed to choose the abstention threshold (plan: ``p119_NOTA_2026-12-24.md``, p120).

Usage: python p120_labels_for_the_threshold.py <re-ranker> <reader> <depth>
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p114_abstention_three_groups as A  # noqa: E402
import p114_features as F  # noqa: E402
from p109_abstention_table import LEVEL, SHARES, TARGETS, upper_bound  # noqa: E402

DATA, SIZES, DRAWS, SEED = ("nq", "hotpotqa", "triviaqa", "popqa"), (10, 30, 100, 300, 1000), 200, 120


def choose(s, y, idx, target, certified):
    """Threshold on the labelled questions ``idx``: the largest share that meets the target (with the bound, or observed)."""
    order = idx[np.argsort(s[idx], kind="stable")]; wrong = np.cumsum(y[order]); best = None
    for share in SHARES:
        m = max(1, int(round(share * len(idx)))); e = int(wrong[m - 1])
        if (upper_bound(e, m, LEVEL / len(SHARES)) if certified else e / m) <= target:
            best = s[order[m - 1]]
    return best


def measure(s, y, test, best):
    kept = test[s[test] <= best] if best is not None else test[:0]
    return len(kept) / len(test), (float(y[kept].mean()) if len(kept) else 0.0)


def main(rr, reader, k):
    Z = {d: F.load(rr, reader, d, int(k)) for d in DATA}
    print(f"labels needed for the threshold, {rr}, reader {reader}, first {k} passages; {DRAWS} draws per size; answered / error among the answered / share of draws within the target\n")
    for test in DATA:
        z = Z[test]; y = z["y"].astype(float); rng = np.random.default_rng(SEED); perm = rng.permutation(len(y)); meas, pool = perm[: len(y) // 2], perm[len(y) // 2:]
        others = [d for d in DATA if d != test]; build = lambda q: np.column_stack([q["score"], q["conf"]])
        Xf = np.vstack([build(Z[d]) for d in others]); yf = np.concatenate([Z[d]["y"] for d in others]).astype(float); cut = np.cumsum([0] + [len(Z[d]["y"]) for d in others])
        p, _ = A.combination(np.vstack([Xf, build(z)]), np.concatenate([yf, y]), np.arange(len(yf)))
        sig = {"reader confidence alone": (-z["conf"], {d: -Z[d]["conf"] for d in others}),
               "score + reader confidence (fitted elsewhere)": (p[len(yf):], {d: p[cut[i]:cut[i + 1]] for i, d in enumerate(others)})}
        print(f"== test collection {test}: {len(meas)} questions to measure, pool of {len(pool)}, wrong {y.mean():.4f} ==")
        for name, (s, elsewhere) in sig.items():
            for t in TARGETS:
                ref = measure(s, y, meas, choose(s, y, meas, t, False)); print(f"  {name}, target {t:.2f}: reference on the measurement set itself {ref[0]:.3f} / {ref[1]:.3f}")
                cells = []
                for d in others:
                    yd = Z[d]["y"].astype(float); a, e = measure(s, y, meas, choose(elsewhere[d], yd, np.arange(len(yd)), t, True)); cells.append(f"{d} {a:.3f} / {e:.3f}{'*' if e > t else ''}")
                print("    n = 0, threshold brought from: " + " | ".join(cells))
                enough = {}
                for certified in (True, False):
                    row = []
                    for n in SIZES:
                        if n > len(pool):
                            continue
                        r = np.array([measure(s, y, meas, choose(s, y, rng.choice(pool, n, replace=False), t, certified)) for _ in range(DRAWS)])
                        within = float(np.mean(r[:, 1] <= t)); row.append(f"n={n}: {r[:, 0].mean():.3f} / {r[r[:, 0] > 0, 1].mean() if (r[:, 0] > 0).any() else float('nan'):.3f} / {within:.2f}")
                        if within >= 0.9 and r[:, 0].mean() >= 0.5 * ref[0] and ref[0] > 0 and certified not in enough:
                            enough[certified] = n
                    print(f"    {'certified rule' if certified else 'observed rule '}: " + " | ".join(row) + f" | enough: {enough.get(certified, 'none')}")
        print()


if __name__ == "__main__":
    main(*sys.argv[1:4])
