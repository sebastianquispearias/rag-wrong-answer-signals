"""``p120`` with its two defects removed (plan: ``p120b_NOTA_2026-12-26.md``).

The threshold brought from a source collection is chosen on questions of that collection that did not fit the
regression, and a draw that answers no question is no longer counted as within the target.

Usage: python p120b_labels_for_the_threshold_corrected.py <re-ranker> <reader> <depth>
"""
import sys

import numpy as np

import p120_labels_for_the_threshold as P

A, F, DATA, SIZES, DRAWS, SEED, TARGETS, choose = P.A, P.F, P.DATA, P.SIZES, P.DRAWS, P.SEED, P.TARGETS, P.choose


def measure(s, y, test, best):
    kept = test[s[test] <= best] if best is not None else test[:0]
    return len(kept) / len(test), (float(y[kept].mean()) if len(kept) else float("nan"))


def main(rr, reader, k):
    Z = {d: F.load(rr, reader, d, int(k)) for d in DATA}
    print(f"labels needed for the threshold (corrected), {rr}, reader {reader}, first {k} passages; {DRAWS} draws per size; answered / error among the answered / share of the answering draws within the target / share of draws that answer nothing\n")
    for test in DATA:
        z = Z[test]; y = z["y"].astype(float); rng = np.random.default_rng(SEED); perm = rng.permutation(len(y)); meas, pool = perm[: len(y) // 2], perm[len(y) // 2:]
        others = [d for d in DATA if d != test]; build = lambda q: np.column_stack([q["score"], q["conf"]])
        Xf = np.vstack([build(Z[d]) for d in others]); yf = np.concatenate([Z[d]["y"] for d in others]).astype(float); cut = np.cumsum([0] + [len(Z[d]["y"]) for d in others])
        half = np.random.default_rng(SEED + 1); first, second = [], {}
        for i, d in enumerate(others):
            q = half.permutation(np.arange(cut[i], cut[i + 1])); first.append(q[: len(q) // 2]); second[d] = q[len(q) // 2:]
        p, _ = A.combination(np.vstack([Xf, build(z)]), np.concatenate([yf, y]), np.concatenate(first))
        sig = {"reader confidence alone": (-z["conf"], {d: (-Z[d]["conf"], Z[d]["y"].astype(float), np.arange(len(Z[d]["y"]))) for d in others}),
               "score + reader confidence (fitted elsewhere)": (p[len(yf):], {d: (p[: len(yf)], yf, second[d]) for d in others})}
        print(f"== test collection {test}: {len(meas)} questions to measure, pool of {len(pool)}, wrong {y.mean():.4f} ==")
        for name, (s, elsewhere) in sig.items():
            for t in TARGETS:
                ref = measure(s, y, meas, choose(s, y, meas, t, False)); print(f"  {name}, target {t:.2f}: reference on the measurement set itself {ref[0]:.3f} / {ref[1]:.3f}")
                cells = []
                for d in others:
                    sd, yd, idx = elsewhere[d]; a, e = measure(s, y, meas, choose(sd, yd, idx, t, True)); cells.append(f"{d} answers nothing" if a == 0 else f"{d} {a:.3f} / {e:.3f}{'*' if e > t else ''}")
                print("    n = 0, threshold brought from: " + " | ".join(cells))
                enough = {}
                for certified in (True, False):
                    row = []
                    for n in SIZES:
                        if n > len(pool):
                            continue
                        r = np.array([measure(s, y, meas, choose(s, y, rng.choice(pool, n, replace=False), t, certified)) for _ in range(DRAWS)]); live = r[:, 0] > 0
                        within = float(np.mean(r[live, 1] <= t)) if live.any() else float("nan"); none = float(np.mean(~live))
                        row.append(f"n={n}: {r[:, 0].mean():.3f} / {r[live, 1].mean() if live.any() else float('nan'):.3f} / {within:.2f} / {none:.2f}")
                        if within >= 0.9 and none <= 0.1 and r[:, 0].mean() >= 0.5 * ref[0] and ref[0] > 0 and certified not in enough:
                            enough[certified] = n
                    print(f"    {'certified rule' if certified else 'observed rule '}: " + " | ".join(row) + f" | enough: {enough.get(certified, 'none')}")
        print()


if __name__ == "__main__":
    main(*sys.argv[1:4])
