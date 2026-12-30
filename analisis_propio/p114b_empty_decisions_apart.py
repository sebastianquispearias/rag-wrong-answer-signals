"""The table of ``p114`` with the splits that answer no question counted apart (plan: ``p114b_NOTA_2026-12-27.md``).

``run`` repeats ``p114.one_split`` on every condition with the seed of ``p114`` and stores the two numbers of
each split; ``gate`` compares the old columns with the committed files and ``report`` prints the new table
and the counts of the plan.

Usage: python p114b_empty_decisions_apart.py run <workers> | gate | report
"""
import pickle
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
argv, sys.argv = sys.argv, [sys.argv[0]]
import p114_abstention_three_groups as P  # noqa: E402
sys.argv = argv
W = Path.home() / "replica_cohen" / "p114b"
LINE = re.compile(r"  (.+?)\s+answered (\S+) \| error when answering (\S+) \| splits within the target (\S+) \|")


def conditions():
    return [tuple(p.stem.split("_")[2:]) for p in sorted((HERE / "out").glob("p114_abstention_*.txt"))]


def one(cond):
    rr, reader, data, k = cond; out = W / ("_".join(cond) + ".pkl")
    if not out.exists():
        z = P.F.load(rr, reader, data, int(k[1:])); y = z["y"].astype(float); sig = P.signals(z); rng = np.random.default_rng(P.SEED); acc = {}
        for _ in range(P.SPLITS):
            res, _, _ = P.one_split(sig, y, rng.permutation(len(y)))
            for key, v in res.items():
                acc.setdefault(key, []).append(v)
        pickle.dump({key: np.array(v) for key, v in acc.items()}, open(out, "wb"))
    return cond


def run(workers):
    W.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        for i, c in enumerate(pool.imap_unordered(one, conditions(), chunksize=1)):
            print(i + 1, *c, flush=True)
    print("P114B_DONE")


def rows():
    for cond in conditions():
        acc = pickle.load(open(W / ("_".join(cond) + ".pkl"), "rb"))
        for (t, name), r in acc.items():
            used = r[:, 0] > 0
            yield cond, t, name, r, used


def gate():
    old = {}
    for cond in conditions():
        t = None
        for line in (HERE / "out" / ("p114_abstention_" + "_".join(cond) + ".txt")).read_text().splitlines():
            if line.startswith("== required"):
                t = float(line.split("at most ")[1][:4])
            m = LINE.match(line)
            if m:
                old[(cond, t, m[1])] = (m[2], m[3], m[4])
    bad = n = 0
    for cond, t, name, r, used in rows():
        mine = (f"{r[:, 0].mean():.4f}", f"{r[used, 1].mean() if used.any() else float('nan'):.4f}", f"{np.mean(r[:, 1] <= t):.2f}"); n += 1; bad += mine != old[(cond, t, name)]
    print(f"{n} rows of {len(conditions())} conditions compared with the committed files of p114; rows that differ as printed: {bad}; rows of the files not recomputed: {len(old) - n}")
    ok = bad == 0 and n == len(old); print("GATE PASSED" if ok else "GATE FAILED"); return ok


def report():
    if not gate():
        return
    print("\nShare of questions answered at a required error rate (p114), the splits that answer no question counted apart.  100 splits per row.\n")
    count = {}
    for cond, t, name, r, used in rows():
        within = r[used, 1] <= t; active = used.mean(); among = within.mean() if used.any() else float("nan")
        old_ok = np.mean(r[:, 1] <= t) >= 0.90; new_ok = active >= 0.5 and among >= 0.90; key = (t, re.sub(r"^(public|laplace_unit|laplace|own)\b", lambda m: m[1], name))
        c = count.setdefault(key, [0, 0, 0]); c[0] += 1; c[1] += old_ok; c[2] += new_ok
        print(f"{' '.join(cond):28s} error<={t:.2f} {name:66s} answered {r[:, 0].mean():.4f} | splits that answer nothing {1 - active:.2f} | of those that answer, within the target {among:.2f}, mean error {r[used, 1].mean() if used.any() else float('nan'):.4f}"
              f" | answer and within {np.mean(used & (r[:, 1] <= t)):.2f} | old convention {np.mean(r[:, 1] <= t):.2f}")
    print("\nConditions that 'answer within the target' (at least half of the splits answer and at least 0.90 of those are within), next to the old convention (0.90 of all the splits, empty ones included):")
    for (t, name), (n, old_ok, new_ok) in sorted(count.items()):
        print(f"  error<={t:.2f} {name:66s} old convention {old_ok:2d} of {n} | empty decisions apart {new_ok:2d} of {n}")


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2])), "gate": gate, "report": report}[sys.argv[1]]()
