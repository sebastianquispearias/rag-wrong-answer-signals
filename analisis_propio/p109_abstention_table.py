"""Share of the questions that can be answered at a required error rate, with each signal of ``p98b``.

Plan: ``p109_NOTA_2026-12-23.md``.  The signals are taken from ``p98b_report_wrong_answers_corrected.py`` as it
builds them (through ``p98c_report_more_sources.py``, which adds the sources of uncertainty); this file only
intercepts them and applies a selection rule with a confidence bound on a calibration half of the questions.

Usage: [P98_RR=minilm6|bgem3] [P98_READER=qwen7b|phi35] python p109_abstention_table.py <hotpotqa|nq> [depth]
       python p109_abstention_table.py summary
"""
import contextlib
import io
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
TARGETS, SHARES, SPLITS, LEVEL = (0.30, 0.20), np.arange(1, 21) / 20, 100, 0.10
KEEP = re.compile(r"^(score signals|single: reader confidence \(low = wrong\)|score signals \+ reader confidence|\w+: score \+ mean \+ sigma signals|\w+: score \+ reader confidence \+ mean \+ sigma signals)$")


def upper_bound(errors, n, level):
    """One-sided exact binomial (Clopper and Pearson) upper bound of an error rate."""
    return 1.0 if errors >= n else float(beta.ppf(1 - level, errors + 1, n - errors))


def table(scores, y, rng):
    """Per target and signal: share answered and error on the test halves of the random splits."""
    out = {(t, n): [] for t in TARGETS for n in scores}
    for _ in range(SPLITS):
        perm = rng.permutation(len(y)); cal, test = perm[: len(y) // 2], perm[len(y) // 2:]
        for n, s in scores.items():
            order = cal[np.argsort(s[cal], kind="stable")]; wrong = np.cumsum(y[order])
            for t in TARGETS:
                best = None
                for share in SHARES:
                    m = max(1, int(round(share * len(cal))))
                    if upper_bound(int(wrong[m - 1]), m, LEVEL / len(SHARES)) <= t:
                        best = s[order[m - 1]]
                kept = test[s[test] <= best] if best is not None else test[:0]
                out[(t, n)].append((len(kept) / len(test), float(y[kept].mean()) if len(kept) else 0.0))
    return {k: np.array(v) for k, v in out.items()}


def report():
    os.environ.setdefault("P98_RR", "minilm6")
    sys.path.insert(0, str(HERE))
    import p98b_report_wrong_answers_corrected as M
    import p98c_report_more_sources as C
    original, seen = M.auroc_sets, {}

    def capture(scores, y, idx):
        seen.setdefault(len(seen), (dict(scores), np.asarray(y, bool)))
        return original(scores, y, idx[:2])

    M.auroc_sets = capture
    with contextlib.redirect_stdout(io.StringIO()) as text:
        C.report()
    head = text.getvalue().splitlines()[0]; scores, y = seen[0]                      # the first label is the primary one
    auroc = {n: M.P2.auroc(s, y) for n, s in scores.items()}
    scores = {n: np.asarray(s, float) for n, s in scores.items() if KEEP.match(n)}
    res = table(scores, y.astype(float), np.random.default_rng(109)); ref = "score signals"
    print(head); print(f"wrong answer = exact match equal to 0: {int(y.sum())} of {len(y)} ({y.mean():.4f}); {SPLITS} random halves, bound at level {LEVEL} over {len(SHARES)} shares")
    for t in TARGETS:
        print(f"\n== required error among the answered questions: at most {t:.2f} ==")
        for n in scores:
            r = res[(t, n)]; d = r[:, 0] - res[(t, ref)][:, 0]
            print(f"  {n:58s} AUROC {auroc[n]:.4f} | answered {r[:, 0].mean():.4f} | error when answering {r[r[:, 0] > 0, 1].mean() if (r[:, 0] > 0).any() else float('nan'):.4f} | splits within the target {np.mean(r[:, 1] <= t):.2f}"
                  f" | answered minus '{ref}': {d.mean():+.4f} [{np.percentile(d, 2.5):+.4f}; {np.percentile(d, 97.5):+.4f}]")


def summary():
    print("Share of questions answered at a required error rate (p109).  One line per condition, target and signal; 'more' = answered minus the score signals.\n")
    for path in sorted((HERE / "out").glob("p109_abstention_*.txt")):
        name = " ".join(path.stem.split("_")[2:]); target = ""
        for line in path.read_text().splitlines():
            if line.startswith("== required"):
                target = line.split("at most ")[1][:4]
            m = re.match(r"  (.+?)\s+AUROC \S+ \| answered (\S+) \| error when answering (\S+) \| splits within the target (\S+) \| answered minus 'score signals': (.*)", line)
            if m:
                print(f"{name:28s} error<={target} {m[1]:52s} answered {m[2]} error {m[3]} within {m[4]} more {m[5]}")


if __name__ == "__main__":
    summary() if sys.argv[1:2] == ["summary"] else report()
