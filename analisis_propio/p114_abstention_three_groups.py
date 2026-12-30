"""Share of the questions answered at a required error rate, with fit, threshold and measurement on separate questions.

Plan: ``p114_NOTA_2026-12-24.md`` (A).  It replaces the procedure of ``p109_abstention_table.py``, in which the
combinations were fitted on all the questions before the split.  The features are those stored by
``p114_features.py``; the logistic regression and the rule of the threshold are those of ``p98b`` and ``p109``.

Usage: python p114_abstention_three_groups.py report <re-ranker> <reader> <collection> <depth> | check | summary
"""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p114_features as F  # noqa: E402
from p109_abstention_table import LEVEL, SHARES, TARGETS, upper_bound  # noqa: E402
from p2_sigma_information import auroc  # noqa: E402

SPLITS, SEED, PARTS = 100, 114, (0.4, 0.3)


def fit_logistic(X, y):
    """The logistic regression of ``p98b.fit_logistic`` (small L2 penalty, standardized features)."""
    from scipy.optimize import minimize

    def loss(w):
        z = X @ w[1:] + w[0]; p = 1 / (1 + np.exp(-np.clip(z, -30, 30))); grad = p - y
        return (np.mean(np.logaddexp(0, z) - y * z) + 1e-4 * np.sum(w[1:] ** 2), np.concatenate([[grad.mean()], X.T @ grad / len(y) + 2e-4 * w[1:]]))
    return minimize(loss, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B").x


def combination(X, y, fit):
    """Linear predictor for every question from a regression fitted on the questions ``fit`` only (ranks among them)."""
    X = np.asarray(X, float).reshape(len(y), -1)
    R = np.column_stack([np.searchsorted(np.sort(X[fit, c]), X[:, c], side="right") / len(fit) for c in range(X.shape[1])])
    m, s = R[fit].mean(0), R[fit].std(0) + 1e-12; w = fit_logistic((R[fit] - m) / s, y[fit])
    return ((R - m) / s) @ w[1:] + w[0], w


def signals(z):
    """Name: (matrix of features, or None for a single feature used as it is; the single feature)."""
    S = z["score"]; out = {"score signals": (S, None)}
    if "conf" in z:
        c = z["conf"]; out["single: reader confidence (low = wrong)"] = (None, -c); out["score signals + reader confidence"] = (np.column_stack([S, c]), None)
    for src in z["sources"]:
        mu, sd = z[f"{src}/mu"], z[f"{src}/sigma"]
        out[f"{src}: score + mean + sigma signals"] = (np.column_stack([S, mu, sd]), None)
        if "conf" in z:
            out[f"{src}: score + reader confidence + mean + sigma signals"] = (np.column_stack([S, z["conf"], mu, sd]), None)
    return out


def threshold(s, y, cal, target):
    order = cal[np.argsort(s[cal], kind="stable")]; wrong = np.cumsum(y[order]); best = None
    for share in SHARES:
        m = max(1, int(round(share * len(cal))))
        if upper_bound(int(wrong[m - 1]), m, LEVEL / len(SHARES)) <= target:
            best = s[order[m - 1]]
    return best


def one_split(sig, y, perm):
    n = len(y); a, b = int(PARTS[0] * n), int((PARTS[0] + PARTS[1]) * n); fit, cal, test = perm[:a], perm[a:b], perm[b:]; res, state = {}, []
    for name, (X, single) in sig.items():
        if X is None:
            s, w = single, np.zeros(0)
        else:
            s, w = combination(X, y, fit)
        for t in TARGETS:
            best = threshold(s, y, cal, t); kept = test[s[test] <= best] if best is not None else test[:0]
            res[(t, name)] = (len(kept) / len(test), float(y[kept].mean()) if len(kept) else 0.0); state.append((w, best))
    return res, state, test


def check():
    """Replacing the labels of the measurement group by their complement must change no coefficient and no threshold."""
    z = F.load("minilm6", "qwen7b", "popqa", 5); y = z["y"].astype(float); sig = signals(z); perm = np.random.default_rng(SEED).permutation(len(y))
    _, a, test = one_split(sig, y, perm); y2 = y.copy(); y2[test] = 1 - y2[test]; _, b, _ = one_split(sig, y2, perm)
    same = all(np.array_equal(w1, w2) and t1 == t2 for (w1, t1), (w2, t2) in zip(a, b))
    print(f"popqa, MiniLM-L6, Qwen2.5-7B, 5 passages: {len(test)} labels of the measurement group replaced; {len(a)} pairs of coefficients and threshold compared; identical: {same}")
    print("GATE PASSED" if same else "GATE FAILED")


def report(rr, reader, data, k):
    z = F.load(rr, reader, data, int(k)); y = z["y"].astype(float); sig = signals(z); rng = np.random.default_rng(SEED); acc = {}
    for _ in range(SPLITS):
        res, _, _ = one_split(sig, y, rng.permutation(len(y)))
        for key, v in res.items():
            acc.setdefault(key, []).append(v)
    acc = {key: np.array(v) for key, v in acc.items()}; ref = "score signals"
    print(f"{data}, {rr}, first {k} passages, reader {reader}: {len(y)} questions, wrong {y.mean():.4f}; {SPLITS} splits into fit {PARTS[0]:.0%}, threshold {PARTS[1]:.0%} and measurement {1 - sum(PARTS):.0%}; bound at level {LEVEL} over {len(SHARES)} shares")
    for t in TARGETS:
        print(f"\n== required error among the answered questions: at most {t:.2f} ==")
        for name in sig:
            r = acc[(t, name)]; d = r[:, 0] - acc[(t, ref)][:, 0]; used = r[:, 0] > 0
            print(f"  {name:58s} answered {r[:, 0].mean():.4f} | error when answering {r[used, 1].mean() if used.any() else float('nan'):.4f} | splits within the target {np.mean(r[:, 1] <= t):.2f}"
                  f" | answered minus '{ref}': {d.mean():+.4f} [{np.percentile(d, 2.5):+.4f}; {np.percentile(d, 97.5):+.4f}]")


def summary():
    print("Share of questions answered at a required error rate, fit, threshold and measurement on separate questions (p114).  'more' = answered minus the score signals.\n")
    for path in sorted((HERE / "out").glob("p114_abstention_*.txt")):
        name = " ".join(path.stem.split("_")[2:]); target = ""
        for line in path.read_text().splitlines():
            if line.startswith("== required"):
                target = line.split("at most ")[1][:4]
            m = re.match(r"  (.+?)\s+answered (\S+) \| error when answering (\S+) \| splits within the target (\S+) \| answered minus 'score signals': (.*)", line)
            if m:
                print(f"{name:28s} error<={target} {m[1]:52s} answered {m[2]} error {m[3]} within {m[4]} more {m[5]}")


if __name__ == "__main__":
    {"check": check, "summary": summary, "report": lambda: report(*sys.argv[2:6])}[sys.argv[1]]()
