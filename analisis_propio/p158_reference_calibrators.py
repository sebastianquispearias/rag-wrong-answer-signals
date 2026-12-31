"""Temperature, Platt scaling and isotonic regression on the pairs of ``p132``, with ERCE, Brier score and logarithmic loss.

Plan: ``p158_NOTA_2026-12-27.md``.  The inputs are the files that ``p132_calibration_without_ceiling.py inputs``
wrote; the halves are those of ``p132.split_mean``.  ``run`` writes one file per row, ``gate`` compares the
ERCE with temperature with the values of ``p132`` and ``report`` prints the three readings of the plan.

Usage: python p158_reference_calibrators.py run <workers> | gate | report
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
SRC = Path.home() / "replica_cohen" / "p132"
W = Path(os.environ.get("P158_DIR", str(Path.home() / "replica_cohen" / "p158")))
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "local"))
argv, sys.argv = sys.argv, [sys.argv[0]]
import p132_calibration_without_ceiling as P132  # noqa: E402
sys.argv = argv
P1, SIGNALS, FN = P132.P1, P132.SIGNALS, P132.FN
CALIBRATORS, MEASURES, MARGIN, CLIP = ("temperature", "platt", "isotonic"), ("erce", "brier", "logloss"), 0.005, 1e-12
TOL = float(os.environ.get("P158_TOL", "1e-9"))
"""Tolerance of the gate; ``p158_NOTA_2026-12-27_tolerance.md`` explains the value used when the two sides come from different machines."""


def platt(x, y):
    """Coefficients (a, b) of logistic(a x + b) by maximum likelihood; ``x`` is scaled for the optimizer only."""
    s = float(np.median(np.abs(x))) or 1.0; u = x / s

    def loss(w):
        z = np.clip(w[0] * u + w[1], -700, 700); g = 1 / (1 + np.exp(-z)) - y
        return float(np.mean(np.logaddexp(0, z) - y * z)), np.array([np.mean(g * u), np.mean(g)])
    w = minimize(loss, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B").x
    return w[0] / s, w[1]


def calibrated(name, kind, xf, yf, xe):
    """Probabilities on the held-out values ``xe`` from the calibrator ``kind`` fitted on (``xf``, ``yf``)."""
    if kind == "temperature":
        return FN[name](xe, P132.fit_T(FN[name], xf, yf, 6))
    if kind == "platt":
        a, b = platt(xf, yf); return P1.p_det(a * xe + b)
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(xf, yf).predict(xe)


def measures(p, y):
    q = np.clip(p, CLIP, 1 - CLIP)
    return {"erce": P1.erce(p, y)[0], "brier": float(np.mean((p - y) ** 2)), "logloss": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))}


def one(name):
    out = W / "rows" / f"{name}.json"
    if out.exists():
        return name
    z = np.load(SRC / "inputs" / f"{name}.npz"); y, q = z["y"].astype(float), z["code"]; X = {n: z[n].astype(float) for n in SIGNALS}
    rng, qs = np.random.RandomState(P1.SEED), np.unique(q); acc = {}
    for _ in range(P1.N_SPLITS):
        perm = rng.permutation(qs); fit = np.isin(q, perm[: len(qs) // 2]); ev = ~fit
        for n, x in X.items():
            for kind in CALIBRATORS:
                for m, v in measures(calibrated(n, kind, x[fit], y[fit], x[ev]), y[ev]).items():
                    acc.setdefault(f"{kind}_{m}_{n}", []).append(v)
    json.dump({"file": name, **{k: float(np.mean(v)) for k, v in acc.items()}}, open(out, "w")); return name


def run(workers):
    (W / "rows").mkdir(parents=True, exist_ok=True); meta = json.load(open(SRC / "inputs" / "meta.json"))
    todo = sorted((m["file"] for m in meta), key=lambda n: -(SRC / "inputs" / f"{n}.npz").stat().st_size)
    with Pool(workers) as pool:
        for i, name in enumerate(pool.imap_unordered(one, todo, chunksize=1)):
            print(f"{i + 1}/{len(todo)} {name}", flush=True)
    print("P158_DONE", flush=True)


def table():
    meta = pd.DataFrame(json.load(open(SRC / "inputs" / "meta.json")))
    mine = pd.DataFrame([json.load(open(p)) for p in sorted((W / "rows").glob("*.json"))])
    ref = pd.DataFrame([json.load(open(p)) for p in sorted((SRC / "rows").glob("*.json"))])[["file"] + [f"new_erce_T_{n}" for n in SIGNALS]]
    return meta.merge(mine, on="file", how="left").merge(ref, on="file", how="left"), meta


def gate():
    m, meta = table(); done = m[m.temperature_erce_det.notna()]
    worst = max(float(np.abs(done[f"temperature_erce_{n}"] - done[f"new_erce_T_{n}"]).max()) for n in SIGNALS)
    print(f"{len(done)} of {len(meta)} rows computed; largest absolute difference between the ERCE with temperature and the value of p132: {worst:.3g} (tolerance {TOL:g})")
    ok = worst < TOL and len(done) == len(meta); print("GATE PASSED" if ok else "GATE FAILED"); return ok


def label(d):
    return np.where(d <= -MARGIN, "lower", np.where(d >= MARGIN, "higher", "within"))


def report():
    if not gate():
        return
    m, _ = table(); m.to_csv(HERE / "out" / "p158_summary.csv", index=False)
    print(f"\nHeld-out halves, mean of {P1.N_SPLITS}; point values, no intervals.  A constant 0.5 has Brier score 0.2500 and logarithmic loss 0.6931.  Margin on the ERCE {MARGIN}.\n")
    total = {k: 0 for k in ("rows", "platt_det", "isotonic_det", "platt_sigma", "isotonic_sigma")}; changed = {(c, b): 0 for c in CALIBRATORS[1:] for b in ("det", "hat")}
    for (analysis, source, model, method, run_, reading), g in m.groupby(["analysis", "source", "model", "method", "run", "reading"], sort=True):
        print(f"{analysis} {source}, {model}, {method}, run {run_}, {reading} reading: {len(g)} collections"); total["rows"] += len(g)
        for kind in CALIBRATORS:
            print(f"  {kind:11s} median ERCE deterministic {g[f'{kind}_erce_det'].median():.4f}, dispersion {g[f'{kind}_erce_sigma'].median():.4f}, predicted dispersion {g[f'{kind}_erce_hat'].median():.4f}"
                  f" | Brier {g[f'{kind}_brier_det'].median():.4f}, {g[f'{kind}_brier_sigma'].median():.4f}, {g[f'{kind}_brier_hat'].median():.4f}"
                  f" | log loss {g[f'{kind}_logloss_det'].median():.4f}, {g[f'{kind}_logloss_sigma'].median():.4f}, {g[f'{kind}_logloss_hat'].median():.4f}")
        line = []
        for kind in CALIBRATORS[1:]:
            for n, word in (("det", "deterministic"), ("sigma", "dispersion")):
                k = int((g[f"temperature_erce_{n}"] - g[f"{kind}_erce_{n}"] >= MARGIN).sum()); total[f"{kind}_{n}"] += k
                line.append(f"{kind} lowers the ERCE of the {word} by {MARGIN} or more in {k} of {len(g)}" + (" (MORE THAN A QUARTER)" if k > len(g) / 4 else ""))
        print("  reading 1: " + "; ".join(line))
        for b, word in (("det", "deterministic"), ("hat", "predicted dispersion")):
            base = label(g["temperature_erce_sigma"] - g[f"temperature_erce_{b}"]); parts = [f"temperature: {', '.join(f'{k} {v}' for k, v in pd.Series(base).value_counts().items())}"]
            for kind in CALIBRATORS[1:]:
                other = label(g[f"{kind}_erce_sigma"] - g[f"{kind}_erce_{b}"]); diff = int((base != other).sum()); changed[(kind, b)] += diff
                parts.append(f"{kind}: {', '.join(f'{k} {v}' for k, v in pd.Series(other).value_counts().items())} (label differs from temperature in {diff})")
            print(f"  reading 2, ERCE dispersion - {word}: " + " | ".join(parts))
        parts = []
        for kind in CALIBRATORS:
            db, dl = g[f"{kind}_brier_sigma"] - g[f"{kind}_brier_det"], g[f"{kind}_logloss_sigma"] - g[f"{kind}_logloss_det"]
            parts.append(f"{kind}: Brier lower in {int((db < 0).sum())} of {len(g)} (median {db.median():+.4f}), log loss lower in {int((dl < 0).sum())} (median {dl.median():+.4f})")
        print("  reading 3, dispersion against deterministic: " + " | ".join(parts) + "\n")
    print(f"ALL {total['rows']} ROWS.  Reading 1: Platt lowers the ERCE by {MARGIN} or more in {total['platt_det']} (deterministic) and {total['platt_sigma']} (dispersion); isotonic in {total['isotonic_det']} and {total['isotonic_sigma']}.")
    print("Reading 2: rows whose label differs from the label with temperature: " + "; ".join(f"{c}, dispersion - {'deterministic' if b == 'det' else 'predicted dispersion'}: {v}" for (c, b), v in changed.items()))


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2])), "gate": gate, "report": report}[sys.argv[1]]()
