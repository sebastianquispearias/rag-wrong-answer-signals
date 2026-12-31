"""Bootstrap intervals of the comparison of ``p158`` under the temperature and the isotonic regression (plan: ``p158b_NOTA_2026-12-27.md``).

The resamples are those of ``p132.one`` (same generator, same seed, drawn in the same order); the work of a row
is cut into blocks of resamples so that the large rows use several processes.

Usage: python p158b_isotonic_intervals.py run <workers> | gate | report
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
argv, sys.argv = sys.argv, [sys.argv[0]]
import p158_reference_calibrators as P  # noqa: E402
sys.argv = argv
P1, SRC = P.P1, P.SRC
W = Path(os.environ.get("P158B_DIR", str(Path.home() / "replica_cohen" / "p158b")))
KINDS, SIGNALS, BASES, BOOT, BLOCK, MARGIN = ("temperature", "isotonic"), ("det", "sigma", "hat"), ("det", "hat"), 200, 10, 0.005


def split_mean(X, y, q):
    """Mean over the twenty halves of the held-out ERCE of every calibrator and signal (halves as ``p132.split_mean``)."""
    rng, qs = np.random.RandomState(P1.SEED), np.unique(q); acc = {}
    for _ in range(P1.N_SPLITS):
        perm = rng.permutation(qs); fit = np.isin(q, perm[: len(qs) // 2]); ev = ~fit
        for n in SIGNALS:
            for kind in KINDS:
                acc.setdefault((kind, n), []).append(P1.erce(P.calibrated(n, kind, X[n][fit], y[fit], X[n][ev]), y[ev])[0])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def one(task):
    name, block = task; out = W / "blocks" / f"{name}_{block:02d}.json"
    if out.exists():
        return task
    z = np.load(SRC / "inputs" / f"{name}.npz"); y, code = z["y"].astype(float), z["code"]; X = {n: z[n].astype(float) for n in SIGNALS}
    order = np.argsort(code, kind="stable"); groups = np.split(order, np.cumsum(np.bincount(code))[:-1])
    rng = np.random.default_rng(103); picks = [rng.integers(0, len(groups), len(groups)) for _ in range(BOOT)]; res = {"file": name, "block": block, "boot": []}
    if block == 0:
        res["full"] = {f"{k}_{n}": v for (k, n), v in split_mean(X, y, code).items()}
    for pick in picks[block * BLOCK:(block + 1) * BLOCK]:
        idx = np.concatenate([groups[g] for g in pick]); label = np.repeat(pick, [len(groups[g]) for g in pick])
        if y[idx].min() == y[idx].max() or len(np.unique(pick)) < 4:
            continue
        e = split_mean({n: x[idx] for n, x in X.items()}, y[idx], label)
        res["boot"].append({f"{k}_{b}": e[(k, "sigma")] - e[(k, b)] for k in KINDS for b in BASES})
    json.dump(res, open(out, "w")); return task


def run(workers):
    (W / "blocks").mkdir(parents=True, exist_ok=True); meta = json.load(open(SRC / "inputs" / "meta.json"))
    size = {m["file"]: (SRC / "inputs" / f"{m['file']}.npz").stat().st_size for m in meta}
    todo = sorted(((m["file"], b) for m in meta for b in range(BOOT // BLOCK)), key=lambda t: -size[t[0]])
    with Pool(workers) as pool:
        for i, t in enumerate(pool.imap_unordered(one, todo, chunksize=1)):
            if (i + 1) % 20 == 0 or i + 1 == len(todo):
                print(f"{i + 1}/{len(todo)}", flush=True)
    print("P158B_DONE", flush=True)


def table():
    import p97_sigma_predicted_from_mean as P97
    meta = pd.DataFrame(json.load(open(SRC / "inputs" / "meta.json"))); rows = []
    for name in meta.file:
        blocks = [json.load(open(p)) for p in sorted((W / "blocks").glob(f"{name}_*.json"))]
        if len(blocks) < BOOT // BLOCK:
            continue
        full = blocks[0]["full"]; boot = pd.DataFrame([b for blk in blocks for b in blk["boot"]]); r = {"file": name, "resamples": len(boot)}
        for k in KINDS:
            for b in BASES:
                est = full[f"{k}_sigma"] - full[f"{k}_{b}"]; lo, hi = np.percentile(boot[f"{k}_{b}"], [2.5, 97.5])
                r.update({f"{k}_{b}_delta": est, f"{k}_{b}_lo": lo, f"{k}_{b}_hi": hi, f"{k}_{b}_reading": P97.label(est, lo, hi, MARGIN)})
        rows.append(r)
    ref = pd.DataFrame([json.load(open(p)) for p in sorted((SRC / "rows").glob("*.json"))])
    ref = ref[["file"] + [f"new_sigma_{b}_{c}" for b in BASES for c in ("delta", "lo", "hi")]]
    return meta.merge(pd.DataFrame(rows), on="file", how="left").merge(ref, on="file", how="left"), meta


def gate():
    m, meta = table(); done = m[m.resamples.notna()]
    worst = max(float(np.abs(done[f"temperature_{b}_{c}"] - done[f"new_sigma_{b}_{c}"]).max()) for b in BASES for c in ("delta", "lo", "hi"))
    print(f"{len(done)} of {len(meta)} rows computed; largest absolute difference with p132 in the differences and interval ends under the temperature: {worst:.3g} (tolerance 1e-4)")
    ok = worst < 1e-4 and len(done) == len(meta); print("GATE PASSED" if ok else "GATE FAILED"); return ok


def report():
    if not gate():
        return
    m, _ = table(); m.to_csv(HERE / "out" / "p158b_summary.csv", index=False); count = lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items())
    print(f"\nHeld-out ERCE, difference = dispersion minus the other signal (lower favours the dispersion); intervals from {BOOT} resamples of queries; margin {MARGIN}; labels of p97.label.\n")
    for b, word in (("det", "deterministic score"), ("hat", "predicted dispersion")):
        print(f"== dispersion minus {word}, all {len(m)} rows ==")
        for k in KINDS:
            print(f"  {k:11s} {count(m[f'{k}_{b}_reading'])}; median difference {m[f'{k}_{b}_delta'].median():+.4f}")
        print(pd.crosstab(m[f"temperature_{b}_reading"].rename("temperature"), m[f"isotonic_{b}_reading"].rename("isotonic")).to_string(), "\n")
    lower = int((m.isotonic_det_reading == "lower").sum())
    print(f"Reading 3: under the isotonic regression the dispersion is labelled 'lower' than the deterministic score in {lower} of {len(m)} rows (kept if at most 5): {'KEPT' if lower <= 5 else 'NOT KEPT'}; labelled 'equivalent' in {int((m.isotonic_det_reading == 'equivalent').sum())}.\n")
    for (analysis, source, model, method, run_, reading), g in m.groupby(["analysis", "source", "model", "method", "run", "reading"], sort=True):
        print(f"{analysis} {source}, {model}, {method}, run {run_}, {reading} reading: {len(g)} collections")
        for k in KINDS:
            print(f"  {k:11s} dispersion - deterministic: {count(g[f'{k}_det_reading'])} (median {g[f'{k}_det_delta'].median():+.4f})   |   dispersion - predicted dispersion: {count(g[f'{k}_hat_reading'])} (median {g[f'{k}_hat_delta'].median():+.4f})")
        for _, r in g[g.isotonic_det_reading.isin(["lower", "higher"])].sort_values("collection").iterrows():
            print(f"    {r.collection:24s} isotonic, dispersion - deterministic {r.isotonic_det_delta:+.4f} [{r.isotonic_det_lo:+.4f}; {r.isotonic_det_hi:+.4f}] {r.isotonic_det_reading}")
        print()


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2])), "gate": gate, "report": report}[sys.argv[1]]()
