"""Calibration with temperature recomputed without the ceiling of 100 on the temperature (plan: ``p132_NOTA_2026-12-25.md``).

``inputs`` writes, for every row of ``p103`` and ``p107`` with a calibration block, the judged pairs and the
four signals that ``p103.calibration`` builds.  ``run`` repeats the bootstrap of that function from those files
with the search of the temperature as published (log10 T up to 2) and with the upper bound 6; it needs only
``p1_erce_holm``.  ``gate`` compares the first with the committed summaries and ``report`` prints both.

Usage: python p132_calibration_without_ceiling.py inputs | run <workers> | gate | report | partial
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
W = Path(os.environ.get("P132_DIR", str(Path.home() / "replica_cohen" / "p132")))
KEYS = ["analysis", "source", "method", "model", "run", "collection", "reading"]
BOUNDS, BOOT, SIGNALS = {"old": 2, "new": 6}, 200, ("det", "mean", "sigma", "hat")
TOL = float(os.environ.get("P132_TOL", "1e-9"))
TAG = os.environ.get("P132_TAG", "")
"""Tolerance of the gate: 1e-9 on the machine of the stored values; ``p132_NOTA_2026-12-26_tolerance.md`` explains the value used for the server."""
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "local"))
argv, sys.argv = sys.argv, [sys.argv[0]]
import p1_erce_holm as P1  # noqa: E402
sys.argv = argv
FN = {"det": P1.p_det, "mean": P1.p_det, "sigma": P1.p_mc, "hat": P1.p_mc}


def inputs():
    """Pairs and signals of every row, exactly as ``p103.calibration`` receives and builds them."""
    import p111_calibration_before_and_after_temperature as P111
    P103, P97 = P111.P103, P111.P97; (W / "inputs").mkdir(parents=True, exist_ok=True); meta = []
    for job in P111.jobs():
        if os.environ.get("P132_METHOD") and job["method"] != os.environ["P132_METHOD"]:
            continue                                        # a later source computed apart, in its own folder (P132_DIR)
        if "qrels" in job:
            P97.P94.QRELS[job["collection"]] = job["qrels"]
        raw = pd.read_csv(job["path"], dtype={"query_id": str, "doc_name": str}).reset_index(drop=True)
        if job["analysis"] == "p107":
            raw["ce_sigma"] = raw[job["column"]].to_numpy(float)
        grades = set(raw.loc[raw["rel"] > 0, "rel"].unique()); judged0 = int(((raw["judged_in_qrels"] == 1) & (raw["rel"] == 0)).sum())
        if judged0 < P103.MIN_NEGATIVES:
            continue
        s, mu, sd = (raw[c].to_numpy(float) for c in ("ce_deterministic", "ce_mu", "ce_sigma")); hat = P97.sigma_hat(raw, 50)
        dl = job["analysis"] == "p107" and job["collection"].startswith("trecdl")
        for reading, threshold in ((("standard", 2),) if dl else (("standard", 1), ("strict", 2))):
            if reading == "strict" and len(grades) < 2:
                continue
            cand = raw.assign(rel=np.where(raw["rel"] >= threshold, 2, 0))
            try:
                I, J, y, q, _ = P1.build_pairs(cand.assign(judged=cand["judged_in_qrels"]), True)
            except ValueError:
                continue
            qs, code = np.unique(q, return_inverse=True)
            if len(qs) < 10:
                continue
            eps = np.finfo(float).eps; name = f"{len(meta):03d}"
            np.savez(W / "inputs" / f"{name}.npz", y=y, code=code, det=s[I] - s[J], mean=mu[I] - mu[J],
                     sigma=(mu[I] - mu[J]) / np.maximum(np.sqrt(sd[I] ** 2 + sd[J] ** 2), eps), hat=(mu[I] - mu[J]) / np.maximum(np.sqrt(hat[I] ** 2 + hat[J] ** 2), eps))
            meta.append({"file": name, **{k: str(job[k]) for k in KEYS[:-1]}, "reading": reading, "cal_queries": len(qs), "cal_pairs": int(len(y))})
            print(f"{name} {job['analysis']} {job['method']} {job['model']} {job['run']} {job['collection']} {reading}: {len(y)} pairs", flush=True)
    json.dump(meta, open(W / "inputs" / "meta.json", "w"), indent=1); print(f"INPUTS_DONE {len(meta)} rows")


def fit_T(fn, x, y, upper):
    """``p1_erce_holm.fit_T`` with the upper bound of log10(T) as an argument."""
    def nll(logT):
        p = np.clip(fn(x, 10.0 ** logT), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return 10.0 ** minimize_scalar(nll, bounds=(-4, upper), method="bounded").x


def split_mean(X, y, q, upper, keep=None):
    """``p102.split_mean`` with the upper bound as an argument; ``keep`` receives the fitted temperatures."""
    rng, qs = np.random.RandomState(P1.SEED), np.unique(q); acc = {n: [] for n in X}
    for _ in range(P1.N_SPLITS):
        perm = rng.permutation(qs); fit = np.isin(q, perm[: len(qs) // 2]); ev = ~fit
        for n, x in X.items():
            T = fit_T(FN[n], x[fit], y[fit], upper); acc[n].append(P1.erce(FN[n](x[ev], T), y[ev])[0])
            if keep is not None:
                keep.setdefault(n, []).append(T)
    return {n: float(np.mean(v)) for n, v in acc.items()}


def one(name):
    """The loop of ``p103.calibration`` for one row, with both searches on the same resamples."""
    out = W / "rows" / f"{name}.json"
    if out.exists():
        return name
    z = np.load(W / "inputs" / f"{name}.npz"); y, code = z["y"], z["code"]; X = {n: z[n] for n in SIGNALS}; res = {"file": name}
    order = np.argsort(code, kind="stable"); groups = np.split(order, np.cumsum(np.bincount(code))[:-1])
    for tag, upper in BOUNDS.items():
        T = {}; full = split_mean(X, y, code, upper, T); rng = np.random.default_rng(103); boot = {b: [] for b in ("hat", "det", "mean")}
        for _ in range(BOOT):
            pick = rng.integers(0, len(groups), len(groups)); idx = np.concatenate([groups[g] for g in pick])
            label = np.repeat(pick, [len(groups[g]) for g in pick])
            if y[idx].min() == y[idx].max() or len(np.unique(pick)) < 4:
                continue
            e = split_mean({n: x[idx] for n, x in X.items()}, y[idx], label, upper)
            for b in boot:
                boot[b].append(e["sigma"] - e[b])
        res.update({f"{tag}_erce_T_{n}": v for n, v in full.items()}); res.update({f"{tag}_T_{n}": float(np.median(v)) for n, v in T.items()})
        for b, v in boot.items():
            v = np.array(v); est = full["sigma"] - full[b]; se = float(v.std(ddof=1))
            res.update({f"{tag}_sigma_{b}_delta": est, f"{tag}_sigma_{b}_lo": float(np.percentile(v, 2.5)), f"{tag}_sigma_{b}_hi": float(np.percentile(v, 97.5)),
                        f"{tag}_sigma_{b}_se": se, f"{tag}_sigma_{b}_p": float(2 * norm.sf(abs(est) / se)) if se > 0 else 1.0})
    json.dump(res, open(out, "w")); return name


def run(workers):
    (W / "rows").mkdir(parents=True, exist_ok=True); meta = json.load(open(W / "inputs" / "meta.json"))
    todo = sorted((m["file"] for m in meta), key=lambda n: -(W / "inputs" / f"{n}.npz").stat().st_size)
    with Pool(workers) as pool:
        for i, name in enumerate(pool.imap_unordered(one, todo, chunksize=1)):
            print(f"{i + 1}/{len(todo)} {name}", flush=True)
    print("P132_DONE", flush=True)


def table():
    meta = pd.DataFrame(json.load(open(W / "inputs" / "meta.json")))
    rows = pd.DataFrame([json.load(open(p)) for p in sorted((W / "rows").glob("*.json"))])
    a = pd.read_csv(HERE / "out" / "p103_summary.csv").assign(analysis="p103")
    b = pd.read_csv(HERE / "out" / "p107_summary.csv").assign(analysis="p107", source="public", run="first")
    cols = [c for c in a.columns if c.startswith("cal_")]
    return meta.merge(rows, on="file", how="left").merge(pd.concat([a[KEYS + cols], b[KEYS + cols]]), on=KEYS, how="left", suffixes=("", "_stored")), meta


def gate(partial=False):
    """Compares the search as published with the stored values; ``partial`` accepts that some rows are not computed yet."""
    m, meta = table(); done = m[m.old_erce_T_det.notna()]; worst = 0.0
    pairs = [(f"old_erce_T_{n}", f"cal_erce_T_{n}") for n in SIGNALS] + [(f"old_sigma_{b}_{c}", f"cal_sigma_{b}_{c}") for b in ("hat", "det", "mean") for c in ("delta", "lo", "hi")]
    for mine, ref in pairs:
        worst = max(worst, float(np.abs(done[mine] - done[ref]).max()))
    bad = int((done.cal_pairs != done.cal_pairs_stored).sum())
    print(f"{len(done)} of {len(meta)} rows computed; rows whose number of pairs differs from the summary {bad}; largest absolute difference with the stored values, search as published: {worst:.3g} (tolerance {TOL:g})")
    ok = worst < TOL and bad == 0 and (partial or len(done) == len(meta))
    print(("GATE PASSED" if ok else "GATE FAILED") + (" (partial: only the rows computed so far)" if partial and len(done) < len(meta) else "")); return ok


def report(partial=False):
    import p97_sigma_predicted_from_mean as P97
    if not gate(partial):
        return
    m, _ = table(); m = m[m.old_erce_T_det.notna()].copy(); M = P97.MARGIN["erce"]
    for tag in BOUNDS:
        for b in ("det", "hat", "mean"):
            m[f"{tag}_{b}_reading"] = [P97.label(e, lo, hi, M) for e, lo, hi in zip(m[f"{tag}_sigma_{b}_delta"], m[f"{tag}_sigma_{b}_lo"], m[f"{tag}_sigma_{b}_hi"])]
    hit = lambda t: (t >= 99) | (t < 1e-3)
    m["affected"] = np.any([hit(m[f"old_T_{n}"]) for n in SIGNALS], axis=0); m["sigma_at_ceiling"] = hit(m.old_T_sigma)
    m["moved"] = np.any([np.abs(m[f"new_erce_T_{n}"] - m[f"old_erce_T_{n}"]) >= M for n in SIGNALS], axis=0)
    """Rows in which the ERCE of some signal changes by the margin or more, whatever the temperature that the old search returned."""
    m.to_csv(HERE / "out" / (f"p132_summary{TAG}_partial.csv" if partial else f"p132_summary{TAG}.csv"), index=False); count = lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items())
    print(f"\n{len(m)} rows; affected by the ceiling (a temperature of 99 or more, or below 0.001, in any signal) {int(m.affected.sum())}; in the dispersion {int(m.sigma_at_ceiling.sum())}; in the deterministic score {int(hit(m.old_T_det).sum())}; in the predicted dispersion {int(hit(m.old_T_hat).sum())}")
    print(f"rows in which the ERCE of some signal changes by {M} or more: {int(m.moved.sum())}; of them not counted as affected by the rule above: {int((m.moved & ~m.affected).sum())}")
    print(f"rows whose reading of sigma - deterministic changes {int((m.old_det_reading != m.new_det_reading).sum())}; of sigma - predicted sigma {int((m.old_hat_reading != m.new_hat_reading).sum())}")
    print("ERCE with temperature, held-out halves.  Difference = ERCE(sigma) - ERCE(deterministic); lower favours sigma.  old = log10 T up to 2, new = up to 6.\n")
    for (analysis, source, model, method, run_, reading), g in m.groupby(["analysis", "source", "model", "method", "run", "reading"], sort=True):
        print(f"{analysis} {source}, {model}, {method}, run {run_}, {reading} reading: {len(g)} collections, {int(g.affected.sum())} affected")
        print(f"  old: median ERCE deterministic {g.old_erce_T_det.median():.4f}, sigma {g.old_erce_T_sigma.median():.4f}, predicted sigma {g.old_erce_T_hat.median():.4f}; sigma - deterministic median {g.old_sigma_det_delta.median():+.4f}; {count(g.old_det_reading)}   |   sigma - predicted sigma: {count(g.old_hat_reading)}")
        print(f"  new: median ERCE deterministic {g.new_erce_T_det.median():.4f}, sigma {g.new_erce_T_sigma.median():.4f}, predicted sigma {g.new_erce_T_hat.median():.4f}; sigma - deterministic median {g.new_sigma_det_delta.median():+.4f}; {count(g.new_det_reading)}   |   sigma - predicted sigma: {count(g.new_hat_reading)}")
        for _, r in g[g.affected | g.moved].sort_values("collection").iterrows():
            print(f"    {r.collection:24s} T of sigma {r.old_T_sigma:9.3g} -> {r.new_T_sigma:9.3g} | ERCE sigma {r.old_erce_T_sigma:.4f} -> {r.new_erce_T_sigma:.4f} | sigma - det {r.old_sigma_det_delta:+.4f} {r.old_det_reading} -> {r.new_sigma_det_delta:+.4f} [{r.new_sigma_det_lo:+.4f}; {r.new_sigma_det_hi:+.4f}] {r.new_det_reading}")
        print()


if __name__ == "__main__":
    {"inputs": inputs, "run": lambda: run(int(sys.argv[2])), "gate": gate, "report": report, "partial": lambda: report(True)}[sys.argv[1]]()
