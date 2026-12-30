"""Confirmation of the claims of ``p143_NOTA_2026-12-26.md`` on the new questions, with everything fitted on the old ones.

Stages: ``features`` stores for the new collections what ``p114_features.py`` stores for the old ones (in a folder of
its own); ``run`` computes one condition; ``table`` prints the claims and whether each is confirmed.
With P143_SMOKE=1 the old questions of a collection are split in two halves that play the parts of old and new,
to try the code before any new data exist; its output goes to another folder and is not a result.

Usage: python p143_confirmation.py features | run <re-ranker> <reader> <collection> <depth> | all [workers] | table
"""
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

import p134_certified_cuts as P134

ARGS = P134.ARGS
HERE = Path(__file__).resolve().parent
import p114_abstention_three_groups as A  # noqa: E402
import p114_features as F  # noqa: E402
import p140_strong_signals_both_sides as P140  # noqa: E402
from p2_sigma_information import auroc  # noqa: E402
from p97_sigma_predicted_from_mean import label  # noqa: E402

H = Path.home() / "replica_cohen"; SMOKE = bool(os.environ.get("P143_SMOKE")); OLD_STORE = F.STORE; NEW_STORE = H / "p143" / "features"
ROWS = H / "p143" / ("rows_smoke" if SMOKE else "rows"); SEED, BOOT, MARGIN, TARGET = 143, 2000, 0.01, 0.30
DATA, RERANKERS, READERS, DEPTHS, SOURCES = ("triviaqa", "popqa"), ("minilm6", "bgem3"), ("qwen7b", "phi35"), (5, 10), ("public", "laplace", "laplace_unit")


def features():
    """Runs ``p114_features.extract`` for every new condition, one process each, writing to the folder of this analysis."""
    NEW_STORE.mkdir(parents=True, exist_ok=True)
    for rr in RERANKERS:
        for reader in READERS:
            for data in DATA:
                for k in DEPTHS:
                    if (NEW_STORE / f"{rr}_{reader}_{data}2_k{k}.npz").exists():
                        continue
                    code = f"import p114_features as F; from pathlib import Path; F.STORE = Path({str(NEW_STORE)!r}); F.extract({data + '2'!r}, {k})"
                    r = subprocess.run([sys.executable, "-c", code], cwd=HERE, env={**os.environ, "P98_RR": rr, "P98_READER": reader}, capture_output=True, text=True)
                    print((r.stdout.strip() or r.stderr.strip()[-300:]), flush=True)
    print("FEATURES_DONE", flush=True)


def pair(rr, reader, data, k):
    """The old and the new questions of one condition, with the strong and the weak sets of signals."""
    if SMOKE:
        z = P140.load(rr, reader, data, k); n = len(z["y"]); perm = np.random.default_rng(SEED).permutation(n); cut = lambda idx: {a: (v[idx] if getattr(v, "shape", (0,))[:1] == (n,) else v) for a, v in z.items()}
        return cut(perm[:n // 2]), cut(perm[n // 2:])
    old = P140.load(rr, reader, data, k); F.STORE = NEW_STORE
    try:
        new = P140.load(rr, reader, data + "2", k)
    finally:
        F.STORE = OLD_STORE
    return old, new


def run(rr, reader, data, k):
    k = int(k); zo, zn = pair(rr, reader, data, k); no, nn = len(zo["y"]), len(zn["y"]); yall = np.concatenate([zo["y"], zn["y"]]).astype(float); yn = zn["y"].astype(bool); old = np.arange(no)
    both = lambda name: np.vstack([np.asarray(zo[name], float).reshape(no, -1), np.asarray(zn[name], float).reshape(nn, -1)])
    fitted = lambda X, idx=old: A.combination(X, yall, idx)[0]; head = {"reranker": rr, "reader": reader, "data": data, "k": k}; rows = []
    S, R, s3, c1 = both("score"), both("conf"), both("weak_score"), both("weak_conf")
    P = {"after": -c1[:, 0], "after strong": fitted(R), "before strong": fitted(S), "both strong": fitted(np.column_stack([S, R]))}
    comps = {"claim 1: combined reader signals over the mean log-probability": ("after strong", "after"), "claim 2: strong reader set minus strong set before generation": ("after strong", "before strong"),
             "claim 3: both strong sets minus the strong reader set": ("both strong", "after strong")}
    for src in SOURCES:
        if f"{src}/sigma" in zo and f"{src}/sigma" in zn:
            base = np.column_stack([S, both(f"{src}/mu")]); P[f"{src} base"] = fitted(base); P[f"{src} sigma"] = fitted(np.column_stack([base, both(f"{src}/sigma")]))
            comps[f"claim 4: {src} over the strong set before generation"] = (f"{src} sigma", f"{src} base")
    idx = np.random.default_rng(SEED).integers(0, nn, (BOOT, nn))
    for c, (a, b) in comps.items():
        pa, pb = P[a][no:], P[b][no:]; dd = np.array([auroc(pa[i], yn[i]) - auroc(pb[i], yn[i]) for i in idx]); est = auroc(pa, yn) - auroc(pb, yn); lo, hi = np.percentile(dd, [2.5, 97.5])
        rows.append({**head, "kind": "detection", "name": c, "with": float(auroc(pa, yn)), "without": float(auroc(pb, yn)), "delta": float(est), "lo": float(lo), "hi": float(hi), "reading": label(est, lo, hi, MARGIN)})
    perm = np.random.default_rng(SEED).permutation(no); fit, cal = perm[:int(0.57 * no)], perm[int(0.57 * no):]; test = no + np.arange(nn); r = np.random.default_rng(SEED + 1).random(no + nn); inf = np.array([np.inf])
    for signals, Sx, Rx in (("strong", S, R), ("p98b", s3, c1)):
        risk = fitted(Sx, fit); combo = -fitted(np.column_stack([Sx, Rx]), fit); conf = Rx[:, 0] if Rx.shape[1] == 1 else -fitted(Rx, fit)
        cuts1 = np.array([np.inf] + [np.quantile(risk[fit], 1 - s) for s in P134.SKIPS[1:]]); rcuts = np.array([np.inf] + list(1 - P134.SKIPS[1:])); sig = {"conf": conf, "combo": combo}
        cuts2 = {s: np.quantile(v[fit], 1 - P134.SHARES) for s, v in sig.items()}; res = {}; lev = P134.DELTA / (len(P134.SKIPS) * len(P134.SHARES))
        for name, s in zip(P134.POLICIES[:2], ("conf", "combo")):
            c = P134.choose(*P134.counts(risk, sig[s], yall, cal, inf, cuts2[s]), TARGET, P134.DELTA / len(P134.SHARES)); res[name] = P134.measure(risk, sig[s], yall, test, np.inf, cuts2[s][c[1]]) if c else (0.0, 0.0, 0.0, 0)
        for name, rname, s in zip(P134.POLICIES[2:4], P134.POLICIES[4:], ("conf", "combo")):
            c = P134.choose(*P134.counts(risk, sig[s], yall, cal, cuts1, cuts2[s]), TARGET, lev); res[name] = P134.measure(risk, sig[s], yall, test, cuts1[c[0]], cuts2[s][c[1]]) if c else (0.0, 0.0, 0.0, 0)
            i = c[0] if c else 0; nr, wr = P134.counts(r, sig[s], yall, cal, rcuts, cuts2[s]); cr = P134.choose(nr[i:i + 1], wr[i:i + 1], TARGET, lev)
            res[rname] = P134.measure(r, sig[s], yall, test, rcuts[i], cuts2[s][cr[1]]) if cr else (1 - float(np.mean(r[test] < rcuts[i])), 0.0, 0.0, 0)
        for name, (avoided, correct, wrong, delivered) in res.items():
            low = float(beta.ppf(0.05, wrong, delivered - wrong + 1)) if wrong > 0 else 0.0
            rows.append({**head, "kind": "decision", "signals": signals, "name": name, "calls_avoided": float(avoided), "correct": float(correct), "delivered": int(delivered), "wrong": int(wrong),
                         "error": float(wrong / delivered) if delivered else float("nan"), "error_lower_bound": low})
    ROWS.mkdir(parents=True, exist_ok=True); json.dump({"old": no, "new": nn, "rows": rows}, open(ROWS / f"rows_{rr}_{reader}_{data}_k{k}.json", "w")); return f"{rr} {reader} {data} k{k}: {no} old, {nn} new"


def star(c):
    return run(*c)


def table():
    J = [json.load(open(f)) for f in sorted(ROWS.glob("rows_*.json"))]; d = pd.DataFrame([r for j in J for r in j["rows"]]); det = d[d.kind == "detection"]; dec = d[d.kind == "decision"]; key = ["reranker", "reader", "data", "k"]
    print(("SMOKE TEST ON THE OLD QUESTIONS SPLIT IN TWO: NOT A RESULT\n" if SMOKE else "") + f"{len(J)} conditions; old questions {sorted({j['old'] for j in J})}, new questions {sorted({j['new'] for j in J})}\n")
    verdict = lambda ok: "CONFIRMED" if ok else "NOT CONFIRMED"
    def count(name, data, rr=None):
        x = det[(det.name == name) & (det.data == data) & ((det.reranker == rr) if rr else True)]; return int((x.reading == "higher").sum()), len(x), float(x.delta.mean()) if len(x) else float("nan")
    for data in DATA:
        h, n, m = count("claim 1: combined reader signals over the mean log-probability", data); print(f"claim 1, {data}: higher in {h} of {n} (mean {m:+.4f}); needs 6 of 8: {verdict(h >= 6 and n == 8)}")
    h, n, m = count("claim 2: strong reader set minus strong set before generation", "triviaqa"); print(f"claim 2, triviaqa: higher in {h} of {n} (mean {m:+.4f}); needs 6 of 8: {verdict(h >= 6 and n == 8)}")
    h, n, m = count("claim 2: strong reader set minus strong set before generation", "popqa"); print(f"         popqa (no prediction): higher in {h} of {n} (mean {m:+.4f})")
    h, n, m = count("claim 3: both strong sets minus the strong reader set", "popqa"); print(f"claim 3, popqa: higher in {h} of {n} (mean {m:+.4f}); needs 6 of 8: {verdict(h >= 6 and n == 8)}")
    h, n, m = count("claim 3: both strong sets minus the strong reader set", "triviaqa"); print(f"         triviaqa (no prediction): higher in {h} of {n} (mean {m:+.4f})")
    for src in ("laplace", "laplace_unit"):
        h, n, m = count(f"claim 4: {src} over the strong set before generation", "popqa", "bgem3"); print(f"claim 4, {src}, bgem3, popqa: higher in {h} of {n} (mean {m:+.4f}); needs 3 of 4: {verdict(h >= 3 and n == 4)}")
        for data, rr in (("popqa", "minilm6"), ("triviaqa", "bgem3"), ("triviaqa", "minilm6")):
            h, n, m = count(f"claim 4: {src} over the strong set before generation", data, rr); print(f"         {src}, {rr}, {data} (no prediction): higher in {h} of {n} (mean {m:+.4f})")
    for data in DATA:
        h, n, m = count("claim 4: public over the strong set before generation", data); print(f"claim 4, dropout, {data}: higher in {h} of {n} (mean {m:+.4f}); needs at most 1 of 8: {verdict(h <= 1 and n == 8)}")
    for signals in ("strong", "p98b"):
        x = dec[dec.signals == signals]; print(f"\ndecision with the {signals} signals" + ("" if signals == "strong" else " (for reference, no prediction)"))
        for name in P134.POLICIES[:4]:
            y = x[x.name == name]; ok = ((y.error <= TARGET) | (y.error_lower_bound <= TARGET) | (y.delivered == 0)); print(f"  {'claim 5, ' if signals == 'strong' else ''}{name}: error at most {TARGET} or not significantly above in {int(ok.sum())} of {len(y)}; delivers nothing in {int((y.delivered == 0).sum())}; largest error {y.error.max():.4f}"
                                                                                                                 + (f"; needs 14 of 16: {verdict(ok.sum() >= 14 and len(y) == 16)}" if signals == "strong" else ""))
        p = x.pivot_table(index=key, columns="name", values=["calls_avoided", "correct"]); f, ref, rnd = P134.POLICIES[2], P134.POLICIES[1], P134.POLICIES[4]
        useful = (p[("calls_avoided", f)] >= 0.10) & (p[("correct", f)] >= 0.93 * p[("correct", ref)]) & (p[("correct", f)] > 0); chance = p[("correct", f)] - p[("correct", rnd)] > 0.02
        for data in DATA:
            sel = p.index.get_level_values("data") == data; u, c = int(useful[sel].sum()), int(chance[sel].sum())
            print(f"  {'claim 6, ' if signals == 'strong' else ''}{f}, {data}: useful in {u} of {int(sel.sum())} (median calls avoided {p[('calls_avoided', f)][sel].median():.3f}, correct {p[('correct', f)][sel].median():.4f} against {p[('correct', ref)][sel].median():.4f})"
                  + (f"; needs 6 of 8: {verdict(u >= 6 and sel.sum() == 8)}" if signals == "strong" and data == "popqa" else "") + f" | {'claim 7, ' if signals == 'strong' else ''}above its random filter in {c}" + (f"; needs 6 of 8: {verdict(c >= 6 and sel.sum() == 8)}" if signals == "strong" else ""))
    d.to_csv(HERE / "out" / ("p143_smoke_rows.csv" if SMOKE else "p143_rows.csv"), index=False)


if __name__ == "__main__":
    if ARGS[0] == "features":
        features()
    elif ARGS[0] == "run":
        print(run(*ARGS[1:5]))
    elif ARGS[0] == "all":
        todo = [(rr, reader, data, k) for rr in RERANKERS for reader in READERS for data in DATA for k in DEPTHS]
        with Pool(int(ARGS[1]) if len(ARGS) > 1 else 4) as pool:
            for h in pool.imap_unordered(star, todo):
                print(h, flush=True)
    else:
        table()
