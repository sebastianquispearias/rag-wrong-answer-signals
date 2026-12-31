"""The calibration inventory with bge dropout on eight collections and one run per configuration (plan: ``p176_NOTA_2026-12-31.md``).

Usage: python p176_calibration_inventory.py run <workers> | report

``run`` applies ``p158`` and ``p158b`` unchanged to the rows of ``~/replica_cohen/p132_bge3`` (the three new rows of bge
dropout, after ``p132 inputs`` and ``p132 run`` there). ``report`` joins them to the committed summaries and prints the counts
of ``p171`` for the 143 rows of the article (gate against ``out/p171_report.txt``), for the 146, for the main inventory and for
the repeated runs, and the counts by place of dropout of ``p173`` on the main inventory.
"""
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

HOME = Path.home() / "replica_cohen"
os.environ.update({"P132_DIR": str(HOME / "p132_bge3"), "P158_DIR": str(HOME / "p158_bge3"), "P158B_DIR": str(HOME / "p158b_bge3")})
ARG, sys.argv = sys.argv[1:], sys.argv[:1]
import p158b_isotonic_intervals as P158B  # noqa: E402
import p171_calibration_counts_143 as P171  # noqa: E402
import p173_sign_by_place_of_dropout as P173  # noqa: E402

P158, P132 = P158B.P, P158B.P.P132
P158.SRC = P158B.SRC = HOME / "p132_bge3"
OUT = P171.OUT


def main_inventory(d):
    """One run per configuration: the run trained first (rule of the note)."""
    small = d["analysis"] == "p103"; head = d["method"] == "head"
    return (d["analysis"] == "p107") | (small & head & (d["run"] == "s1")) | (small & ~head & (d["run"] == "first"))


def report():
    a, b, c = (pd.read_csv(OUT / f"{n}_summary.csv") for n in ("p158", "p132", "p158b")); b = b.set_index("file").loc[a["file"]].reset_index()
    na, nb, nc = P158.table()[0], P132.table()[0], P158B.table()[0]
    assert list(na["file"]) == list(nb["file"]) == list(nc["file"]) and nc["temperature_det_reading"].notna().all(), "the three new rows must be complete"
    print("new rows:"); print(nc[["model", "method", "collection", "reading", "cal_pairs", "temperature_det_delta", "temperature_det_reading", "temperature_hat_reading", "isotonic_det_delta", "isotonic_det_reading", "isotonic_hat_reading"]].round(4).to_string(index=False))
    old = ~a["model"].str.contains("evidential"); stored = " ".join((OUT / "p171_report.txt").read_text().split()); lines = [f"{k}: {v}" for k, v in P171.counts(a[old], b[old.values], c[old.values]).items()]
    missing = [x for x in lines if " ".join(x.split()) not in stored]
    print(f"\ncounts of the 143 rows compared with out/p171_report.txt: {len(lines)}, not found: {len(missing)}"); print("GATE PASSED" if not missing else "GATE FAILED")
    if missing:
        sys.exit(1)
    for x in (na, nb, nc):
        x["file"] = "b" + x["file"].astype(str)
    A, B, C = (pd.concat([x[old.values], y], ignore_index=True) for x, y in ((a, na), (b, nb), (c, nc)))
    main = main_inventory(A)
    for title, keep in (("146 rows: the 143 of the article and the three new ones", main | ~main), ("main inventory, one run per configuration", main), ("repeated runs, left out of the main inventory", ~main)):
        print(f"\n== {title} ==")
        for k, v in P171.counts(A[keep], B[keep.values], C[keep.values]).items():
            print(f"  {k}: {v}")
        x = A[keep]
        print(f"  isotonic regression: Brier score lower with dispersion in {int((x['isotonic_brier_sigma'] < x['isotonic_brier_det']).sum())} of {len(x)}; logarithmic loss lower in {int((x['isotonic_logloss_sigma'] < x['isotonic_logloss_det']).sum())} of {len(x)}")
        for (m, p), g in x.groupby(["model", "method"]):
            print(f"    {m:20s} {p:18s} rows {len(g):2d} (runs {', '.join(sorted(g['run'].unique()))}; collections {g['collection'].nunique()}): Brier lower in {int((g['isotonic_brier_sigma'] < g['isotonic_brier_det']).sum()):2d} (median {(g['isotonic_brier_sigma'] - g['isotonic_brier_det']).median():+.5f}), logarithmic loss lower in {int((g['isotonic_logloss_sigma'] < g['isotonic_logloss_det']).sum()):2d} (median {(g['isotonic_logloss_sigma'] - g['isotonic_logloss_det']).median():+.5f})")
    print("\n== by place of dropout (p173), main inventory: small BERT, standard relevance, six collections ==")
    r, s = pd.read_csv(OUT / "p111_summary.csv"), pd.read_csv(OUT / "p158b_summary.csv"); m = r.merge(s[P173.KEY + ["temperature_det_delta", "temperature_det_reading"]], on=P173.KEY)
    m = m[m["model"].isin(["BERT-L2", "BERT-L4"]) & (m["reading"] == "standard") & m["collection"].isin(P173.SIX) & m["method"].isin(["head", "full_B", "full_D"])]
    m = m[((m["method"] == "head") & (m["run"] == "s1")) | ((m["method"] != "head") & (m["run"] == "first"))]
    for place, g in m.groupby(m["method"].map({"head": "dropout in the head alone", "full_B": "dropout in the whole network", "full_D": "dropout in the whole network"})):
        print(f"{place}: {len(g)} rows ({', '.join(f'{k[0]} {k[1]} {k[2]} {v}' for k, v in g.groupby(['model', 'method', 'run']).size().items())})")
        print(f"  no recalibration: median difference {g['raw_sigma_det_delta'].median():+.4f}; negative in {int((g['raw_sigma_det_delta'] < 0).sum())} of {len(g)}; labels {dict(Counter(g['raw_sigma_det_reading']))}")
        print(f"  temperature:      median difference {g['temperature_det_delta'].median():+.4f}; negative in {int((g['temperature_det_delta'] < 0).sum())} of {len(g)}; labels {dict(Counter(g['temperature_det_reading']))}")


if __name__ == "__main__":
    if ARG[0] == "run":
        P158.run(int(ARG[1])); P158B.run(int(ARG[1]))
    else:
        report()
