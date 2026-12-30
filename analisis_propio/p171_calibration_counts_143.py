"""Counts of the calibration study without the rows of the evidential head (plan: ``p171_NOTA_2026-12-29.md``).

Usage: python p171_calibration_counts_143.py

Reads ``out/p132_summary.csv``, ``out/p158_summary.csv`` and ``out/p158b_summary.csv``. With every row it must reproduce the
counts quoted from ``p132``, ``p158`` and ``p158b``; then it prints them for the rows that are not of the evidential head.
"""
import pathlib
from collections import Counter

import pandas as pd

import p97_sigma_predicted_from_mean as P97

OUT = pathlib.Path(__file__).parent / "out"
MARGIN = 0.005
ORDER = ("equivalent", "higher", "lower", "difference smaller than the margin", "no difference detected")


def counts(a, b, c):
    """The counts of the article for one selection of rows of the three summaries."""
    r = {"rows": len(c)}
    for cal in ("temperature", "isotonic"):
        for other in ("det", "hat"):
            k = Counter(c[f"{cal}_{other}_reading"]); r[f"{cal}, dispersion minus {'deterministic' if other == 'det' else 'predicted dispersion'}"] = ", ".join(f"{x} {k[x]}" for x in ORDER if k[x]) + f"; median {c[f'{cal}_{other}_delta'].median():+.4f}"
    for cal in ("platt", "isotonic"):
        r[f"{cal} lowers the ERCE of the temperature by {MARGIN} or more"] = f"deterministic {int((a['temperature_erce_det'] - a[f'{cal}_erce_det'] >= MARGIN).sum())}, dispersion {int((a['temperature_erce_sigma'] - a[f'{cal}_erce_sigma'] >= MARGIN).sum())}"
    ceiling = b[["old_T_det", "old_T_mean", "old_T_sigma", "old_T_hat"]].ge(99).any(axis=1)
    lab = lambda p: [P97.label(d, lo, hi, MARGIN) for d, lo, hi in zip(b[f"{p}_sigma_det_delta"], b[f"{p}_sigma_det_lo"], b[f"{p}_sigma_det_hi"])]
    r["rows with a median temperature at the first bound"] = f"{int(ceiling.sum())}, through the dispersion {int(b['old_T_sigma'].ge(99).sum())}, through the deterministic score {int(b['old_T_det'].ge(99).sum())}"
    r["rows whose reading of dispersion against deterministic changes with the wider bound"] = sum(x != y for x, y in zip(lab("old"), lab("new")))
    return r


def main():
    a, b, c = (pd.read_csv(OUT / f"{n}_summary.csv") for n in ("p158", "p132", "p158b"))
    assert list(a["file"]) == list(c["file"]) and set(a["file"]) == set(b["file"]); b = b.set_index("file").loc[a["file"]].reset_index()
    for title, keep in (("all 167 rows (gate: the counts quoted before)", a["model"].notna()), ("143 rows, without the evidential head", ~a["model"].str.contains("evidential"))):
        print(f"\n== {title} ==")
        for k, v in counts(a[keep], b[keep.values], c[keep.values]).items():
            print(f"  {k}: {v}")
    keep = ~a["model"].str.contains("evidential"); x = a[keep]
    print("\n== isotonic regression, 143 rows: rows where the dispersion is lower (better) than the deterministic score ==")
    print(f"  Brier score {int((x['isotonic_brier_sigma'] < x['isotonic_brier_det']).sum())} of {len(x)}, median difference {(x['isotonic_brier_sigma'] - x['isotonic_brier_det']).median():+.5f}; logarithmic loss {int((x['isotonic_logloss_sigma'] < x['isotonic_logloss_det']).sum())} of {len(x)}, median difference {(x['isotonic_logloss_sigma'] - x['isotonic_logloss_det']).median():+.5f}; ERCE {int((x['isotonic_erce_sigma'] < x['isotonic_erce_det']).sum())} of {len(x)}, median difference {(x['isotonic_erce_sigma'] - x['isotonic_erce_det']).median():+.5f}")
    for (m, p), g in x.groupby(["model", "method"]):
        print(f"  {m:20s} {p:18s} rows {len(g):2d}: Brier lower in {int((g['isotonic_brier_sigma'] < g['isotonic_brier_det']).sum()):2d} (median {(g['isotonic_brier_sigma'] - g['isotonic_brier_det']).median():+.5f}), logarithmic loss lower in {int((g['isotonic_logloss_sigma'] < g['isotonic_logloss_det']).sum()):2d} (median {(g['isotonic_logloss_sigma'] - g['isotonic_logloss_det']).median():+.5f})")
    print("\ncomposition of the 143 rows:"); print(x.groupby(["model", "method"]).size().to_string()); print("collections:", sorted(x["collection"].unique()), "| readings:", x["reading"].value_counts().to_dict())


if __name__ == "__main__":
    main()
