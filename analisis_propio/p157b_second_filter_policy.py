"""Usefulness criterion of ``p143.table`` for the two filter policies, from the stored rows (note: ``p157b_NOTA_2026-12-27.md``).

Usage: python p157b_second_filter_policy.py
"""
import json
from pathlib import Path

import pandas as pd

H = Path.home() / "replica_cohen"
REF, FILTERS = "reference: score + confidence", ("score filter, then confidence", "score filter, then score + confidence")

if __name__ == "__main__":
    print("Not pre-specified.  useful = calls avoided >= 0.10, correct >= 0.93 of the reference 'score + confidence', some answer delivered.  Strong signals, target 0.30.\n")
    for tag, folder in (("p143, exact match", "p143"), ("p157, judge", "p157"), ("p160, judge, without the repeated texts", "p160")):
        rows = [r for f in sorted((H / folder / "rows").glob("rows_*.json")) for r in json.load(open(f))["rows"] if r["kind"] == "decision" and r["signals"] == "strong"]
        p = pd.DataFrame(rows).pivot_table(index=["reranker", "reader", "data", "k"], columns="name", values=["calls_avoided", "correct", "error"])
        for f in FILTERS:
            share = p[("correct", f)] / p[("correct", REF)]; useful = (p[("calls_avoided", f)] >= 0.10) & (share >= 0.93) & (p[("correct", f)] > 0)
            for data in ("triviaqa", "popqa"):
                s = p.index.get_level_values("data") == data
                print(f"{tag:40s} | {f:38s} | {data:8s} useful in {int(useful[s].sum())} of {int(s.sum())} | calls avoided {p[('calls_avoided', f)][s].min():.3f} to {p[('calls_avoided', f)][s].max():.3f}"
                      f" | correct over the reference {share[s].min():.3f} to {share[s].max():.3f} | error {p[('error', f)][s].min():.3f} to {p[('error', f)][s].max():.3f}")
        print()
