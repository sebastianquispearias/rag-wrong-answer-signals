"""Conditions where dropout dispersion gives a qualifying gain over the strong control under transfer between collections.

Usage: python p172_dropout_gain_under_transfer.py

Reads the rows stored by ``p147`` for ``p135`` (judge label) and lists, for the dropout dispersion of the public re-rankers on
PopQA under transfer, the differences labelled higher by the rule of ``p97`` at margin 0.01. It computes nothing new; it
documents a setting where the procedure detects a gain of dropout dispersion, found after the fact by an independent review.
"""
import glob
import json
import os

import p97_sigma_predicted_from_mean as P97

rows = [r for f in sorted(glob.glob(os.path.expanduser("~/replica_cohen/p147/p135/rows_*.json"))) for r in (lambda d: d["rows"] if isinstance(d, dict) else d)(json.load(open(f)))
        if r.get("source") == "public" and "transfer" in r.get("comparison", "")]
for data in ("nq", "hotpotqa", "triviaqa", "popqa"):
    sel = [r for r in rows if r["data"] == data]; high = [r for r in sel if P97.label(r["delta"], r["lo"], r["hi"], 0.01) == "higher"]
    print(f"{data}: dropout over the strong control under transfer, higher in {len(high)} of {len(sel)} conditions")
    for r in high:
        print(f"  {r['reranker']} {r['reader']} k={r['k']}: {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]")
