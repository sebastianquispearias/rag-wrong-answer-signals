"""Gain of the dropout dispersion by number of passes (``p124``) next to the time of those passes (``p131b``).

Plan: ``p161_NOTA_2026-12-27.md``.  Reads the committed outputs only.

Usage: python p161_gain_against_cost.py
"""
import re
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
LINE = re.compile(r"\s*(\d+) samples: .*sigma over mean ([+-]\d\.\d+) .*\| sigma over reader confidence \+ mean ([+-]\d\.\d+)")
COST = re.compile(r"\s*dropout, (\d+) passes on the first passages\s+([\d.]+) ms \|\s+([\d.]+) of the re-ranking")

if __name__ == "__main__":
    rows = []
    for f in sorted(OUT.glob("p124_fewer_samples_minilm6_*.txt")):
        _, _, _, _, reader, data, k = f.stem.split("_")
        for line in f.read_text().splitlines():
            m = LINE.match(line)
            if m:
                rows.append({"reader": reader, "data": data, "k": k, "passes": int(m[1]), "over_mean": float(m[2]), "over_confidence": float(m[3])})
    d = pd.DataFrame(rows); cost = {}
    for line in (OUT / "p131b_report.txt").read_text().split("bgem3:")[0].splitlines():
        m = COST.match(line)
        if m:
            cost[int(m[1])] = (float(m[2]), float(m[3]))
    print(f"MiniLM-L6, {d.groupby(['reader', 'data', 'k']).ngroups} conditions of p124 (label exact match, score signals of p98b); time of p131b.  Point values.\n")
    print("passes | time on the delivered passages | ratio to the re-ranking of the 200 candidates")
    for n, (ms, ratio) in sorted(cost.items()):
        print(f"{n:6d} | {ms:8.2f} ms | {ratio:.2f}")
    for col, word in (("over_mean", "added to score + mean"), ("over_confidence", "added to reader confidence + mean")):
        print(f"\nMean gain in AUROC of the dispersion {word}, by collection (4 conditions each) and number of passes:")
        t = d.pivot_table(index="data", columns="passes", values=col, aggfunc="mean").reindex(["nq", "hotpotqa", "triviaqa", "popqa"])
        for data, r in t.iterrows():
            full = r[150]; enough = next((n for n in (10, 30, 150) if full - r[n] <= 0.003), 150)
            tail = "below the margin 0.01 at 150 passes: the number of passes is irrelevant" if full < 0.01 else f"smallest number of passes within 0.003 of the gain at 150: {enough} ({cost[enough][0]:.2f} ms, {cost[enough][1]:.2f} of the re-ranking)"
            print(f"  {data:9s} 10: {r[10]:+.4f} | 30: {r[30]:+.4f} | 150: {r[150]:+.4f} | {tail}")
