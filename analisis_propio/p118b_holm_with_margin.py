"""Recount of ``p118`` asking, besides Holm at 0.05, for a gain of at least 0.01 in AUROC (the margin of ``p98b``).

``p118_holm_detection.py`` counts as positive every difference above zero that is significant after Holm; its plan
(``p114_NOTA_2026-12-24.md``, p118) does not ask for the margin that the other analyses use.  The second independent review
of 25 December (error 1) points at the difference.  This script reads the committed outputs ``out/p118_holm_*.txt``
and counts, among the differences that remain after Holm, those of at least 0.01.  It recomputes nothing.

Usage: python p118b_holm_with_margin.py
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent; MARGIN = 0.01; total = {}
for f in sorted((HERE / "out").glob("p118_holm_*.txt")):
    print(f.name)
    for line in open(f):
        m = re.match(r"(\S+)\s+(sigma over .*?)\s+(\d+) results;.*after Holm (\d+) .*?remaining: (.*)", line)
        if m:
            d = [(x[0], float(x[1])) for x in re.findall(r"(\w+) \w+ k\d+ ([+-]\d\.\d+)", m[5])]; keep = [x for x in d if x[1] >= MARGIN]
            by = ", ".join(f"{c} {sum(x[0] == c for x in keep)}" for c in ("nq", "hotpotqa", "triviaqa", "popqa"))
            print(f"  {m[1]:13s}{m[2]:36s} positive after Holm {m[4]:>2s} of {m[3]} | of those, with a gain of at least {MARGIN}: {len(keep)} ({by})")
            k = (m[1], m[2]); total[k] = [total.get(k, [0, 0, 0])[0] + int(m[3]), total.get(k, [0, 0, 0])[1] + int(m[4]), total.get(k, [0, 0, 0])[2] + len(keep)]
print("all the files together")
for (src, comp), (n, a, b) in total.items():
    print(f"  {src:13s}{comp:36s} positive after Holm {a:>2d} of {n} | with a gain of at least {MARGIN}: {b}")
