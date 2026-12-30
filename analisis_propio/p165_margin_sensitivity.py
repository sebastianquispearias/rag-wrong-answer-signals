"""Readings of the confirmation on new questions under other margins (plan: ``p165_NOTA_2026-12-28.md``).

Usage: python p165_margin_sensitivity.py

Reads the detection rows stored by ``p157`` and labels each difference again with ``p97.label`` under three
margins. The margin of the plan must reproduce the stored reading in every row, otherwise nothing is printed.
"""
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p97_sigma_predicted_from_mean as P97  # noqa: E402

MARGINS, PLAN = (0.005, 0.01, 0.02), 0.01
ROWS = os.path.expanduser("~/replica_cohen/p157/rows/*.json")


def main():
    """Print, per claim and collection, the count of each label under each margin."""
    rows = [r for f in sorted(glob.glob(ROWS)) for r in json.load(open(f))["rows"] if r.get("kind") == "detection" and "lo" in r]
    bad = sum(P97.label(r["delta"], r["lo"], r["hi"], PLAN) != r["reading"] for r in rows)
    print(f"rows: {len(rows)}; gate (margin {PLAN} reproduces the stored reading): {len(rows) - bad} of {len(rows)}: {'PASSED' if bad == 0 else 'FAILED'}")
    if bad:
        return
    count = collections.defaultdict(collections.Counter)
    for r in rows:
        for m in MARGINS:
            count[(r["name"], r["data"], m)][P97.label(r["delta"], r["lo"], r["hi"], m)] += 1
    last = None
    for (name, data, m), c in sorted(count.items()):
        if (name, data) != last:
            print(f"\n{name} | {data}"); last = (name, data)
        print(f"  margin {m:.3f}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))


if __name__ == "__main__":
    main()
