"""The certified decision of ``p134`` with the strong signals, the label of the judge and the targets 0.20 and 0.10 (plan: ``p155_NOTA_2026-12-27.md``).

Usage: python p155_certified_decision_stricter_targets.py all [workers] | table
"""
import sys
from multiprocessing import Pool

ARG = sys.argv[1:]; sys.argv = sys.argv[:1] + ["table"]
import p147_judge_label as J  # noqa: E402  (the label of the judge; the strong signals of p140 through p134.LOAD)

P134 = J.P134; P134.TARGETS = (0.20, 0.10); P134.NAME, P134.ROWS = "p155_certified_cuts", "p155_rows"


def one(c):
    return P134.run(*c)[:80]


if __name__ == "__main__":
    if ARG[0] == "all":
        with Pool(int(ARG[1]) if len(ARG) > 1 else 4) as pool:
            for h in pool.imap_unordered(one, P134.every()):
                print(h, flush=True)
    else:
        print("LABEL: the judge model says the answer is not correct.  Strong signals of p140.  Targets 0.20 and 0.10 (chosen after the tables of p147 and p154).\n"); P134.table()
