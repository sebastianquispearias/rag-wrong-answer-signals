"""The analyses of ``p149``, ``p150`` and ``p151`` with the label of the judge (plan: ``p154_NOTA_2026-12-27.md``).

Usage: python p154_more_analyses_with_the_judge.py p149|p150|p151 [workers] | table
"""
import sys
from multiprocessing import Pool

ARG = sys.argv[1:]; sys.argv = sys.argv[:1] + ["table"]
import p147_judge_label as J  # noqa: E402  (replaces the label that p114_features.load returns)
import p149_shape_features_in_the_control as P149  # noqa: E402
import p150_delivery_cut_against_published_procedures as P150  # noqa: E402
import p151_full_mahalanobis as P151  # noqa: E402

W = J.H / "p154"; P149.ROWS, P150.ROWS, P151.ROWS = W / "p149", W / "p150", W / "p151"
P150.P.LOAD = J.load                                        # the signals of p150 (those of p98b), with the label of the judge


def one(job):
    name, c = job; return {"p149": P149.run, "p150": P150.run, "p151": P151.run}[name](*c)


if __name__ == "__main__":
    if ARG[0] == "table":
        print("LABEL: the judge model says the answer is not correct.\n")
        for name, mod in (("p149", P149), ("p150", P150), ("p151", P151)):
            print(f"################ {name} ################"); mod.table(); print()
    else:
        done = {f.stem for f in (W / ARG[0]).glob("rows_*.json")} if (W / ARG[0]).exists() else set()
        with Pool(int(ARG[1]) if len(ARG) > 1 else 4) as pool:
            for h in pool.imap_unordered(one, [(ARG[0], c) for c in J.P134.every() if f"rows_{c[0]}_{c[1]}_{c[2]}_k{c[3]}" not in done]):
                print(h, flush=True)
