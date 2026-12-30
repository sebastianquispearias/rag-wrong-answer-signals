"""The confirmation of ``p143`` with the label of the judge (plan: ``p157_NOTA_2026-12-27.md``).

``items`` writes the answers to the new questions that the judge has not seen; the other subcommands are those of ``p143_confirmation.py``.

Usage: python p157_confirmation_with_the_judge.py items | all [workers] | table
"""
import json
import sys
from functools import lru_cache
from multiprocessing import Pool

ARG = sys.argv[1:]; sys.argv = sys.argv[:1] + ["table"]
import p147_judge_label as J  # noqa: E402
import p143_confirmation as C  # noqa: E402

W = J.H / "p157"; W.mkdir(exist_ok=True); C.ROWS = W / "rows"


@lru_cache(maxsize=None)
def verdicts():
    return {r["id"]: r["correct"] for f in (J.W / "judge.jsonl", W / "judge.jsonl") if f.exists() for r in map(json.loads, open(f))}


J.verdicts = verdicts


def items():
    old = set(verdicts()); U = {}; C.F.STORE = C.NEW_STORE
    for rr in C.RERANKERS:
        for reader in C.READERS:
            for data in C.DATA:
                for k in C.DEPTHS:
                    for h, q, g, a in J.keys(rr, reader, data + "2", k, J.P144.ORIGINAL(rr, reader, data + "2", k)["qid"]):
                        if h not in old:
                            U.setdefault(h, {"id": h, "question": q, "gold": list(g), "answer": a})
    json.dump(list(U.values()), open(W / "items.json", "w")); print(len(U), "distinct answers to the new questions that the judge has not seen")


if __name__ == "__main__":
    if ARG[0] == "items":
        items()
    elif ARG[0] == "all":
        todo = [(rr, reader, data, k) for rr in C.RERANKERS for reader in C.READERS for data in C.DATA for k in C.DEPTHS]
        with Pool(int(ARG[1]) if len(ARG) > 1 else 4) as pool:
            for h in pool.starmap(C.run, todo):
                print(h, flush=True)
    else:
        print("LABEL: the judge model says the answer is not correct.\n"); C.table()
