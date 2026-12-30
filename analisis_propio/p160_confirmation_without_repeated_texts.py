"""The confirmation of ``p157`` on the new questions whose text is not in the old sample (plan: ``p160_NOTA_2026-12-27.md``).

``p143_confirmation.run`` is used unchanged; only the function that hands it the old and the new questions is
wrapped, to drop the new records that repeat a text.

Usage: python p160_confirmation_without_repeated_texts.py counts | all [workers] | gate | table
"""
import json
import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

ARG = sys.argv[1:]; sys.argv = sys.argv[:1] + ["table"]
import p157_confirmation_with_the_judge as P157  # noqa: E402
C, J = P157.C, P157.J
W = J.H / "p160"; W.mkdir(exist_ok=True); P157_ROWS = C.ROWS; C.ROWS = W / "rows"; PAIR = C.pair


def questions(node):
    if isinstance(node, dict) and "question" in node:
        yield node
    elif isinstance(node, (dict, list)):
        for v in (node.values() if isinstance(node, dict) else node):
            yield from questions(v)


@lru_cache(maxsize=None)
def texts(rr, data):
    """Question text, lower-cased and stripped, by identifier."""
    return {str(x["qid"]): x["question"].strip().lower() for x in questions(json.load(open(J.H / f"p98_{rr}" / data / "plan.json")))}


def keep(rr, data, qids):
    """New records whose text is not in the old sample and is not a repetition inside the new one."""
    old = set(texts(rr, data).values()); new = texts(rr, data + "2"); seen = set(); mask = []
    for q in map(str, qids):
        t = new[q]; mask.append(t not in old and t not in seen); seen.add(t)
    return np.array(mask)


def pair(rr, reader, data, k):
    zo, zn = PAIR(rr, reader, data, k); n = len(zn["y"]); m = keep(rr, data, zn["qid"])
    return zo, {a: (v[m] if getattr(v, "shape", (0,))[:1] == (n,) else v) for a, v in zn.items()}


C.pair = pair


def counts():
    for data in C.DATA:
        zo, zn = PAIR("minilm6", "qwen7b", data, 5); m = keep("minilm6", data, zn["qid"]); old = set(texts("minilm6", data).values()); new = texts("minilm6", data + "2")
        print(f"{data}: old records {len(zo['y'])}, distinct texts {len(old)}; new records {len(zn['y'])}, distinct texts {len(set(new.values()))}; new records whose text is in the old sample {sum(new[str(q)] in old for q in zn['qid'])}; kept {int(m.sum())}")


def gate():
    worst, n = 0.0, 0
    for f in sorted(C.ROWS.glob("rows_*_triviaqa_*.json")):
        a = json.load(open(f))["rows"]; b = json.load(open(P157_ROWS / f.name))["rows"]
        for x, y in zip(a, b):
            for key in ("delta", "lo", "hi", "error", "correct", "calls_avoided"):
                if key in x and x[key] == x[key]:
                    worst = max(worst, abs(x[key] - y[key])); n += 1
    print(f"TriviaQA (no repeated text): {n} values compared with the rows of p157, largest absolute difference {worst:.3g}")
    print("GATE PASSED" if worst == 0 and n > 0 else "GATE FAILED"); return worst == 0 and n > 0


if __name__ == "__main__":
    if ARG[0] == "counts":
        counts()
    elif ARG[0] == "all":
        todo = [(rr, reader, data, k) for rr in C.RERANKERS for reader in C.READERS for data in C.DATA for k in C.DEPTHS]
        with Pool(int(ARG[1]) if len(ARG) > 1 else 4) as pool:
            for h in pool.starmap(C.run, todo):
                print(h, flush=True)
    elif ARG[0] == "gate":
        gate()
    elif gate():
        print("\nLABEL: the judge.  New questions without the records whose text is in the old sample or repeated in the new one.\n"); C.table()
