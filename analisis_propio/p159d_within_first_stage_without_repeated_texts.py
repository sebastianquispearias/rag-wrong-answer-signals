"""The analysis of ``p159c`` on the records that are the first occurrence of their question text (note: ``p170c_NOTA_2026-12-29.md``; not planned).

Usage: python p159d_within_first_stage_without_repeated_texts.py counts | all [workers] | table

``p159c.run`` is used unchanged. Only the function that hands it the stored condition is wrapped, to drop the records whose
question text, lower-cased and stripped, already occurred in the same condition. The folds of the remaining records are the
stored ones. TriviaQA has no repeated text, so its rows must equal those of ``p159c`` exactly, which is the gate.
"""
import json
import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import pandas as pd

ARG = sys.argv[1:]; sys.argv = sys.argv[:1] + ["table"]
import p159c_within_first_stage as M  # noqa: E402

B, P134 = M.B, M.P134; ORIGINAL = M.ROWS; M.ROWS = B.W / "rows_within_first_text"; NEW = B.new; KEYS = ("delta", "lo", "hi", "with", "without", "error", "correct", "calls_avoided", "empty", "above")


def questions(node):
    if isinstance(node, dict) and "question" in node:
        yield node
    elif isinstance(node, (dict, list)):
        for v in (node.values() if isinstance(node, dict) else node):
            yield from questions(v)


@lru_cache(maxsize=None)
def texts(rr, name):
    """Question text, lower-cased and stripped, by identifier."""
    return {str(x["qid"]): x["question"].strip().lower() for x in questions(json.load(open(B.J.H / f"p98_{rr}" / name / "plan.json")))}


def first(rr, name, qids):
    """True for the records whose text did not occur earlier in the condition."""
    T = texts(rr, name); seen = set(); mask = []
    for q in map(str, qids):
        mask.append(T[q] not in seen); seen.add(T[q])
    return np.array(mask)


def new(rr, name, k):
    z = NEW(rr, name, k); n = len(z["y"]); m = first(rr, name, z["qid"])
    return {a: (v[m] if getattr(v, "shape", (0,))[:1] == (n,) else v) for a, v in z.items()}


B.new = new


def counts():
    for s, rr, data, k in B.CONDITIONS:
        z = NEW(rr, f"{data}_{s}", int(k)); m = first(rr, f"{data}_{s}", z["qid"]); T = texts(rr, f"{data}_{s}"); fold = {}
        for q, f in zip(map(str, z["qid"]), z["fold"]):
            fold.setdefault(T[q], set()).add(int(f))
        print(f"{s} {rr} {data} k{k}: records {len(m)}, distinct texts {len(fold)}, texts in more than one fold {sum(len(v) > 1 for v in fold.values())}, kept {int(m.sum())}")


def table():
    a = pd.DataFrame([r for f in sorted(ORIGINAL.glob("rows_*.json")) for r in json.load(open(f))]); b = pd.DataFrame([r for f in sorted(M.ROWS.glob("rows_*.json")) for r in json.load(open(f))])
    on = ["stage", "reranker", "data", "k", "kind", "name"]; d = a.merge(b, on=on, suffixes=("", "_first")); t = d[d.data == "triviaqa"]
    worst = max(float(np.nanmax(np.abs(t[c] - t[c + "_first"]))) for c in KEYS); det_t = t[t.kind == "detection"]; labels = int((det_t.reading != det_t.reading_first).sum())
    unique = not a.duplicated(on).any() and not b.duplicated(on).any() and len(a.groupby(on[:4])) == len(b.groupby(on[:4])) == len(B.CONDITIONS)
    print(f"conditions: {len(a.groupby(on[:4]))} with all records, {len(b.groupby(on[:4]))} with first texts; TriviaQA (no repeated text): largest absolute difference with the rows of p159c {worst:.3g} over {len(t)} rows")
    print(f"TriviaQA: detection labels that differ from those of p159c {labels} of {len(det_t)}; keys unique and the {len(B.CONDITIONS)} conditions present: {unique}")
    ok = worst == 0 and labels == 0 and unique and len(t) > 0 and len(d) == len(a) == len(b); print("GATE PASSED" if ok else "GATE FAILED")
    if not ok:
        sys.exit(1)
    for s, rr in dict.fromkeys((c[0], c[1]) for c in B.CONDITIONS):
        z = NEW(rr, f"popqa_{s}", 5); m = first(rr, f"popqa_{s}", z["qid"]); print(f"PopQA {s} {rr}: records {len(m)}, kept as the first occurrence of their text {int(m.sum())}, dropped {int((~m).sum())}")
    print("\nNOT PLANNED. PopQA, everything fitted inside each first stage, all records -> records that are the first occurrence of their question text. Reader Qwen2.5-7B, label of the judge.\n")
    p = d[d.data == "popqa"]; det, dec = p[p.kind == "detection"], p[p.kind == "decision"]; cnt = lambda x, c: f"higher {int((x[c] == 'higher').sum())}, lower {int((x[c] == 'lower').sum())}, equivalent {int((x[c] == 'equivalent').sum())} of {len(x)}"
    for s in B.STAGES:
        print(f"== first stage: {s} ==")
        for name in list(dict.fromkeys(det.name)):
            v = det[(det.stage == s) & (det.name == name)]; print(f"  {name:44s} {cnt(v, 'reading')} (mean {v.delta.mean():+.4f})  ->  {cnt(v, 'reading_first')} (mean {v.delta_first.mean():+.4f})")
        for name in P134.POLICIES[:4]:
            v = dec[(dec.stage == s) & (dec.name == name)]
            print(f"  decision, {name:40s} pooled error above {M.TARGET} in {int((v.error > M.TARGET).sum())} of {len(v)} (largest {v.error.max():.4f})  ->  {int((v.error_first > M.TARGET).sum())} of {len(v)} (largest {v.error_first.max():.4f}); calls avoided {v.calls_avoided.mean():.3f} -> {v.calls_avoided_first.mean():.3f}; correct {v.correct.mean():.3f} -> {v.correct_first.mean():.3f}; splits above the target, largest share {v.above.max():.2f} -> {v.above_first.max():.2f}")
        print()
    ch = det[det.reading != det.reading_first]; print(f"detection rows of PopQA whose label changes: {len(ch)} of {len(det)}")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    if len(ch):
        print(ch[["stage", "reranker", "k", "name", "delta", "lo", "hi", "reading", "delta_first", "lo_first", "hi_first", "reading_first"]].round(4).to_string(index=False))


if __name__ == "__main__":
    if ARG[0] == "counts":
        counts()
    elif ARG[0] == "all":
        with Pool(int(ARG[1]) if len(ARG) > 1 else 4) as pool:
            for h in pool.starmap(M.run, B.CONDITIONS):
                print(h, flush=True)
    else:
        table()
