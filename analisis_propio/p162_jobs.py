"""Questions and passage lists of the intervention of ``p162_NOTA_2026-12-27.md`` (laptop; the server only generates).

For PopQA and TriviaQA (MiniLM-L6, Qwen2.5-7B, 5 passages): the questions in which exactly one delivered passage
contains a reference answer, the judge accepts the stored answer, and one of the passages ranked 6 to 10 does not
contain an answer.  Writes ``~/replica_cohen/p162/jobs_<collection>.json`` with the three lists of passages.

Usage: python p162_jobs.py
"""
import csv
import json
import sys
from pathlib import Path

sys.argv = sys.argv[:1] + ["table"]
import p147_judge_label as J  # noqa: E402

H = Path.home() / "replica_cohen"; W = H / "p162"; RR, READER, K, MOST = "minilm6", "qwen7b", 5, 1000

if __name__ == "__main__":
    W.mkdir(exist_ok=True)
    for data in ("popqa", "triviaqa"):
        plan = {q["qid"]: q for q in json.load(open(H / f"p98_{RR}" / data / "plan.json"))["queries"]}
        has = {(r["query_id"], r["doc_name"]): int(r["rel"]) > 0 for r in csv.DictReader(open(H / "b93" / "pools14" / data / "qrels.csv"))}
        z = J.load(RR, READER, data, K); right = {str(q) for q, wrong in zip(z["qid"], z["y"]) if not wrong}; jobs, n = [], {"one evidence": 0, "and right": 0, "and replacement": 0}
        for qid in sorted(plan, key=int):
            q = plan[qid]; five, rest = q["docs"][:K], q["docs"][K:]; ev = [d for d in five if has[(qid, d)]]
            if len(ev) != 1:
                continue
            n["one evidence"] += 1
            if qid not in right:
                continue
            n["and right"] += 1; spare = [d for d in rest if not has[(qid, d)]]
            if not spare:
                continue
            n["and replacement"] += 1; other = [d for d in five if d != ev[0]][-1]
            jobs.append({"qid": qid, "question": q["question"], "gold": q["gold"], "original": five, "evidence_position": five.index(ev[0]) + 1,
                         "without_evidence": [spare[0] if d == ev[0] else d for d in five], "control": [spare[0] if d == other else d for d in five]})
        jobs = jobs[:MOST]; json.dump(jobs, open(W / f"jobs_{data}.json", "w"))
        print(f"{data}: {len(plan)} questions; exactly one delivered passage with an answer {n['one evidence']}; and the judge accepts the answer {n['and right']}; and a replacement exists {n['and replacement']}; kept {len(jobs)}")
