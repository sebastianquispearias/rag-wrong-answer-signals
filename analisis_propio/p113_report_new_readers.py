"""Reports and features of ``p98c`` for the readers of ``p113`` (plan: ``p113_NOTA_2026-12-24.md``).

``p98b`` only knows the two first readers by name, so it is imported with one of them and its two module
variables that name the reader are then pointed to the new one; nothing else changes.  The files of the
readers run with the message without answer types are read through links without the underscore
(``answers_qwen14bmb.jsonl`` for ``answers_qwen14b_mb.jsonl``), because the stored names are cut at "_".

Usage: python p113_report_new_readers.py report|features|yesno <qwen14bmb|phi4|qwen7bmb> <collection> <depth>
"""
import json
import os
import sys

STAGE, TAG, DATA, K = sys.argv[1:5]
NAMES = {"qwen14bmb": "Qwen2.5-14B-Instruct (message without answer types)", "phi4": "phi-4", "qwen7bmb": "Qwen2.5-7B-Instruct (message without answer types)"}
os.environ["P98_RR"] = "minilm6"; os.environ["P98_READER"] = "qwen7b"; sys.argv = ["p98c_report_more_sources.py", DATA, K]
import p98b_report_wrong_answers_corrected as M  # noqa: E402

M.READER, M.READER_NAME = TAG, NAMES[TAG]


def yesno():
    P = json.load(open(M.W / "plan.json"))["queries"]; out = []
    for tag in ("qwen7b", "phi35", TAG):
        A = {(r["qid"], r["k"]): r["answer"] for r in map(json.loads, open(M.W / f"answers_{tag}.jsonl"))}
        a = [A[(q["qid"], int(K))] for q in P if (q["qid"], int(K)) in A]
        out.append(f"{tag} {sum(x.strip().lower().strip('.') in ('yes', 'no') for x in a)} of {len(a)}, mean length {sum(len(x.split()) for x in a) / len(a):.1f} words")
    print(f"{DATA} k{K}: answers that are exactly yes or no, and length: " + " | ".join(out))


if __name__ == "__main__":
    if STAGE == "report":
        import p98c_report_more_sources as C
        C.report()
    elif STAGE == "features":
        import p114_features as F
        F.extract(DATA, int(K))
    else:
        yesno()
