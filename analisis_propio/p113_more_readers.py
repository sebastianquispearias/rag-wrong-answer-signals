"""Two larger readers for the experiment of wrong answers (plan: ``p113_NOTA_2026-12-24.md``).

The functions of ``p98_rag_answers_bertl2.py`` are called without modification on the plans of the public
re-rankers; this script changes the reader and the names of the two output files, as ``p104_second_reader.py``
does for Phi-3.5-mini.  With P113_SMOKE=1 the files carry the suffix ``_smoke`` (use it with P98_LIMIT).

A tag that ends in ``_mb`` uses the system message without the list of answer types (message B of ``p85``; amendment
of the note).

Usage: python p113_more_readers.py generate|confidence <collection> minilm6|bgem3 qwen14b|phi4|qwen7b[_mb]
"""
import os
import sys

STAGE, DATA, RR, TAG = sys.argv[1:5]; sys.argv = [sys.argv[0], STAGE, DATA]
import p98_rag_answers_bertl2 as m  # noqa: E402

READERS = {"qwen14b": "Qwen/Qwen2.5-14B-Instruct", "phi4": "microsoft/phi-4", "qwen7b": "Qwen/Qwen2.5-7B-Instruct"}
MESSAGE_B = "You answer questions using the passages provided. Reply with the short answer only. Do not explain."
assert TAG != "qwen7b", "the answers of Qwen2.5-7B with the original message are those of p101 and p110"
if TAG.endswith("_mb"):
    m.base.SYSTEM = MESSAGE_B
m.READER = READERS[TAG.removesuffix("_mb")]; m.W = m.H / f"p98_{RR}" / DATA
SUFFIX = "_smoke" if os.environ.get("P113_SMOKE") else ""
m.ANSWERS, m.SCORES = m.W / f"answers_{TAG}{SUFFIX}.jsonl", m.W / f"confidence_{TAG}{SUFFIX}.jsonl"

if __name__ == "__main__":
    {"generate": m.generate, "confidence": m.confidence}[STAGE]()
