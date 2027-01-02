"""A second reader, Phi-3.5-mini, for the experiment of wrong answers (plan: ``p104_NOTA_2026-12-23.md``).

The functions of ``p98_rag_answers_bertl2.py`` are called without modification on the plans of ``p98``
(BERT-L2) and ``p101`` (MiniLM-L6 and bge-reranker-v2-m3); this script changes the reader, the depth and
the names of the two output files.

Usage: python p104_second_reader.py generate|confidence hotpotqa|nq bertl2|minilm6|bgem3 <depth>
"""
import sys

STAGE, DATA, RR, DEPTH = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); sys.argv = [sys.argv[0], STAGE, DATA]
import p98_rag_answers_bertl2 as m  # noqa: E402

m.READER = "microsoft/Phi-3.5-mini-instruct"; m.DEPTHS = (DEPTH,)
m.W = m.H / ("p98" if RR == "bertl2" else f"p98_{RR}") / DATA
m.ANSWERS, m.SCORES = m.W / "answers_phi35.jsonl", m.W / "confidence_phi35.jsonl"

if __name__ == "__main__":
    {"generate": m.generate, "confidence": m.confidence}[STAGE]()
