"""Readers of the Gemma family for the experiment of wrong answers (plan: ``p145_NOTA_2026-12-26.md``).

The functions of ``p98_rag_answers_bertl2.py`` are called on the plans of the public re-rankers, as ``p113_more_readers.py``
does.  One thing differs: the chat template of Gemma has no system role, so the system message is placed at the start
of the user turn.  With P145_SMOKE=1 the files carry the suffix ``_smoke`` (use it with P98_LIMIT).

Usage: python p145_gemma_readers.py generate|confidence <collection> minilm6|bgem3 gemma2|gemma4
"""
import os
import sys

STAGE, DATA, RR, TAG = sys.argv[1:5]; sys.argv = [sys.argv[0], STAGE, DATA]
import p98_rag_answers_bertl2 as m  # noqa: E402

READERS = {"gemma2": "google/gemma-2-9b-it", "gemma4": "google/gemma-4-12B-it"}
m.READER = READERS[TAG]; m.W = m.H / f"p98_{RR}" / DATA
SUFFIX = "_smoke" if os.environ.get("P145_SMOKE") else ""
m.ANSWERS, m.SCORES = m.W / f"answers_{TAG}{SUFFIX}.jsonl", m.W / f"confidence_{TAG}{SUFFIX}.jsonl"


def chat(tok, q, k, T):
    """The prompt of ``p98.chat`` with the system message at the start of the user turn; the tokenizer adds the first token itself."""
    if DATA == "nq":
        user = m.base.prompt(q["question"], [{"title": "", "text": T[d]} for d in q["docs"][:k]]).replace("] : ", "] ")
    else:
        user = m.base.prompt(q["question"], [T[d] for d in q["docs"][:k]])
    text = tok.apply_chat_template([{"role": "user", "content": m.base.SYSTEM + "\n\n" + user}], tokenize=False, add_generation_prompt=True)
    return text[len(tok.bos_token):] if tok.bos_token and text.startswith(tok.bos_token) else text


m.chat = chat

if __name__ == "__main__":
    {"generate": m.generate, "confidence": m.confidence}[STAGE]()
