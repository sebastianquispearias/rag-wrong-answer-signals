"""
Confidence stage of p145 with smaller batches, for a reader that does not fit in the memory of the card with the batches of p98.

The confidence stage of p98 takes eight answers per batch with five passages and two with ten. With Gemma-4 12B the batch of
eight does not fit in the 48 GB of the card. This script calls the same scoring function on the same prompts and answers, in
batches of a single number of passages whose sizes come from ``P145D_BATCH_5`` (default 2) and ``P145D_BATCH_10`` (default 1).
The rows it appends have the same fields, and the closing line is the one of the stage it completes.

Usage: python p145d_confidence_small_batches.py confidence <collection> minilm6|bgem3 gemma2|gemma4
"""
import json
import os
import sys

import numpy as np

import p145_gemma_readers as g

m = g.m
SMALL, LARGE = int(os.environ.get("P145D_BATCH_5", 2)), int(os.environ.get("P145D_BATCH_10", 1))


def confidence():
    """Scores the stored answers that have no row yet, in batches of a single number of passages."""
    argv, sys.argv = sys.argv, [sys.argv[0], "report"]
    from p89_reader_confidence import score_batch
    sys.argv = argv
    Q, T, A, done = m.questions(), json.load(open(m.W / "texts.json")), m.read(m.ANSWERS), m.read(m.SCORES)
    jobs = [(q, k) for k in m.DEPTHS for q in Q if (q["qid"], k) not in done]
    print(m.DATA, len(jobs), "answers to score,", len(done), "done", flush=True)
    if jobs:
        tok, model, _ = m.load_reader()
        with open(m.SCORES, "a") as f:
            for k in m.DEPTHS:
                part, size = [j for j in jobs if j[1] == k], SMALL if k <= 5 else LARGE
                for b in range(0, len(part), size):
                    batch = part[b:b + size]
                    rows = score_batch(model, tok, [m.chat(tok, q, d, T) for q, d in batch], [A[(q["qid"], d)]["answer"] for q, d in batch])
                    for (q, d), r in zip(batch, rows):
                        f.write(json.dumps({"qid": q["qid"], "k": d, **r}) + "\n")
                    f.flush()
                    if b % 400 == 0:
                        print(k, "passages:", b, "of", len(part), flush=True)
    S = m.read(m.SCORES); ok = [r["greedy"] for r in S.values() if r["n"]]
    print(f"SCORING_DONE {m.DATA} {len(S)} answers, {sum(not r['n'] for r in S.values())} empty, every token the most probable one in {np.mean(ok):.4f}", flush=True)


if __name__ == "__main__":
    confidence()
