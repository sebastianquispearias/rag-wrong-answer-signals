"""BM25 pools of new questions of TriviaQA and PopQA for the confirmation of ``p143_NOTA_2026-12-26.md``.

The search, the labels and the files are those of ``p110_pools.py``, imported and not modified.  The only
difference is the set of questions: the 3,000 of each collection drawn by ``p110`` are removed before 3,000 others
are drawn with another seed.  The collections are written as ``triviaqa2`` and ``popqa2``.

Usage (Pyserini environment): python p143_pools.py <directory with the pools of p110, where the new ones are written>
"""
import json
import sys
from pathlib import Path

import p110_pools as B

SEED = 143
OUT = Path(sys.argv[1])

if __name__ == "__main__":
    B.SEED = SEED
    for name, loader in (("triviaqa", B.trivia), ("popqa", B.popqa)):
        new = OUT / f"{name}2"
        if (new / "meta.json").exists():
            print("already built:", new.name, flush=True); continue
        used = set(json.load(open(OUT / name / "qid_map.json")).values()); everything = loader(); left = {q: v for q, v in everything.items() if q not in used}
        assert len(used) == 3000 and len(left) == len(everything) - 3000, "the questions of p110 must all be found and removed"
        setattr(B, "trivia" if name == "triviaqa" else "popqa", lambda left=left: left); B.build(name, new)
        meta = json.load(open(new / "meta.json")); again = set(json.load(open(new / "qid_map.json")).values())
        assert not (again & used), "a question of p110 was drawn again"
        meta.update({"collection": new.name, "questions_total": len(everything), "questions_of_p110_removed": len(used), "seed": SEED}); json.dump(meta, open(new / "meta.json", "w"), indent=1)
        print(json.dumps(meta), flush=True)
    print("POOLS_DONE", flush=True)
