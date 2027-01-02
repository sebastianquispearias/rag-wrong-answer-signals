"""The five BERT-L2 re-rankers of the ensemble on the delivered passages of the answer study (plan: ``p180_NOTA_2027-01-01.md``).

Usage (B93 = directory with pools14 and ckpt): python p180_ensemble_on_delivered_passages.py [collection ...]

For each collection and each re-ranker of the answer study, the eleven first passages of every question, read from
``rag_<re-ranker>/<collection>_candidates.csv``, receive the deterministic score of the five models of ``p93``. Output:
``rag_ens_l2_<re-ranker>/<collection>_candidates.csv`` with the five scores, their mean (``ce_mu``) and their standard
deviation (``ce_sigma``, one degree of freedom removed, as in ``p93``).
"""
import sys
import time

import numpy as np
import pandas as pd

NAMES = sys.argv[1:] or ["triviaqa2", "popqa2", "triviaqa", "popqa", "nq", "hotpotqa"]
sys.argv = sys.argv[:1]
import p99_public_rerankers_dropout as P99  # noqa: E402
sys.argv = sys.argv[:1] + ["import"]
import p93_sources_of_uncertainty as P93  # noqa: E402

SEEDS, RERANKERS = (1, 2, 3, 4, 5), ("minilm6", "bgem3")

if __name__ == "__main__":
    models = [P93.load_model("l2", "D", s, P93.B93 / "ckpt") for s in SEEDS]
    for name in NAMES:
        for rr in RERANKERS:
            old_file, new = P99.OUT / f"rag_{rr}" / f"{name}_candidates.csv", P99.OUT / f"rag_ens_l2_{rr}" / f"{name}_candidates.csv"
            if new.exists() or not old_file.exists():
                continue
            old = pd.read_csv(old_file, dtype={"query_id": str, "doc_name": str}); cand, pairs = P99.load_pool(name, set(zip(old["query_id"], old["doc_name"]))); t0 = time.time()
            M = np.stack([P93.R.score(m, pairs)[0] for m in models]); assert M.shape == (5, len(cand)) and len(cand) == len(old)
            c = cand.assign(ce_deterministic=M[0], ce_mu=M.mean(0), ce_sigma=M.std(0, ddof=1), **{f"ce_det_s{s}": m for s, m in zip(SEEDS, M)})
            new.parent.mkdir(exist_ok=True); c.to_csv(new, index=False); P99.say(f"wrote {new.parent.name} {name}: {len(c)} pairs, {time.time() - t0:.0f} s; median sigma {np.median(c.ce_sigma):.3f}")
    P99.say("P180_DONE")
