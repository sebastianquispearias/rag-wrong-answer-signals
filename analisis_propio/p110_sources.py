"""Last-layer features and evidential scores of the eleven first passages of the collections of p110.

The stage of ``p105_last_layer_features.py`` and the stage of ``p106_evidential_reranker.py`` that treat the two
earlier question-answering collections are repeated here for the new ones, with the functions of those files
(imported, not modified).  After ``laplace``, ``p105b_laplace_posterior.py <re-ranker>`` writes the standard
deviations as it does for every stored features file.

Usage (B93 as in p99): python p110_sources.py laplace <minilm6|bgem3> [collection ...]
                       python p110_sources.py evid minilm6 [collection ...]
"""
import sys

import numpy as np
import pandas as pd

STAGE, TAG, NAMES = sys.argv[1], sys.argv[2], sys.argv[3:] or ["triviaqa", "popqa"]
sys.argv = sys.argv[:1]
import p99_public_rerankers_dropout as P99  # noqa: E402


def passages(name, folder):
    """Candidates and pairs of the passages stored for the stage ``rag`` of the re-ranker."""
    old = pd.read_csv(P99.OUT / folder / f"{name}_candidates.csv", dtype={"query_id": str, "doc_name": str})
    return old, P99.load_pool(name, set(zip(old["query_id"], old["doc_name"])))


def laplace():
    import p105_last_layer_features as L
    tok, model = P99.load_model(TAG); folder = L.OUT / TAG
    for name in NAMES:
        if (folder / f"rag_{name}_features.npy").exists():
            continue
        old, (cand, pairs) = passages(name, f"rag_{TAG}"); s, F = L.features(tok, model, pairs, P99.MODELS[TAG][2])
        diff = float(np.abs(s - cand.merge(old[["query_id", "doc_name", "ce_deterministic"]], on=["query_id", "doc_name"])["ce_deterministic"].to_numpy()).max())
        P99.say(f"GATE {TAG} rag {name}: largest absolute difference with the deterministic score of p99 {diff:.3g}"); L.save(folder, f"rag_{name}", cand, s, F)
    P99.say("FEATURES_DONE", TAG)


def evid():
    assert TAG == "minilm6", "the evidential head exists for MiniLM-L6 only"
    import p106_evidential_reranker as E
    tok, model = E.load(); out = P99.OUT / "rag_evid_minilm6"; out.mkdir(exist_ok=True)
    for name in NAMES:
        if (out / f"{name}_candidates.csv").exists():
            continue
        _, (cand, pairs) = passages(name, "rag_minilm6")
        E.table(cand, E.alphas(tok, model, pairs)).to_csv(out / f"{name}_candidates.csv", index=False); P99.say(f"wrote rag_evid_minilm6 {name}: {len(cand)} pairs")
    P99.say("SCORE_DONE")


if __name__ == "__main__":
    {"laplace": laplace, "evid": evid}[STAGE]()
