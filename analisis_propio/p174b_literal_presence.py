"""The diagnostics of ``p174`` with the literal presence of a reference string in the five delivered passages.

Usage: python p174b_literal_presence.py

``p174`` read ``answer_in_delivered`` from the matrices of ``p114``. An independent review found that for Natural Questions and
HotpotQA that flag is a relevance judgement of BEIR and not the presence of a reference string. This script searches the
reference strings in the texts of the five delivered passages of every question, with the normalization and the whole-word
rule of ``p110_pools.py``, and repeats the diagnostics with that flag. For TriviaQA and PopQA it must reproduce the stored
flag in every question (gate). Label: exact match, as stored by ``p114``. Descriptive, post hoc; it fits nothing.
"""
import json
import pathlib
import re
import string

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


H = pathlib.Path.home() / "replica_cohen"


def norm(s):
    """The normalization of ``p110_pools.norm``: lower case, no punctuation, no articles, single spaces."""
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def present(gold, texts):
    """True when a reference string occurs as whole words in one of the passages."""
    body = [" " + norm(t) + " " for t in texts]
    return any(g and any(" " + g + " " in b for b in body) for g in (norm(x) for x in gold))


for rr in ("minilm6", "bgem3"):
    for data in ("nq", "hotpotqa", "triviaqa", "popqa"):
        z = np.load(H / "p114" / f"{rr}_qwen7b_{data}_k5.npz", allow_pickle=True); y = z["y"].astype(bool); stored = z["answer_in_delivered"].astype(bool)
        W = H / f"p98_{rr}" / data; Q = {str(q["qid"]): q for q in json.load(open(W / "plan.json"))["queries"]}; T = json.load(open(W / "texts.json"))
        text = lambda d: T[d] if isinstance(T[d], str) else T[d]["title"] + " " + T[d]["text"]
        inside = np.array([present(Q[str(q)]["gold"], [text(d) for d in Q[str(q)]["docs"][:5]]) for q in z["qid"]])
        if data in ("triviaqa", "popqa"):
            assert (inside == stored).all(), f"gate failed for {rr} {data}: {int((inside != stored).sum())} questions differ"
        sigma, mu, first = z["public/sigma"][:, 1], z["public/mu"][:, 1], z["score"][:, 0]
        auc = lambda label, s: roc_auc_score(label, s)
        print(f"{rr:8s} {data:9s} questions {len(y)}, wrong {int(y.sum())}; stored flag differs in {int((inside != stored).sum())}; of the wrong answers, with a reference string in the delivered passages {np.mean(inside[y]):.4f}; "
              f"AUROC of the dispersion for a wrong answer inside those with the string {auc(y[inside], sigma[inside]):.4f}; "
              f"AUROC for 'no string delivered': dispersion {auc(~inside, sigma):.4f}, first score (low) {auc(~inside, -first):.4f}; rank correlation of mean score and dispersion {spearmanr(mu, sigma).statistic:+.4f}")
print("GATE PASSED: the stored flag of TriviaQA and PopQA is reproduced in every question")
