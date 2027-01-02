"""A pointwise re-ranker based on a large language model, scored under five wordings of the prompt (plan: ``p108_NOTA_2026-12-23.md``).

The score of a passage is the log-probability of "yes" minus that of "no" as the first token of the answer
to "does this passage answer the query?".  The five wordings give a mean and a standard deviation per
passage, written with the columns that the analyses of the other sources read.

Usage (B93 = directory with pools14): python p108_llm_reranker.py [collection ...]
"""
import sys
import time

import numpy as np
import torch

argv, sys.argv = sys.argv, sys.argv[:1]
import p99_public_rerankers_dropout as P99  # noqa: E402
sys.argv = argv
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

MODEL, CUT, BATCH = "Qwen/Qwen2.5-7B-Instruct", 1200, 32
OUT = P99.OUT / "llm_qwen7b"
DEFAULT = ("trecdl19", "trecdl20", "trec-covid", "webis-touche2020", "trec-news-all", "signal1m", "robust04-all", "dbpedia-entity", "miracl-en")
SYSTEM = "You judge whether a passage answers a search query. Reply with one word: yes or no."
WORDINGS = ("Query: {q}\nPassage: {p}\nDoes the passage answer the query?",
            "Passage: {p}\nQuery: {q}\nIs this passage relevant to the query?",
            "Search query: {q}\nDocument: {p}\nWould this document satisfy someone who issued the query?",
            "Question: {q}\nText: {p}\nDoes the text contain the information the question asks for?",
            "Here is a passage.\n{p}\nHere is a query.\n{q}\nIs the passage a good result for the query?")


@torch.no_grad()
def scores(tok, model, pairs, wording, yes, no):
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1])); out = np.zeros(len(pairs), "float32")
    for i in range(0, len(order), BATCH):
        idx = order[i:i + BATCH]
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": wording.format(q=pairs[j][0], p=pairs[j][1][:CUT])}],
                                           tokenize=False, add_generation_prompt=True) for j in idx]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda"); logit = model(**enc).logits[:, -1].float()
        out[idx] = (torch.logsumexp(logit[:, yes], 1) - torch.logsumexp(logit[:, no], 1)).cpu().numpy()
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or DEFAULT
    tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"; tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).cuda().eval(); OUT.mkdir(parents=True, exist_ok=True)
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]; no = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]
    P99.say("tokens of yes", yes, "and of no", no)
    for name in names:
        if (OUT / f"{name}_candidates.csv").exists():
            continue
        cand, pairs = P99.load_pool(name); t0 = time.time(); S = np.stack([scores(tok, model, pairs, w, yes, no) for w in WORDINGS])
        for k in range(len(WORDINGS)):
            cand[f"wording{k}"] = S[k]
        cand["ce_deterministic"] = S[0]; cand["ce_mu"] = S.mean(0); cand["ce_sigma"] = S.std(0, ddof=1); cand.to_csv(OUT / f"{name}_candidates.csv", index=False)
        P99.say(f"wrote llm_qwen7b {name}: {len(cand)} pairs, {time.time() - t0:.0f} s, {1e3 * (time.time() - t0) / (len(cand) * len(WORDINGS)):.1f} ms per pair and wording; median sigma {float(np.median(cand['ce_sigma'])):.3f}")
    P99.say("LLM_DONE")
