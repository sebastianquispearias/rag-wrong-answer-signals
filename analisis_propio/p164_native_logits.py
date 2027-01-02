"""The five reader signals read from the logits of the generation itself (plan: ``p164_NOTA_2026-12-27.md``).

Runs on the server.  The prompt, the reader and the generation settings are those of
``p98_rag_answers_bertl2.py``; the only difference is that the generation returns its logits.  One line per
question is written with the regenerated answer and the five signals of ``p89.score_batch`` computed from them, over the generated
tokens that are not special and, with the suffix ``_text``, over those that decode to some text.

Usage: python p164_native_logits.py <phi35|qwen7b>   (environment: P98_DIR=p98_minilm6, optional P98_LIMIT)
"""
import json
import sys

import numpy as np

TAG = sys.argv[1]; sys.argv = [sys.argv[0], "generate", "popqa"]
import p98_rag_answers_bertl2 as R  # noqa: E402

READERS = {"phi35": "microsoft/Phi-3.5-mini-instruct", "qwen7b": "Qwen/Qwen2.5-7B-Instruct"}
K, SIZE = 5, 8
OUT = R.W / f"confidence_native_{TAG}.jsonl"

if __name__ == "__main__":
    R.READER = READERS[TAG]; Q = R.questions(); T = json.load(open(R.W / "texts.json")); stored = R.read(R.W / f"answers_{TAG}.jsonl")
    done = {json.loads(line)["qid"] for line in open(OUT)} if OUT.exists() else set(); jobs = [q for q in Q if q["qid"] not in done]
    print(f"popqa {TAG}: {len(jobs)} generations to do, {len(done)} done", flush=True)
    if jobs:
        tok, model, torch = R.load_reader(); special = set(tok.all_special_ids)
        with open(OUT, "a") as f:
            for b in range(0, len(jobs), SIZE):
                batch = jobs[b:b + SIZE]; enc = tok([R.chat(tok, q, K, T) for q in batch], return_tensors="pt", padding=True).to("cuda")
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id, output_logits=True, return_dict_in_generate=True)
                n_in = enc["input_ids"].shape[1]
                for i, q in enumerate(batch):
                    ids = g.sequences[i, n_in:]; keep = [t for t in range(len(ids)) if ids[t].item() not in special]
                    row = {"qid": q["qid"], "k": K, "answer": tok.decode(ids, skip_special_tokens=True).strip(), "n": len(keep)}
                    text = [t for t in keep if tok.decode(ids[t:t + 1], skip_special_tokens=True) != ""]; row["n_text"] = len(text)
                    for suffix, sel in (("", keep), ("_text", text)):
                        if sel:
                            logp = [torch.log_softmax(g.logits[t][i].float(), -1) for t in sel]; lp = [logp[j][ids[t]].item() for j, t in enumerate(sel)]; first = logp[0]; top = first.topk(2).values.exp()
                            row.update({"lp_mean" + suffix: float(np.mean(lp)), "lp_min" + suffix: float(np.min(lp)), "p_first" + suffix: float(np.exp(lp[0])),
                                        "neg_entropy_first" + suffix: float((first.exp() * first).sum()), "margin_first" + suffix: float(top[0] - top[1])})
                    f.write(json.dumps(row) + "\n")
                f.flush()
                if b % 800 < SIZE:
                    print(b, "of", len(jobs), flush=True)
    rows = [json.loads(line) for line in open(OUT)]; same = np.mean([r["answer"] == stored[(r["qid"], K)]["answer"] for r in rows])
    print(f"NATIVE_DONE popqa {TAG}: {len(rows)} answers; identical to the stored answer in {same:.4f}; without tokens {sum(r['n'] == 0 for r in rows)}", flush=True)
