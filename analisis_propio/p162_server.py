"""Generation of the intervention of ``p162_NOTA_2026-12-27.md``: the same question with three lists of passages.

Runs on the server.  Prompt, reader and settings are those of ``p98_rag_answers_bertl2.py``; the signals are read
from the generation as in ``p164_native_logits.py``.  One line per question and variant.

Usage: python p162_server.py <popqa|triviaqa>   (environment: P98_DIR=p98_minilm6)
"""
import json
import sys

import numpy as np

DATA = sys.argv[1]; sys.argv = [sys.argv[0], "generate", DATA]
import p98_rag_answers_bertl2 as R  # noqa: E402

K, SIZE, VARIANTS = 5, 8, ("original", "without_evidence", "control")
JOBS, OUT = R.H / "p162" / f"jobs_{DATA}.json", R.H / "p162" / f"answers_{DATA}.jsonl"

if __name__ == "__main__":
    T = json.load(open(R.W / "texts.json")); stored = R.read(R.ANSWERS); done = {(r["qid"], r["variant"]) for r in map(json.loads, open(OUT))} if OUT.exists() else set()
    jobs = [(q, v) for q in json.load(open(JOBS)) for v in VARIANTS if (q["qid"], v) not in done]; print(f"{DATA}: {len(jobs)} generations to do, {len(done)} done", flush=True)
    if jobs:
        tok, model, torch = R.load_reader(); special = set(tok.all_special_ids)
        with open(OUT, "a") as f:
            for b in range(0, len(jobs), SIZE):
                batch = jobs[b:b + SIZE]; enc = tok([R.chat(tok, {**q, "docs": q[v]}, K, T) for q, v in batch], return_tensors="pt", padding=True).to("cuda")
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id, output_logits=True, return_dict_in_generate=True)
                n_in = enc["input_ids"].shape[1]
                for i, (q, v) in enumerate(batch):
                    ids = g.sequences[i, n_in:]; keep = [t for t in range(len(ids)) if ids[t].item() not in special]
                    row = {"qid": q["qid"], "variant": v, "answer": tok.decode(ids, skip_special_tokens=True).strip(), "n": len(keep)}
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
    rows = [json.loads(line) for line in open(OUT)]; orig = [r for r in rows if r["variant"] == "original"]; same = np.mean([r["answer"] == stored[(r["qid"], K)]["answer"] for r in orig])
    print(f"INTERVENTION_DONE {DATA}: {len(rows)} answers; the original prompt gives the stored answer in {same:.4f}", flush=True)
