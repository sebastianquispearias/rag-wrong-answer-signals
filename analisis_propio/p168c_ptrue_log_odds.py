"""P(True) with the log-odds kept, for the stored answers of a reader (plan: ``p168_NOTA_2026-12-28.md``, amendment of 29 December).

``p168_reader_baselines.py`` stored only the probability in single precision, which is exactly 1 for 491 of the 3,000 answers of
the first condition and loses their order. This script repeats the stage ``ptrue`` and stores the two logits and their difference.

Usage: python p168c_ptrue_log_odds.py ptrue <collection> qwen7b|phi35
P168_LIMIT limits the questions (smoke test). Files go to ``<H>/p168/<collection>_<reader>_<stage>.jsonl``.

The prompts of ``sample`` are those of ``p98_rag_answers_bertl2.py`` with the re-ranker MiniLM-L6 and five passages. ``ptrue``
gives the reader the same passages and question with the stored answer and asks for one word, True or False.
"""
import json
import os
import sys
import time

STAGE, DATA, TAG = sys.argv[1:4]; sys.argv = [sys.argv[0], "generate", DATA]
import p98_rag_answers_bertl2 as m  # noqa: E402

READERS = {"qwen7b": "Qwen/Qwen2.5-7B-Instruct", "phi35": "microsoft/Phi-3.5-mini-instruct"}
m.READER = READERS[TAG]; m.W = m.H / "p98_minilm6" / DATA
K, SAMPLES, SEED = 5, 10, 168
OUT = m.H / "p168c" / f"{DATA}_{TAG}_{STAGE}.jsonl"
JUDGE = "You judge whether a proposed answer to a question is correct, using the passages provided. Reply with one word, True or False."


def ptrue_prompt(tok, q, T, answer):
    """The chat prompt that asks whether the stored answer is true."""
    user = m.base.prompt(q["question"], [T[d] for d in q["docs"][:K]]) + f"\n\nProposed answer: {answer}\nIs the proposed answer correct? Reply with one word, True or False."
    return tok.apply_chat_template([{"role": "system", "content": JUDGE}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


def main():
    Q, T = m.questions(), json.load(open(m.W / "texts.json")); A = m.read(m.W / f"answers_{TAG}.jsonl")
    Q = Q[:int(os.environ["P168_LIMIT"])] if os.environ.get("P168_LIMIT") else Q
    OUT.parent.mkdir(parents=True, exist_ok=True); done = {json.loads(l)["qid"] for l in open(OUT)} if OUT.exists() else set()
    jobs = [q for q in Q if q["qid"] not in done]; print(DATA, TAG, STAGE, len(jobs), "to do,", len(done), "done", flush=True)
    if jobs:
        tok, model, torch = m.load_reader(); torch.manual_seed(SEED); t0 = time.time()
        if STAGE == "ptrue":
            ids = {w: [tok.encode(v, add_special_tokens=False) for v in (w, " " + w, w.lower())] for w in ("True", "False")}
            ids = {w: sorted({v[0] for v in vs if len(v) == 1}) for w, vs in ids.items()}; assert all(ids.values()), ids
        with open(OUT, "a") as f:
            for b in range(0, len(jobs), 4):
                batch = jobs[b:b + 4]
                if STAGE == "ptrue":
                    enc = tok([ptrue_prompt(tok, q, T, A[(q["qid"], K)]["answer"]) for q in batch], return_tensors="pt", padding=True).to("cuda")
                    with torch.no_grad():
                        logits = model(**enc).logits[:, -1].float()
                    for q, l in zip(batch, logits):
                        yes, no = float(l[ids["True"]].max()), float(l[ids["False"]].max())
                        f.write(json.dumps({"qid": q["qid"], "p_true": float(torch.sigmoid(torch.tensor(yes - no))), "log_odds": yes - no, "logit_true": yes, "logit_false": no, "in_words": int(l.argmax()) in ids["True"] + ids["False"]}) + "\n")
                else:
                    enc = tok([m.chat(tok, q, K, T) for q in batch], return_tensors="pt", padding=True).to("cuda")
                    with torch.no_grad():
                        gen = model.generate(**enc, max_new_tokens=32, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, num_return_sequences=SAMPLES, pad_token_id=tok.pad_token_id)
                    text = [tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for g in gen]
                    for i, q in enumerate(batch):
                        f.write(json.dumps({"qid": q["qid"], "samples": text[i * SAMPLES:(i + 1) * SAMPLES]}) + "\n")
                f.flush()
                if b % 400 == 0:
                    print(b, "of", len(jobs), f"{time.time() - t0:.0f} s", flush=True)
        print(f"TIME {STAGE} {DATA} {TAG}: {time.time() - t0:.1f} s for {len(jobs)} questions, {1000 * (time.time() - t0) / len(jobs):.1f} ms per question", flush=True)
    R = [json.loads(l) for l in open(OUT)]
    print(f"P168C_DONE {STAGE} {DATA} {TAG} {len(R)} questions" + (f"; next token among the words {sum(r['in_words'] for r in R) / len(R):.4f}; mean p_true {sum(r['p_true'] for r in R) / len(R):.4f}" if STAGE == "ptrue" else f"; example {R[0]['samples'][:3]}"), flush=True)


if __name__ == "__main__":
    main()
