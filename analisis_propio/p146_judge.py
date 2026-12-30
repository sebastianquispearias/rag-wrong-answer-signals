"""A judge model labels answers as correct or not (plan: ``p146_NOTA_2026-12-26.md``).

Reads a JSON list of items with ``id``, ``question``, ``gold`` (list of reference answers) and ``answer``; writes one
line per item with the verdict, the difference of the two logits and the most probable next token.  The model is
loaded at 4 bits.  The prompt and the examples are fixed by the note and are not answers of the sample of ``p136``.

Usage: python p146_judge.py <items.json> <output.jsonl>
"""
import json
import os
import sys
from pathlib import Path

JUDGE = os.environ.get("P146_JUDGE", "google/gemma-3-27b-it")   # the note names the copy that was loaded
RULES = """You grade the answer of a question-answering system. You are given a question, the reference answers (separated by " | "; any one of them is acceptable) and the answer of the system. Decide whether the answer of the system is correct.

Rules:
1. Correct if it states the same fact as one of the references: other words, another format, or a fuller or shorter form of the same name.
2. Correct if it is more specific than a reference and includes it, or less specific but still a true answer to what the question asks.
3. Incorrect if it states a different fact, if it does not answer what the question asks, if it gives several options and one contradicts the references, or if it declines to answer.
4. Added detail does not make an answer incorrect unless it contradicts the references.

Examples:
Question: Who wrote the novel Dracula?
References: Bram Stoker | Abraham Stoker
Answer: The Irish author Bram Stoker
Correct: yes

Question: In which year did the Berlin Wall fall?
References: 1989
Answer: 1991
Correct: no

Question: What is the capital of Australia?
References: Canberra
Answer: The passages do not say what the capital of Australia is.
Correct: no

Question: What kind of animal is a kestrel?
References: bird
Answer: A small falcon
Correct: yes

Question: Which river flows through the city where Mozart was born?
References: Salzach
Answer: Salzburg
Correct: no

Now grade this one. Reply with one word, yes or no.
"""


def prompt(x):
    return RULES + f"\nQuestion: {x['question']}\nReferences: {' | '.join(x['gold'])}\nAnswer: {x['answer']}\nCorrect:"


def main(source, target):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    items = json.load(open(source)); done = {json.loads(l)["id"] for l in open(target)} if Path(target).exists() else set()
    items = [x for x in items if x["id"] not in done]; print(len(items), "to judge,", len(done), "done", flush=True)
    tok = AutoTokenizer.from_pretrained(JUDGE); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(JUDGE, device_map={"": 0}, dtype=torch.bfloat16,
                                                 quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    ids = {w: tok.encode(w, add_special_tokens=False) for w in ("yes", "Yes", "no", "No")}
    assert all(len(v) == 1 for v in ids.values()), ids
    yes, no = [ids["yes"][0], ids["Yes"][0]], [ids["no"][0], ids["No"][0]]
    items.sort(key=lambda x: len(prompt(x)))
    with open(target, "a") as f:
        size = int(os.environ.get("P146_BATCH", 16))                # smaller batches for the longest prompts when the card is shared
        for b in range(0, len(items), size):
            batch = items[b:b + size]
            text = [tok.apply_chat_template([{"role": "user", "content": prompt(x)}], tokenize=False, add_generation_prompt=True) for x in batch]
            enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                logits = model(**enc).logits[:, -1].float()
            for x, l in zip(batch, logits):
                d = float(l[yes].max() - l[no].max())
                f.write(json.dumps({"id": x["id"], "correct": d > 0, "margin": round(d, 4), "top": tok.decode(int(l.argmax())), "in_words": int(l.argmax()) in yes + no}) + "\n")
            f.flush()
            if b % 1600 == 0:
                print(b, "of", len(items), flush=True)
    R = [json.loads(l) for l in open(target)]
    print(f"JUDGE_DONE {len(R)} answers; correct {sum(r['correct'] for r in R) / len(R):.4f}; next token among the four words {sum(r['in_words'] for r in R) / len(R):.4f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
