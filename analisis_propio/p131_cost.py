"""Cost of every signal on one card under common conditions (plan: ``p131_NOTA_2026-12-25.md``).

Re-ranker blocks reuse the tokenization, batch sizes and half precision of ``p99_public_rerankers_dropout.py``;
reader blocks reuse the prompt and the generation call of ``p98_rag_answers_bertl2.py`` and the scoring pass of
``p89_reader_confidence.py``.  Every block is guarded: a failure is written and the script goes on.

Usage: python p131_cost.py [output json]
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "replica_cohen" / "p131" / "cost.json"
sys.argv = [sys.argv[0], "generate", "triviaqa"]
import p98_rag_answers_bertl2 as R  # noqa: E402
import p99_public_rerankers_dropout as P99  # noqa: E402

N, REPS, DATA = int(os.environ.get("P131_N", "200")), int(os.environ.get("P131_REPS", "5")), "triviaqa"
H = R.H; RES = {"blocks": {}, "other_memory_gb": [], "errors": {}}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
"""The measurement needs the card; without one the script only serves to check that its code runs (with P131_SMOKE)."""


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def say(*a):
    print(time.strftime("%d %H:%M:%S"), *a, flush=True)


def alone(tag):
    """Waits while another process holds more than 1 GB of the card, and records what was seen."""
    if DEV != "cuda":
        return
    while True:
        free, total = torch.cuda.mem_get_info(); other = (total - free - torch.cuda.memory_reserved()) / 2 ** 30
        RES["other_memory_gb"].append((tag, round(other, 2)))
        if other < 1.0 or os.environ.get("P131_SMOKE"):                     # the smoke test runs next to other jobs and its times are not used
            return
        say(f"{tag}: {other:.1f} GB taken by other processes, waiting"); time.sleep(120)


def timed(name, fn, per, reps=REPS):
    """Runs ``fn`` once to warm up and ``reps`` times on the clock; stores seconds per question."""
    alone(name); fn(); ts = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter(); fn(); sync(); ts.append((time.perf_counter() - t0) / per)
    RES["blocks"][name] = {"seconds_per_question": float(np.mean(ts)), "min": float(min(ts)), "max": float(max(ts)), "repetitions": reps}
    say(f"{name}: {np.mean(ts) * 1e3:.2f} ms per question (min {min(ts) * 1e3:.2f}, max {max(ts) * 1e3:.2f})"); save()


def save():
    OUT.parent.mkdir(parents=True, exist_ok=True); json.dump(RES, open(OUT, "w"), indent=1)


def batches(tok, pairs, bs):
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1])); t0 = time.perf_counter()
    B = [tok([pairs[j][0] for j in order[i:i + bs]], [pairs[j][1] for j in order[i:i + bs]], padding=True, truncation=True, max_length=P99.MAXLEN, return_tensors="pt") for i in range(0, len(order), bs)]
    return [b.to("cuda") for b in B], time.perf_counter() - t0


@torch.no_grad()
def forward(model, B, passes, train):
    model.train() if train else model.eval()
    for b in B:
        with torch.autocast("cuda", dtype=torch.float16):
            for _ in range(passes):
                model(**b).logits.float().cpu()
    model.eval()


def reranker(tag):
    import pandas as pd
    import p105_last_layer_features as L
    t0 = time.perf_counter(); tok, model = P99.load_model(tag); sync(); RES["blocks"][f"{tag}: load"] = {"seconds": time.perf_counter() - t0}
    plan = json.load(open(H / f"p98_{tag}" / DATA / "plan.json"))["queries"][:N]; qids = [q["qid"] for q in plan]; bs = P99.MODELS[tag][2]
    first = {(q["qid"], d) for q in plan for d in q["docs"]}
    stored = pd.read_csv(H / "ood2" / f"out_{tag}" / f"{DATA}_s1_candidates.csv", dtype={"query_id": str, "doc_name": str})
    top = stored[stored.query_id.isin(qids)].sort_values(["query_id", "ce_deterministic", "cand_rank_bm25"], ascending=[True, False, True], kind="stable").groupby("query_id", sort=False).head(P99.KEEP)
    _, pairs200 = P99.load_pool(DATA, set(zip(stored[stored.query_id.isin(qids)].query_id, stored[stored.query_id.isin(qids)].doc_name)))
    _, pairs11 = P99.load_pool(DATA, set(zip(top.query_id, top.doc_name)) | first)
    say(f"{tag}: {len(pairs200)} pairs of the 200 candidates, {len(pairs11)} pairs of the first passages, {N} questions")
    B200, t200 = batches(tok, pairs200, bs); B11, t11 = batches(tok, pairs11, bs)
    RES["blocks"][f"{tag}: tokenization of the 200 candidates"] = {"seconds_per_question": t200 / N}; RES["blocks"][f"{tag}: tokenization of the first passages"] = {"seconds_per_question": t11 / N}
    timed(f"{tag}: deterministic score of the 200 candidates", lambda: forward(model, B200, 1, False), N)
    timed(f"{tag}: deterministic score of the first passages", lambda: forward(model, B11, 1, False), N)
    for passes in (10, 30, 150):
        timed(f"{tag}: dropout, {passes} passes on the first passages", lambda: forward(model, B11, passes, True), N, reps=REPS if passes < 150 else 3)
    feats = {}

    def laplace():
        s, Fm = L.features(tok, model, pairs11, bs); X = np.column_stack([Fm.astype("float64"), np.ones(len(Fm))]); feats["F"] = X.shape
        np.einsum("ij,jk,ik->i", X, np.eye(X.shape[1]), X)
    timed(f"{tag}: last-layer Laplace on the first passages (with tokenization)", laplace, N)
    RES["blocks"][f"{tag}: last-layer Laplace on the first passages (with tokenization)"]["features"] = list(feats.get("F", ()))
    del model; torch.cuda.empty_cache()


def reader(tag, name):
    argv, sys.argv = sys.argv, [sys.argv[0], "report"]
    from p89_reader_confidence import score_batch
    sys.argv = argv
    R.READER = os.environ.get("P131_READER_OVERRIDE", name); R.W = H / "p98_minilm6" / DATA; t0 = time.perf_counter()
    if DEV == "cuda":
        tok, model, _ = R.load_reader()
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(R.READER); tok.padding_side = "left"; tok.pad_token = tok.pad_token or tok.eos_token; model = AutoModelForCausalLM.from_pretrained(R.READER).eval()
    sync()
    RES["blocks"][f"{tag}: load"] = {"seconds": time.perf_counter() - t0}; Q = R.questions()[:N]; T = json.load(open(R.W / "texts.json"))
    for k in (5, 10):
        size = 8 if k <= 5 else 4; prompts = [R.chat(tok, q, k, T) for q in Q]; answers, conf2, conf1 = {}, {}, {}

        def generate(logits=False):
            for b in range(0, len(Q), size):
                enc = tok(prompts[b:b + size], return_tensors="pt", padding=True).to(DEV)
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id, output_logits=logits, return_dict_in_generate=logits)
                seq = g.sequences if logits else g; n_in = enc["input_ids"].shape[1]
                for i in range(len(seq)):
                    ids = seq[i, n_in:]; answers[b + i] = tok.decode(ids, skip_special_tokens=True).strip()
                    if logits:
                        keep = [t for t in range(len(ids)) if ids[t].item() not in tok.all_special_ids]
                        lp = [torch.log_softmax(g.logits[t][i].float(), -1)[ids[t]].item() for t in keep]; conf1[b + i] = float(np.mean(lp)) if lp else float("nan")
        timed(f"{tag}: generation, {k} passages", generate, N, reps=3)
        size2 = 8 if k <= 5 else 2

        def second():
            for b in range(0, len(Q), size2):
                for i, r in enumerate(score_batch(model, tok, prompts[b:b + size2], [answers[j] for j in range(b, min(b + size2, len(Q)))])):
                    conf2[b + i] = r.get("lp_mean", float("nan"))
        timed(f"{tag}: confidence by a second pass, {k} passages", second, N, reps=3)
        timed(f"{tag}: generation that returns the logits, {k} passages", lambda: generate(True), N, reps=3)
        a = np.array([conf1.get(i, np.nan) for i in range(len(Q))]); b2 = np.array([conf2.get(i, np.nan) for i in range(len(Q))]); ok = np.isfinite(a) & np.isfinite(b2)
        RES["blocks"][f"{tag}: agreement of the two confidences, {k} passages"] = {"answers": int(ok.sum()), "correlation": float(np.corrcoef(a[ok], b2[ok])[0, 1]) if ok.sum() > 2 else None,
                                                                                   "mean_absolute_difference": float(np.mean(np.abs(a[ok] - b2[ok]))) if ok.any() else None, "share_within_0.01": float(np.mean(np.abs(a[ok] - b2[ok]) < 0.01)) if ok.any() else None}
        say(f"{tag} k{k}: agreement", RES["blocks"][f"{tag}: agreement of the two confidences, {k} passages"]); save()
    del model; torch.cuda.empty_cache()


def main():
    RES["device"] = torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu (code check only)"; RES["questions"] = N
    say(f"cost on {RES['device']}; {N} questions of {DATA}; {REPS} repetitions")
    jobs = [("minilm6", lambda: reranker("minilm6")), ("bgem3", lambda: reranker("bgem3")), ("qwen7b", lambda: reader("qwen7b", "Qwen/Qwen2.5-7B-Instruct")), ("phi35", lambda: reader("phi35", "microsoft/Phi-3.5-mini-instruct"))]
    only = os.environ.get("P131_ONLY", "").split(",") if os.environ.get("P131_ONLY") else None
    for name, job in jobs:
        if only and name not in only:
            continue
        try:
            job()
        except Exception:
            RES["errors"][name] = traceback.format_exc()[-1500:]; say(f"{name} FAILED: {RES['errors'][name][-300:]}")
        save()
    B = RES["blocks"]; g = lambda n: B.get(n, {}).get("seconds_per_question")
    for rr in ("minilm6", "bgem3"):
        base = g(f"{rr}: deterministic score of the 200 candidates"); call = g("qwen7b: generation, 5 passages")
        for n in [f"{rr}: dropout, {p} passes on the first passages" for p in (10, 30, 150)] + [f"{rr}: last-layer Laplace on the first passages (with tokenization)"]:
            if g(n) and base:
                say(f"RATIO {n}: {g(n) / base:.2f} of the deterministic re-ranking of the 200 candidates" + (f"; {g(n) / call:.3f} of one call to the reader (Qwen2.5-7B, 5 passages)" if call else ""))
    for rd in ("qwen7b", "phi35"):
        for k in (5, 10):
            a, b = g(f"{rd}: confidence by a second pass, {k} passages"), g(f"{rd}: generation, {k} passages")
            if a and b:
                say(f"RATIO {rd} k{k}: the second pass costs {a / b:.3f} of the generation; generation with logits {g(f'{rd}: generation that returns the logits, {k} passages') / b:.3f} of plain generation")
    say("COST_DONE" if not RES["errors"] else f"COST_DONE_WITH_ERRORS {list(RES['errors'])}")


if __name__ == "__main__":
    main()
