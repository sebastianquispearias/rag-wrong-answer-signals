"""A threshold on the confidence of the reader: short context first, more passages when unsure (implements p89_NOTA_2026-12-19.md).

No answer is generated.  The stored answers of p82 at every depth are scored with one forward pass each, and the
cascade is evaluated from the stored answers and those scores.

Stages:
  rates            without GPU: rescue and harm rates of each step and signals that need no new computation
  score            log-probabilities of the stored answers at depths 1, 2, 3 and 5; resumable
  report           the analysis of the plan

Usage: python p89_reader_confidence.py rates|score|report
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

STAGE = sys.argv[1]; HERE = Path(__file__).resolve().parent; os.environ["READER"] = "Qwen/Qwen2.5-7B-Instruct"; sys.argv = [sys.argv[0], "report", "bgem3"]
import p62_confirmation as m  # noqa: E402

base, CAP, BOOT, SPLIT = m.base, m.CAP, m.BOOT, 3000; DEPTHS = (1, 2, 3, 5); STEPS = ((2, 8), (1, 5), (2, 5), (3, 8)); LIMIT = int(os.environ.get("P89_LIMIT", "0"))
OUT = m.H / os.environ.get("P89_DIR", "p89"); ANSWERS = m.H / "p82" / "answers_qwen7b_alldepths.jsonl"; SCORES = OUT / "confidence_qwen7b.jsonl"
SIGNALS = ("lp_mean", "lp_min", "p_first", "neg_entropy_first", "margin_first")


def read(path):
    return {(x["qid"], x["k"]): x for x in map(json.loads, open(path))}


def score_batch(model, tok, prompts, answers):
    """Log-probabilities that the model gives to each stored answer after its prompt, one forward pass per batch."""
    import torch
    P = [tok(p)["input_ids"] for p in prompts]; A = [tok(a, add_special_tokens=False)["input_ids"] for a in answers]; n = max(len(p) + len(a) for p, a in zip(P, A))
    ids = torch.full((len(P), n), tok.pad_token_id); mask = torch.zeros((len(P), n), dtype=torch.long)
    for i, (p, a) in enumerate(zip(P, A)):
        ids[i, n - len(p) - len(a):] = torch.tensor(p + a); mask[i, n - len(p) - len(a):] = 1
    with torch.no_grad():
        longest = max(1, max(len(a) for a in A)); logp = torch.log_softmax(model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device)).logits[:, n - longest - 1:n - 1].float(), -1).cpu()
    rows = []
    for i, a in enumerate(A):
        if not a:
            rows.append({"n": 0}); continue
        pos = torch.arange(longest - len(a), longest); lp = logp[i, pos, torch.tensor(a)]; first = logp[i, pos[0]]; top = first.topk(2).values.exp()
        rows.append({"n": len(a), "lp_mean": float(lp.mean()), "lp_min": float(lp.min()), "p_first": float(lp[0].exp()), "neg_entropy_first": float((first.exp() * first).sum()), "margin_first": float(top[0] - top[1]), "greedy": bool((logp[i, pos].argmax(-1) == torch.tensor(a)).all())})
    return rows


def score():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    OUT.mkdir(parents=True, exist_ok=True); Q = json.load(open(m.W / "plan.json"))["queries"]; Q = Q[:LIMIT] if LIMIT else Q; T = json.load(open(m.W / "texts.json")); A = read(ANSWERS)
    done = set(read(SCORES)) if SCORES.exists() else set(); jobs = [(q, k) for k in DEPTHS for q in Q if (q["qid"], k) not in done]; print(len(jobs), "answers to score,", len(done), "done", flush=True)
    if jobs:
        tok = AutoTokenizer.from_pretrained(m.v.READER); tok.pad_token = tok.pad_token or tok.eos_token; model = AutoModelForCausalLM.from_pretrained(m.v.READER, dtype=torch.float16).cuda().eval()
        with open(SCORES, "a") as f:
            for b in range(0, len(jobs), 8):
                batch = jobs[b:b + 8]; rows = score_batch(model, tok, [m.chat(tok, q, k, T) for q, k in batch], [A[(q["qid"], k)]["answer"] for q, k in batch])
                for (q, k), r in zip(batch, rows):
                    f.write(json.dumps({"qid": q["qid"], "k": k, **r}) + "\n")
                f.flush()
                if b % 2000 < 8:
                    print(b, "of", len(jobs), flush=True)
    S = read(SCORES); ok = [r["greedy"] for r in S.values() if r["n"]]; print(f"SCORING_DONE {len(S)} answers, {sum(not r['n'] for r in S.values())} empty, every token the most probable one in {np.mean(ok):.4f}", flush=True)


def load():
    P = json.load(open(m.W / "plan.json"))["queries"]; A = read(ANSWERS)
    F = np.array([[max(base.answer_f1(A[(q["qid"], k)]["answer"], x) for x in q["gold"]) for k in range(CAP + 1)] for q in P]); T = np.array([[A[(q["qid"], k)]["tokens"] for k in range(CAP + 1)] for q in P], float)
    return P, A, F, T, np.array([q["dist"] for q in P])


def auroc(signal, gain):
    """Probability that a rescued question has a lower signal than a harmed one, among the questions the step changes."""
    lo, hi = signal[gain > 0], signal[gain < 0]
    if not len(lo) or not len(hi):
        return float("nan")
    return float(((lo[:, None] < hi[None, :]).mean() + 0.5 * (lo[:, None] == hi[None, :]).mean()))


def rates():
    P, A, F, T, D = load(); n = len(P); ev = slice(SPLIT, n); fr = json.load(open(HERE / "p82_frozen.json"))["bgem3/qwen7b"]["5"]["delta"]; within = (D <= fr).sum(1).astype(float)
    print(f"hotpotqa, bgem3, Qwen2.5-7B, evaluation part of {n - SPLIT} questions (stage without GPU)\n{'step':>7s} {'F1 a':>7s} {'F1 b':>7s} {'rescue':>7s} {'harm':>7s} {'bound':>7s} {'tokens of the bound':>20s} | AUROC of: gap to 2nd, passages within margin(5), answer changed from a-1")
    for a, b in STEPS:
        g = (F[:, b] - F[:, a])[ev]; up = g > 0; bound = np.where(up, F[ev, b], F[ev, a]).mean(); cost = (T[ev, a] + up * T[ev, b]).mean()
        changed = np.array([float(base.norm(A[(q["qid"], a)]["answer"]) != base.norm(A[(q["qid"], a - 1)]["answer"])) for q in P])[ev]
        print(f"{a:3d}->{b:<2d} {F[ev, a].mean():7.4f} {F[ev, b].mean():7.4f} {up.mean():7.3f} {(g < 0).mean():7.3f} {bound:7.4f} {cost:20.0f} | {auroc(-D[ev, 1], g):.3f}, {auroc(-within[ev], g):.3f}, {auroc(-changed, g):.3f}")
    print("AUROC above 0.5: the signal is higher (smaller gap, more passages within the margin, changed answer) for the questions that more passages rescue")


def report():
    P, A, F, T, D = load(); n = len(P); S = read(SCORES); sel, ev = slice(0, SPLIT), slice(SPLIT, n); rows = np.arange(n); rng = np.random.RandomState(0); idx = rng.randint(0, n - SPLIT, (BOOT, n - SPLIT))
    C = {s: np.array([[S[(q["qid"], k)].get(s, -1e9) for k in DEPTHS] for q in P]) for s in SIGNALS}; col = {k: i for i, k in enumerate(DEPTHS)}; ok = [r["greedy"] for r in S.values() if r["n"]]
    print(f"hotpotqa, bgem3, Qwen2.5-7B, {n} questions: {SPLIT} for selection, {n - SPLIT} for evaluation; every token of the stored answer the most probable one in {np.mean(ok):.4f} of {len(ok)} answers")
    print("1. AUROC with which a low signal orders rescues before harms, evaluation part\n   step   changed  " + "  ".join(f"{s:>18s}" for s in SIGNALS))
    for a, b in STEPS:
        g = (F[:, b] - F[:, a])[ev]; print(f"   {a}->{b:<2d} {int((g != 0).sum()):8d}  " + "  ".join(f"{auroc(C[s][ev, col[a]], g):18.3f}" for s in SIGNALS))

    def diff(x, y):
        d = x - y; z = d[idx].mean(1); return f"{d.mean():+.4f} [{np.percentile(z, 2.5):+.4f}; {np.percentile(z, 97.5):+.4f}]", np.percentile(z, 2.5)

    cand = np.unique(D); K = np.maximum(np.stack([np.searchsorted(x, cand, side="right") for x in D]), 1); mt = np.take_along_axis(T[sel], K[sel], 1).mean(0); mf = F[sel].mean(0); tf = T[sel].mean(0); wins = {}
    for a, b in STEPS:
        c = C["lp_mean"][:, col[a]]; grid = np.unique(np.quantile(c[sel], np.linspace(0, 1, 201))); esc = c[:, None] < grid[None, :]; f = np.where(esc, F[:, [b]], F[:, [a]]); t = T[:, [a]] + esc * T[:, [b]]
        print(f"2. cascade {a}->{b} on the mean log-probability{' (primary)' if (a, b) == STEPS[0] else ''}\n   cap of  tokens  cascade: F1, tokens, escalated | best simple policy: F1 | margin: F1 | cascade - simple | cascade - margin"); wins[(a, b)] = 0
        for k in (3, 4, 5, 6, 8):
            cap = tf[k]; fine = t[sel].mean(0) <= cap
            if not fine.any():
                print(f"   {k:6d} {cap:7.0f}  no threshold of the cascade fits under the cap"); continue
            j = int(np.where(fine, f[sel].mean(0), -1).argmax()); best, w = (-1, None), None
            for k1 in range(1, CAP + 1):
                for k2 in range(k1, CAP + 1):
                    share = 1.0 if tf[k2] <= cap else (0.0 if tf[k1] > cap or k1 == k2 else (cap - tf[k1]) / (tf[k2] - tf[k1]))
                    if tf[k1] <= cap and (1 - share) * mf[k1] + share * mf[k2] > best[0]:
                        best, w = ((1 - share) * mf[k1] + share * mf[k2], (k1, k2, share)), (k1, k2, share)
            simple = (1 - w[2]) * F[:, w[0]] + w[2] * F[:, w[1]]; cm = K[:, int(np.abs(mt - cap).argmin())]; mg = F[rows, cm]; d1, lo = diff(f[ev, j], simple[ev]); d2, _ = diff(f[ev, j], mg[ev]); wins[(a, b)] += lo > 0
            print(f"   {k:6d} {cap:7.0f}  {f[ev, j].mean():.4f}, {t[ev, j].mean():5.0f}, {esc[ev, j].mean():.2f} | {simple[ev].mean():.4f} (depths {w[0]} and {w[1]}, share {w[2]:.2f}) | {mg[ev].mean():.4f} | {d1} | {d2}")
        print(f"   interval above zero against the best simple policy at {wins[(a, b)]} of 5 caps")
    a, b = STEPS[0]; c = C["lp_mean"][:, col[a]]; grid = np.unique(np.quantile(c[sel], np.linspace(0, 1, 41))); esc = c[:, None] < grid[None, :]; f = np.where(esc, F[:, [b]], F[:, [a]]); t = T[:, [a]] + esc * T[:, [b]]; res = []
    for _ in range(200):
        ten = rng.choice(SPLIT, 10, replace=False); j = int(np.lexsort((t[ten].mean(0), -f[ten].mean(0)))[0]); k = int(np.lexsort((T[ten, 1:11].mean(0), -F[ten, 1:11].mean(0)))[0]) + 1; res.append((f[ev, j].mean(), t[ev, j].mean(), F[ev, k].mean(), T[ev, k].mean()))
    res = np.array(res); print(f"4. ten labeled questions, 200 draws, cascade {a}->{b} against a fixed depth from 1 to 10 fitted on the same ten: cascade F1 {res[:, 0].mean():.4f} with {res[:, 1].mean():.0f} tokens, fixed depth F1 {res[:, 2].mean():.4f} with {res[:, 3].mean():.0f} tokens, cascade above in {np.mean(res[:, 0] > res[:, 2]):.2f} of the draws")


if __name__ == "__main__":
    {"rates": rates, "score": score, "report": report}[STAGE]()
