"""Reader signals read from the generation itself against those of the second pass (plan: ``p164_NOTA_2026-12-27.md``).

For PopQA, re-ranker MiniLM-L6, 5 passages and the readers Phi-3.5 and Qwen2.5-7B, compares the area under the ROC curve for
detecting wrong answers (label of the judge, as in ``p147``) of each of the five signals and of their out-of-fold combination,
when the signals come from the logits of the generation and when they come from the second forward pass that scores the stored
answer. The generation stores two versions: over the generated tokens that are not special tokens, and over the tokens that
decode to some text (suffix ``_text``). The gate checks that the second-pass values and the combination reproduce ``p147``.

Usage: python p164b_native_against_second_pass.py gate | report
"""
import json
import sys

import numpy as np

ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import p147_judge_label as J  # noqa: E402
import p139_reader_signals_and_length as P  # noqa: E402
from p2_sigma_information import auroc  # noqa: E402

H, RR, DATA, K, BOOT, MARGIN = P.H, "minilm6", "popqa", 5, 2000, 0.01
FIVE = list(P.SIGNALS)[:5]


def signals(reader, suffix, native):
    """Label, folds and the five signals (higher means riskier) of one reader, in the order of the stored condition."""
    z = J.load(RR, reader, DATA, K); name = f"confidence_native_{reader}.jsonl" if native else f"confidence_{reader}.jsonl"
    C = {(r["qid"], r["k"]): r for r in map(json.loads, open(H / f"p98_{RR}" / DATA / name))}; R = [C[(str(q), K)] for q in z["qid"]]
    X = {}
    for n in FIVE:
        field, sign = P.SIGNALS[n]; v = np.array([r.get(field + suffix, np.nan) for r in R], float); X[n] = sign * np.where(np.isfinite(v), v, np.nanmin(v))
    X["five signals combined"] = P._inside(np.column_stack([X[n] for n in FIVE]), z["y"].astype(float), z["fold"])
    return z, X


def gate():
    """The second-pass signals built here must give the areas stored by p147 for the same condition."""
    worst = 0.0
    for reader in ("phi35", "qwen7b"):
        z, X = signals(reader, "", False); yb = z["y"].astype(bool); S = json.load(open(J.W / "p139" / f"rows_{RR}_{reader}_{DATA}_k{K}.json"))
        for r in S["rows"]:
            if r["comparison"] == "five probability signals over mean log-probability":
                worst = max(worst, abs(r["auroc_a"] - auroc(X["five signals combined"], yb)))
        worst = max(worst, abs(S["extra"]["auroc_conf_all"] - auroc(X["mean log-probability"], yb)))
    print(f"largest difference with the areas stored by p147: {worst:.2e}"); print("GATE PASSED" if worst < 1e-12 else "GATE FAILED")


def report():
    gate(); print(f"\nPopQA, MiniLM-L6, {K} passages, label of the judge; difference = generation minus second pass; intervals from {BOOT} resamples of questions; margin {MARGIN}.")
    for reader in ("phi35", "qwen7b"):
        z, S = signals(reader, "", False); yb = z["y"].astype(bool); idx = np.random.default_rng(164).integers(0, len(yb), (BOOT, len(yb)))
        print(f"\n== {reader}: {len(yb)} questions, {int(yb.sum())} wrong by the judge ==")
        for suffix, title in (("", "all generated tokens that are not special"), ("_text", "tokens that decode to some text")):
            _, N = signals(reader, suffix, True); print(f"  version: {title}")
            for n in list(S):
                a, b = auroc(N[n], yb), auroc(S[n], yb); d = np.array([auroc(N[n][i], yb[i]) - auroc(S[n][i], yb[i]) for i in idx]); lo, hi = np.percentile(d, [2.5, 97.5])
                corr = np.corrcoef(N[n], S[n])[0, 1]; close = np.mean(np.abs(N[n] - S[n]) <= 0.01)
                print(f"    {n:36s} generation {a:.4f}  second pass {b:.4f}  difference {a - b:+.4f} [{lo:+.4f}, {hi:+.4f}]  correlation {corr:.4f}  within 0.01 in {close:.3f}")
                if n == "five signals combined":
                    print(f"    reading 3: the lower end {lo:+.4f} is {'above' if lo > -MARGIN else 'not above'} -{MARGIN}: 'cost nothing extra' {'KEPT' if lo > -MARGIN else 'NOT KEPT'} for this version")


if __name__ == "__main__":
    {"gate": gate, "report": report}[ARGS[0]]()
