"""Report of the cost measurement ``out/p131b_cost.json`` (plans: ``p131_NOTA_2026-12-25.md`` and ``p131b_NOTA_2026-12-25.md``).

Prints the time per question of every block and the three ratios fixed in the plan: each dispersion over the
deterministic re-ranking of the 200 candidates and over one call to the reader, and the confidence over one call to
the reader.  It reads the stored measurement and computes nothing else.

Usage: python p131b_report.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
J = json.load(open(HERE / "out" / "p131b_cost.json")); B = J["blocks"]; ms = lambda n: B[n]["seconds_per_question"] * 1e3
print(f"Cost per question on {J['device']}, {J['questions']} questions of TriviaQA; errors {J['errors'] or 'none'}; largest memory held by other processes {max(x[1] for x in J['other_memory_gb']):.2f} GB\n")
call = {(rd, k): ms(f"{rd}: generation, {k} passages") for rd in ("qwen7b", "phi35") for k in (5, 10)}
for rr in ("minilm6", "bgem3"):
    base = ms(f"{rr}: deterministic score of the 200 candidates"); print(f"{rr}: deterministic score of the 200 candidates {base:.2f} ms; of the first passages {ms(f'{rr}: deterministic score of the first passages'):.2f} ms; tokenization of the 200 candidates {ms(f'{rr}: tokenization of the 200 candidates'):.2f} ms")
    for name in [f"{rr}: dropout, {p} passes on the first passages" for p in (10, 30, 150)] + [f"{rr}: last-layer Laplace on the first passages"]:
        print(f"  {name.split(': ')[1]:48s} {ms(name):8.2f} ms | {ms(name) / base:6.2f} of the re-ranking of the 200 candidates | {ms(name) / call[('qwen7b', 5)]:6.3f} of one call to Qwen2.5-7B with 5 passages, {ms(name) / call[('phi35', 5)]:6.3f} to Phi-3.5")
    g = B[f"{rr}: Laplace, agreement with the stored standard deviations"]; p = B[f"{rr}: Laplace, posterior built from the stored training features (once, CPU)"]
    print(f"  Laplace: posterior of {p['parameters']} parameters built once in {p['seconds']:.1f} s; standard deviations against the stored ones on {g['pairs']} of {g['of']} passages, largest absolute difference {g['largest_absolute_difference']:.4f} (median stored {g['median_stored_sigma']:.4f})")
    print(f"  one question at a time: 200 candidates {ms(f'{rr}: one question at a time, deterministic score of the 200 candidates'):.2f} ms; first passages {ms(f'{rr}: one question at a time, deterministic score of the first passages'):.2f} ms; Laplace {ms(f'{rr}: one question at a time, last-layer Laplace on the first passages'):.2f} ms\n")
for rd in ("qwen7b", "phi35"):
    for k in (5, 10):
        gen, second, logits = call[(rd, k)], ms(f"{rd}: confidence by a second pass, {k} passages"), ms(f"{rd}: generation that returns the logits, {k} passages"); a = B[f"{rd}: agreement of the two confidences, {k} passages"]
        print(f"{rd}, {k} passages: generation {gen:.2f} ms | confidence by a second pass {second:.2f} ms ({second / gen:.3f} of a generation) | generation that returns the logits {logits:.2f} ms ({logits / gen:.3f})"
              f" | the two confidences on {a['answers']} answers: correlation {a['correlation']:.4f}, mean absolute difference {a['mean_absolute_difference']:.4f}, within 0.01 in {a['share_within_0.01']:.3f}")
