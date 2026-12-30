"""Validation of the judge model against the human label (plan: ``p146_NOTA_2026-12-26.md``).

On the first hundred answers of the sample of ``p136``, leaving out the "undecided" ones, it prints the weighted
agreement, its interval, Cohen's kappa and the two kinds of error of exact match, of word F1 of at least 0.5 and of
the judge, then the answers where the judge and the annotator differ.  Weights as in ``p136b_agreement.py``.

Usage: python p146_validation.py <labels.json> <judge.jsonl>
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent / "annotation_p136"
KEY = json.load(open(HERE / "key.json")); ITEMS = {x["id"]: x for x in json.load(open(HERE / "items.json"))}
LABELS = json.load(open(sys.argv[1]))["labels"]; JUDGE = {r["id"]: r for r in map(json.loads, open(sys.argv[2]))}
R = [{**k, "human": LABELS[str(k["id"])]["correct"]} for k in KEY["items"] if k["id"] <= 100 and LABELS.get(str(k["id"]), {}).get("correct") in ("yes", "no")]
cell = lambda r: f"{r['stratum']}/{r['data']}"
count = {}
for r in R:
    count[cell(r)] = count.get(cell(r), 0) + 1
w = np.array([KEY["population"][cell(r)] / count[cell(r)] for r in R]); w = w / w.sum(); S = np.array([r["stratum"] for r in R])
h = np.array([r["human"] == "yes" for r in R])
L = {"exact match": np.array([r["exact_match"] for r in R]), "F1>=0.5": np.array([r["f1"] >= 0.5 for r in R]), "judge": np.array([JUDGE[r["id"]]["correct"] for r in R])}
print(f"answers used: {len(R)} of the first hundred (the rest are 'undecided'); cells without an answer: {[c for c in KEY['population'] if c not in count] or 'none'}")
print(f"gate: next token among the four words in {np.mean([r['in_words'] for r in JUDGE.values()]):.4f} of the {len(JUDGE)} judged answers")


def stats(a, i=slice(None)):
    ww = w[i] / w[i].sum(); x, y = a[i], h[i]; po = (ww * (x == y)).sum(); pa, pb = (ww * x).sum(), (ww * y).sum(); pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe)


rng = np.random.default_rng(146); draws = [np.concatenate([rng.choice(np.where(S == s)[0], (S == s).sum()) for s in "ABC"]) for _ in range(2000)]
print(f"\nweighted to the population; the annotator calls correct {(w * h).sum():.3f}")
print(f"{'label':12s} {'says correct':>12s} {'agreement':>22s} {'kappa':>20s} {'wrong->correct answer':>22s} {'correct->wrong answer':>22s}")
for name, a in L.items():
    po, ka = stats(a); B = np.array([stats(a, i) for i in draws]); lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    print(f"{name:12s} {(w * a).sum():12.3f} {po:8.3f} [{lo[0]:.3f}, {hi[0]:.3f}] {ka:6.3f} [{lo[1]:.3f}, {hi[1]:.3f}] {(w * (~a & h)).sum():22.3f} {(w * (a & ~h)).sum():22.3f}")
d = np.array([stats(L["judge"], i)[0] - stats(L["F1>=0.5"], i)[0] for i in draws])
print(f"\njudge minus F1>=0.5 in agreement: {stats(L['judge'])[0] - stats(L['F1>=0.5'])[0]:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
ok = stats(L["judge"])[0] >= 0.90 and stats(L["judge"])[0] > stats(L["F1>=0.5"])[0]
print("criterion of the note (agreement of at least 0.90 and above that of F1):", "MET, the judge becomes the main label" if ok else "NOT MET, the judge is a third label")
print("\nunweighted, per stratum (A exact match; B the two automatic labels disagree; C wrong by both)")
for s in "ABC":
    m = S == s; print(f"  {s}: {m.sum():3d} answers; agree with the annotator: " + ", ".join(f"{n} {(a[m] == h[m]).sum()}" for n, a in L.items()))
print("\nanswers where the judge and the annotator differ")
for r, j in zip(R, L["judge"]):
    if j != (r["human"] == "yes"):
        x = ITEMS[r["id"]]; print(f"  id {r['id']:3d} {r['stratum']} human {r['human']:3s} judge {'yes' if j else 'no':3s} margin {JUDGE[r['id']]['margin']:+.2f} | Q: {x['question'][:62]} | ref: {' | '.join(x['gold'])[:42]} | answer: {x['answer'][:50]}")
