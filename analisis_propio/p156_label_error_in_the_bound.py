"""The share of answers that the judge accepts and the annotator rejects, with its bound (plan: ``p156_NOTA_2026-12-27.md``).

Usage: python p156_label_error_in_the_bound.py <labels.json> <judge.jsonl>
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).parent / "annotation_p136"; KEY = json.load(open(HERE / "key.json"))
LABELS = json.load(open(sys.argv[1]))["labels"]; JUDGE = {r["id"]: r["correct"] for r in map(json.loads, open(sys.argv[2]))}
R = [{**k, "human": LABELS[str(k["id"])]["correct"] == "yes", "judge": JUDGE[k["id"]]} for k in KEY["items"] if k["id"] <= 100 and LABELS.get(str(k["id"]), {}).get("correct") in ("yes", "no")]
upper = lambda w, n: 1.0 if w >= n else float(beta.ppf(0.95, w + 1, n - w))
acc = [r for r in R if r["judge"]]; bad = sum(not r["human"] for r in acc)
print(f"answers used {len(R)}; accepted by the judge {len(acc)}; of them rejected by the annotator {bad}: share {bad / len(acc):.4f}, exact upper bound at 95 % {upper(bad, len(acc)):.4f}")
for s in "ABC":
    a = [r for r in acc if r["stratum"] == s]; b = sum(not r["human"] for r in a)
    print(f"  stratum {s}: accepted {len(a)}, rejected by the annotator {b}" + (f", upper bound {upper(b, len(a)):.4f}" if a else ""))
cell = lambda r: f"{r['stratum']}/{r['data']}"; count = {}
for r in R:
    count[cell(r)] = count.get(cell(r), 0) + 1
w = np.array([KEY["population"][cell(r)] / count[cell(r)] for r in R]); j = np.array([r["judge"] for r in R]); h = np.array([r["human"] for r in R]); S = np.array([r["stratum"] for r in R])
f = lambda i: float((w[i] * (j[i] & ~h[i])).sum() / (w[i] * j[i]).sum())
rng = np.random.default_rng(156); B = [f(np.concatenate([rng.choice(np.where(S == s)[0], (S == s).sum()) for s in "ABC"])) for _ in range(5000)]
print(f"weighted to the population: share of the accepted answers that the annotator rejects {f(np.arange(len(R))):.4f}; 95th percentile over resamples inside the strata {np.percentile(B, 95):.4f}")
print("the resampling cannot give a bound above zero for a stratum with no rejected answer; the exact unweighted bound is the conservative figure")
