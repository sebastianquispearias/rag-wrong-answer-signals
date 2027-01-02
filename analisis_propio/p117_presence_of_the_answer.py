"""Gain of the dispersion inside the questions with and without a reference answer among the candidates (plan: ``p114_NOTA_2026-12-24.md``, D).

The out-of-fold predictors of ``p98c`` stored by ``p114_features.py`` are evaluated inside each group.

Usage: python p117_presence_of_the_answer.py <re-ranker> <reader> <collection> <depth>
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p114_features as F  # noqa: E402
from p2_sigma_information import auroc  # noqa: E402
from p97_sigma_predicted_from_mean import label  # noqa: E402

BOOT, SEED, MARGIN, MIN = 2000, 117, 0.01, 20


def main(rr, reader, data, k):
    z = F.load(rr, reader, data, int(k)); y = z["y"].astype(bool); rng = np.random.default_rng(SEED)
    print(f"{data}, {rr}, first {k} passages, reader {reader}: {len(y)} questions, wrong {y.mean():.4f}")
    for cut, text in (("answer_in_pool", "a reference answer in one of the 200 candidates"), ("answer_in_delivered", f"a reference answer in one of the {k} delivered passages")):
        g = z[cut].astype(bool); groups = {"with": np.flatnonzero(g), "without": np.flatnonzero(~g)}; ok = {}
        print(f"\n== groups by {text} ==")
        for name, i in groups.items():
            ok[name] = min(y[i].sum(), (~y[i]).sum()) >= MIN
            line = f"  {name:8s} {len(i)} questions, wrong {y[i].mean():.4f}"
            if ok[name]:
                line += f"; AUROC score signals {auroc(z['oof/score signals'][i], y[i]):.4f}, reader confidence {auroc(-z['conf'][i], y[i]):.4f}"
            else:
                line += f"; fewer than {MIN} questions in one class, not evaluated"
            print(line)
        picks = {name: i[rng.integers(0, len(i), (BOOT, len(i)))] for name, i in groups.items() if ok[name]}
        for src in z["sources"]:
            a, b = z[f"oof/{src}: score + mean + sigma signals"], z[f"oof/{src}: score + mean signals"]; est, boot, cells = {}, {}, []
            for name, i in groups.items():
                if not ok[name]:
                    continue
                est[name] = auroc(a[i], y[i]) - auroc(b[i], y[i]); boot[name] = np.array([auroc(a[p], y[p]) - auroc(b[p], y[p]) for p in picks[name]])
                lo, hi = np.percentile(boot[name], [2.5, 97.5]); cells.append(f"{name} {est[name]:+.4f} [{lo:+.4f}; {hi:+.4f}] {label(est[name], lo, hi, MARGIN)}")
            if len(est) == 2:
                d = boot["with"] - boot["without"]; lo, hi = np.percentile(d, [2.5, 97.5]); cells.append(f"with minus without {est['with'] - est['without']:+.4f} [{lo:+.4f}; {hi:+.4f}]")
            print(f"  {src:13s} sigma over mean: " + " | ".join(cells) + f" | all {auroc(a, y) - auroc(b, y):+.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
