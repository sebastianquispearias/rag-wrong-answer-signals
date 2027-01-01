"""Two checks of balance in the calibration study (plan: ``p177_NOTA_2026-12-31.md``).

The first repeats the comparison of dropout in the head alone with dropout in the whole network of the small BERT
re-rankers on the four collections that both sides share, with the same training run. The second gives the ranking
gain of the language-model re-ranker on the seven collections of the calibration study only.
"""
import pathlib
import sys
from collections import Counter

import pandas as pd

OUT = pathlib.Path(__file__).resolve().parent / "out"
sys.path.insert(0, str(OUT.parent))
import p173_sign_by_place_of_dropout as P173  # noqa: E402

FOUR = ["miracl-en", "robust04-all", "scidocs", "trec-news-all"]
"""Collections on which the whole-network models were evaluated."""
OUTSIDE = ["signal1m", "webis-touche2020"]
"""Collections of the language-model re-ranker that are not among the eight of the calibration study."""


def line(tag, g):
    """One line with the number of rows, the median difference and the labels, without and with a temperature."""
    return (f"  {tag}: {len(g)} rows | no recalibration: median {g.raw_sigma_det_delta.median():+.4f}, "
            f"{dict(Counter(g.raw_sigma_det_reading))} | temperature: median {g.temperature_det_delta.median():+.4f}, "
            f"{dict(Counter(g.temperature_det_reading))}")


def main():
    r, s = pd.read_csv(OUT / "p111_summary.csv"), pd.read_csv(OUT / "p158b_summary.csv")
    m = r.merge(s[P173.KEY + ["temperature_det_delta", "temperature_det_reading"]], on=P173.KEY)
    m = m[m.model.isin(["BERT-L2", "BERT-L4"]) & (m.reading == "standard") & m.collection.isin(P173.SIX) & m.method.isin(["head", "full_B", "full_D"])]
    head_main, full = m[(m.method == "head") & (m.run == "s1")], m[(m.method != "head") & (m.run == "first")]
    assert len(head_main) == 9 and len(full) == 16 and f"{head_main.raw_sigma_det_delta.median():+.4f}" == "+0.0912" and f"{full.raw_sigma_det_delta.median():+.4f}" == "-0.0210"
    print("GATE PASSED: the rows and medians of out/p176_report.txt are reproduced\n")
    print("== dropout in the head alone against the whole network, ERCE with dispersion minus deterministic ==")
    print("as in the article (main inventory)")
    print(line("head, run s1, six collections (BERT-L2) and three (BERT-L4)", head_main)); print(line("whole network, run first, four collections", full))
    print("same four collections and same run (first) on both sides")
    print(line("head", m[(m.method == "head") & (m.run == "first") & m.collection.isin(FOUR)])); print(line("whole network", full[full.collection.isin(FOUR)]))
    print("head of the main inventory restricted to the four shared collections")
    print(line("head, run s1", head_main[head_main.collection.isin(FOUR)]))
    print("\nby collection, run first, no recalibration")
    print(m[(m.run == "first") & m.collection.isin(FOUR)].pivot_table(index=["model", "method"], columns="collection", values="raw_sigma_det_delta").round(4).to_string())
    d = pd.read_csv(OUT / "p107_summary.csv"); g = d[(d.method == "prompt-variation") & (d.reading == "standard")].copy(); g["gain"] = g.ndcg10_mu - g.ndcg10_det
    assert len(g) == 9 and f"{g.gain.median():+.4f}" == "+0.0382"
    seven = g[~g.collection.isin(OUTSIDE)]
    print("\n== language-model re-ranker, nDCG@10 of the mean of five wordings minus one wording ==")
    print(g[["collection", "ndcg10_det", "ndcg10_mu", "gain"]].round(4).to_string(index=False))
    print(f"  nine collections: median {g.gain.median():+.4f}, from {g.gain.min():+.4f} to {g.gain.max():+.4f}")
    print(f"  the seven of the calibration study: median {seven.gain.median():+.4f}, from {seven.gain.min():+.4f} to {seven.gain.max():+.4f}; rows with calibration pairs: {int(seven.cal_pairs.notna().sum())} of 7, outside them: {int(g[g.collection.isin(OUTSIDE)].cal_pairs.notna().sum())}")


if __name__ == "__main__":
    main()
