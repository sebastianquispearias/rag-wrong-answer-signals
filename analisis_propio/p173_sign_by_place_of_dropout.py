"""Unscaled and recalibrated calibration differences by where dropout is applied (found by an independent review, 29 December 2026).

Usage: python p173_sign_by_place_of_dropout.py

Reads ``out/p111_summary.csv`` (no recalibration) and ``out/p158b_summary.csv`` (temperature, with intervals) for the small BERT
re-rankers, standard relevance, on the six collections of the comparison of the article, and prints the difference of ERCE,
dispersion minus deterministic, for dropout in the head alone and for dropout in the whole network. It computes nothing new.
"""
import pathlib
from collections import Counter

import pandas as pd

OUT = pathlib.Path(__file__).parent / "out"
SIX = ["trec-covid", "trec-news-all", "robust04-all", "dbpedia-entity", "miracl-en", "scidocs"]
KEY = ["source", "method", "model", "run", "collection", "reading"]


def main():
    a, b = pd.read_csv(OUT / "p111_summary.csv"), pd.read_csv(OUT / "p158b_summary.csv")
    m = a.merge(b[KEY + ["temperature_det_delta", "temperature_det_reading"]], on=KEY)
    m = m[m["model"].isin(["BERT-L2", "BERT-L4"]) & (m["reading"] == "standard") & m["collection"].isin(SIX) & m["method"].isin(["head", "full_B", "full_D"])]
    m["place"] = m["method"].map({"head": "dropout in the head alone", "full_B": "dropout in the whole network", "full_D": "dropout in the whole network"})
    for place, g in m.groupby("place"):
        raw, temp = Counter(g["raw_sigma_det_reading"]), Counter(g["temperature_det_reading"])
        print(f"{place}: {len(g)} rows ({', '.join(f'{k[0]} {k[1]} {k[2]} {v}' for k, v in g.groupby(['model', 'method', 'run']).size().items())})")
        print(f"  no recalibration: median difference {g['raw_sigma_det_delta'].median():+.4f}; negative in {int((g['raw_sigma_det_delta'] < 0).sum())} of {len(g)}; labels {dict(raw)}")
        print(f"  temperature:      median difference {g['temperature_det_delta'].median():+.4f}; negative in {int((g['temperature_det_delta'] < 0).sum())} of {len(g)}; labels {dict(temp)}")


if __name__ == "__main__":
    main()
