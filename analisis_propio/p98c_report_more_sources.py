"""The corrected report of wrong answers (``p98b``) with more sources of uncertainty for a public re-ranker.

Plan: ``p98c_NOTA_2026-12-23.md``.  The analysis is that of ``p98b_report_wrong_answers_corrected.py``, which is
imported and run unchanged; this file only replaces its table of sources, so that the evidential head (``p106``)
and the last-layer Laplace posterior (``p105b``) are read beside the dropout left active at inference.

Usage: [P98_RR=minilm6|bgem3] [P98_READER=qwen7b|phi35] python p98c_report_more_sources.py <hotpotqa|nq> [depth] [gate]
       python p98c_report_more_sources.py table        (one line per report and source, from out/p98c_report_*.txt)

With ``gate`` only the source of ``p98b`` is kept, to check that the output is identical to the committed report.
"""
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Variant:
    """A candidates file that is read with another of its columns in the place of ``ce_sigma``."""

    def __init__(self, path, column):
        self.path, self.column = path, column

    def exists(self):
        return self.path.exists()

    def __str__(self):
        return f"{self.path} (column {self.column})"


def report():
    os.environ.setdefault("P98_RR", "minilm6")
    gate = sys.argv[-1] == "gate"; sys.argv = [a for a in sys.argv if a != "gate"]
    sys.path.insert(0, str(HERE))
    import p98b_report_wrong_answers_corrected as M
    pub, read = M.H / "b93" / "out_public", M.pd.read_csv

    def read_variant(path, *args, **kwargs):
        if isinstance(path, Variant):
            d = read(path.path, *args, **kwargs)
            return d.assign(ce_sigma=d[path.column].to_numpy(float))
        return read(path, *args, **kwargs)

    M.pd.read_csv = read_variant
    lap = pub / f"rag_laplace_{M.RR}" / f"{M.DATA}_candidates.csv"; evid = pub / f"rag_evid_{M.RR}" / f"{M.DATA}_candidates.csv"
    more = {"evid": ("evidential head (Dirichlet), standard deviation in log-odds; the mean is the score of the evidential model", evid),
            "evid_vacuity": ("evidential head (Dirichlet), vacuity 2 / (alpha0 + alpha1)", Variant(evid, "vacuity")),
            "laplace": ("last-layer Laplace posterior, Bernoulli likelihood, prior precision 1; the mean is the deterministic score", Variant(lap, "sigma_bernoulli_tau1")),
            "laplace_unit": ("last-layer Laplace posterior, unit likelihood, prior precision 1; the mean is the deterministic score", Variant(lap, "sigma_unit_tau1"))}
    if not gate:
        for name, (text, path) in more.items():
            if path.exists():
                M.SOURCES[name], M.PATHS[name] = text, path
    M.main()


def table():
    """One line per report and source: the four differences of the primary label, as in ``out/p98b_summary_table.txt``."""
    print("Detection of wrong answers (exact match = 0), analysis p98b with the sources of p98c.  AUROC; differences with 95 % bootstrap interval and reading.")
    print("sigma|mean = model with score, mean and sigma minus model with score and mean;  sigma|curve = the same over the model that also has the curve of the mean;")
    print("sigma|reader = with reader confidence in both models;  sigma-hat = model with sigma minus model with the sigma predicted from the mean.\n")
    for path in sorted((HERE / "out").glob("p98c_report_*.txt")):
        rr, reader, data, k = path.stem.split("_")[2:]
        block = path.read_text().split("== wrong answer: exact match = 0 (primary)")[1].split("== wrong answer")[0]
        get = lambda pattern: (re.search(pattern, block) or [None, "n/a"])[1]
        score, conf = get(r"\n  score signals\s+AUROC (\S+)"), get(r"single: reader confidence \(low = wrong\)\s+AUROC (\S+)")
        for src in dict.fromkeys(re.findall(r"\n  (\w+): score \+ mean \+ sigma signals", block)):
            diff = lambda name, ref: get(rf"\n  {src}: {re.escape(name)}\s+AUROC \S+ \[[^\]]*\] \| minus '{re.escape(ref)}': (.*)")
            cells = [("sigma|mean", diff("score + mean + sigma signals", f"{src}: score + mean signals")),
                     ("sigma|curve", diff("score + mean + curve + sigma signals", f"{src}: score + mean + curve signals")),
                     ("sigma|reader", diff("score + reader confidence + mean + sigma signals", f"{src}: score + reader confidence + mean signals")),
                     ("sigma-hat", diff("score + mean + sigma signals", f"{src}: score + mean + predicted sigma signals"))]
            print(f"{rr:8s} {reader:7s} {data:9s} {k:3s} {src:13s} score {score} reader {conf} | " + " | ".join(f"{n} {v}" for n, v in cells))


if __name__ == "__main__":
    table() if sys.argv[1:2] == ["table"] else report()
