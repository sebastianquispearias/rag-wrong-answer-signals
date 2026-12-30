"""Figure of the article: correct answers delivered against the error target, per collection.

Usage: python p167_figure_error_targets.py

Reads the rows written by ``p147`` (targets 0.30 and 0.20) and ``p155`` (targets 0.20 and 0.10) for the certified rule with all
the questions of the group for the cut, and draws, for the two policies that always call the reader, the median over the 14
exploratory conditions of each collection with the range between conditions. The dashed line is the median share of correct
answers when every answer is delivered, read from the headers of the outputs of ``p147``. It computes nothing new.
"""
import glob
import json
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).parent
OUT = HERE.parent / "articulo_b" / "version_nuestra" / "figures"
DATA = (("nq", "Natural Questions"), ("hotpotqa", "HotpotQA"), ("triviaqa", "TriviaQA"), ("popqa", "PopQA"))
POLICIES = (("reference: confidence", "Reader signals", "#257de0", "o", "-"), ("reference: score + confidence", "Reader and retrieval signals", "#f47230", "s", "--"))
TARGETS = (0.10, 0.20, 0.30)


def rows():
    """Certified rows with the whole group for the cut; target 0.30 from p147, the others from p155."""
    keep = lambda r: r["rule"] == "certified" and r["labels"] in (0, None)
    a = [r for f in glob.glob(str(HERE / "out" / "p147_rows_*.json")) for r in json.load(open(f)) if keep(r) and abs(r["target"] - 0.30) < 1e-9]
    b = [r for f in glob.glob(str(HERE / "out" / "p155_rows_*.json")) for r in json.load(open(f)) if keep(r)]
    return a + b


def ceiling():
    """Median share of correct answers per collection when every answer is delivered."""
    c = {}
    for f in glob.glob(str(HERE / "out" / "p147_certified_cuts_*.txt")):
        m = re.search(r"^(\w+), .*wrong ([0-9.]+)", open(f).readline())
        c.setdefault(m.group(1), []).append(1 - float(m.group(2)))
    return {k: float(np.median(v)) for k, v in c.items()}


def main():
    R, top = rows(), ceiling(); OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.3), sharey=True)
    for ax, (key, title) in zip(axes, DATA):
        ax.axhline(top[key], color="#666666", lw=0.8, ls=":", zorder=1)
        for policy, label, colour, marker, style in POLICIES:
            v = [[r["correct"] for r in R if r["data"] == key and r["policy"] == policy and abs(r["target"] - t) < 1e-9] for t in TARGETS]
            assert all(len(x) == 14 for x in v), (key, policy, [len(x) for x in v])
            ax.fill_between(TARGETS, [min(x) for x in v], [max(x) for x in v], color=colour, alpha=0.12, lw=0)
            ax.plot(TARGETS, [np.median(x) for x in v], color=colour, lw=1.6, ls=style, marker=marker, ms=4.5, label=label, zorder=3)
            print(title, label, [f"{np.median(x):.3f}" for x in v])
        ax.set_title(title, fontsize=8, color="#191919"); ax.set_xticks(TARGETS); ax.set_xticklabels(["0.10", "0.20", "0.30"]); ax.set_ylim(0, 0.9)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    axes[0].set_ylabel("Correct answers delivered\nper question"); fig.supxlabel("Error target among delivered answers", fontsize=8, y=0.10)
    axes[0].text(0.105, top["nq"] + 0.02, "every answer delivered", fontsize=6.5, color="#666666")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_error_targets.{ext}", dpi=300, bbox_inches="tight")
    print("ceiling", {k: round(v, 3) for k, v in top.items()})


if __name__ == "__main__":
    main()
