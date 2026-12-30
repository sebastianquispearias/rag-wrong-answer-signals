"""Figure of the article: AUROC differences on the new questions with their intervals, one point per condition.

Usage: python p169_figure_confirmation_intervals.py

Reads the detection rows stored by ``p157`` (judge label) and draws three contrasts for the 16 confirmation conditions: the
reader set against the mean log-probability, both strong sets against the reader set, and dropout dispersion over the strong
control. The shaded band is the margin of 0.01. It computes nothing new.
"""
import glob
import json
import os
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).parent.parent / "articulo_b" / "version_nuestra" / "figures"
PANELS = (("claim 1: combined reader signals over the mean log-probability", "Reader set minus\nmean log-probability"),
          ("claim 3: both strong sets minus the strong reader set", "Both sets minus\nreader set"),
          ("claim 4: public over the strong set before generation", "Dropout dispersion over\nthe strong control"))
DATA = (("triviaqa", "TriviaQA", "#257de0", "o"), ("popqa", "PopQA", "#f47230", "s"))


def main():
    rows = [r for f in sorted(glob.glob(os.path.expanduser("~/replica_cohen/p157/rows/*.json"))) for r in json.load(open(f))["rows"] if r.get("kind") == "detection"]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#666666", "xtick.color": "#666666"})
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.9), sharey=True)
    for ax, (name, title) in zip(axes, PANELS):
        ax.axvspan(-0.01, 0.01, color="#e6e6e6", lw=0, zorder=0); ax.axvline(0, color="#666666", lw=0.8, zorder=1); y = 0; ticks = []
        for key, label, colour, marker in DATA:
            sel = sorted((r for r in rows if r["name"] == name and r["data"] == key), key=lambda r: (r["reranker"], r["reader"], r["k"]))
            assert len(sel) == 8, (name, key, len(sel))
            for r in sel:
                ax.plot([r["lo"], r["hi"]], [y, y], color=colour, lw=1.4, zorder=2); ax.plot(r["delta"], y, marker=marker, ms=4, color=colour, zorder=3, label=label if r is sel[0] else None)
                ticks.append((y, f"{'MiniLM' if r['reranker'] == 'minilm6' else 'bge'}, {'Qwen' if r['reader'].startswith('qwen') else 'Phi'}, {r['k']}")); y -= 1
            y -= 0.8
            print(title.replace("\n", " "), label, [f"{r['delta']:+.4f}" for r in sel])
        ax.set_title(title, fontsize=8, color="#191919"); ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks], fontsize=6.5, color="#666666"); ax.tick_params(axis="y", length=0)
        ax.set_xlabel("AUROC difference")
    axes[2].set_xticks([-0.01, 0, 0.01])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 1)); OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_confirmation_intervals.{ext}", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
