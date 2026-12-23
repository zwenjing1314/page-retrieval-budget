"""Plot compressed index size against retrieval quality on Economics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot(output):
    data = json.loads(Path("runs/capacity-analysis/analysis.json").read_text("utf-8"))["curves"]
    full = data["128"]["methods"]["full"]
    colors = ["#007665", "#2656a0", "#ce6017", "#8b688d"]
    names = ["Ward", "Sequential mean", "Spatial mean", "Random pruning"]
    sizes = [data[k]["methods"]["ward"+k]["index_bytes"] / 2**20 for k in data]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1))
    fig.subplots_adjust(left=.07, right=.97, wspace=.2, top=.73, bottom=.22)
    fig.text(.07, .91, "Economics   /   Compressed index size and retrieval quality",
             fontsize=17, fontweight="bold", color="#102945")
    for ax, metric in zip(axes, ("nDCG@5", "Recall@100")):
        ref = full["mean"][metric]
        ax.axhline(ref, color="#637184", ls="--", lw=1.25)
        ax.set_title(metric, loc="left", fontsize=12, fontweight="bold", pad=9)
        for j, key in enumerate(("ward", "sequential", "spatial", "random")):
            x, y, sd = [], [], []
            for size, (k, d) in zip(sizes, data.items()):
                label = key+k if key == "ward" else key
                if label == "random":
                    point = d["random"][metric]
                    sd.append(point["sample_sd"])
                    value = point["mean"]
                elif label in d["methods"]:
                    value = d["methods"][label]["mean"][metric]
                else:
                    continue
                x.append(size)
                y.append(value)
            if sd:
                ax.errorbar(x, y, yerr=sd, fmt="none", color=colors[j], alpha=.55, capsize=4)
            ax.plot(x, y, color=colors[j], marker="os^D"[j], ms=7, lw=2, label=names[j],
                    markerfacecolor="white" if j > 0 else colors[j], zorder=6-j)
        ax.set_xticks(sizes, [f"{s:.2f} MiB\n{k} vectors" for s, k in zip(sizes, data)])
        ax.set_xlim(min(sizes)-1.1, max(sizes)+1.1)
        ax.margins(y=.08)
        ax.tick_params(length=0, pad=7, colors="#364c66", labelsize=9)
        ax.grid(axis="y", color="#e4e9ef")
        ax.spines[:].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles+[Line2D([], [], color="#637184", ls="--")],
               labels+[f"Full page ({full['index_bytes']/2**20:.2f} MiB)"],
               frameon=False, ncol=5, loc="center left", bbox_to_anchor=(.057,.837), fontsize=10)
    fig.text(.07, .045, "Frozen ColPali-v1.3    /    452 pages, 58 intents    /    "
             "Bars show one sample SD across three pruning seeds. Dashed lines show full-page quality.",
             fontsize=9, color="#50647b")
    output.mkdir(parents=True, exist_ok=False)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"capacity.{suffix}", dpi=140, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot(parser.parse_args().output)
