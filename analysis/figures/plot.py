"""Draw Figures 3–6 from the released, CPU-only summary tables."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D

DEFAULT_INPUT = Path(__file__).resolve().parents[2] / "results/figures"
BLUE, RED, AMBER, GRAY = "#1155a5", "#c62828", "#d08c1f", "#555555"
STYLE = {
    "font.size": 16,
    "font.family": "DejaVu Sans",
    "font.weight": "extra bold",
    "axes.titleweight": "extra bold",
    "axes.labelweight": "extra bold",
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "axes.linewidth": 2,
    "axes.grid": False,
    "lines.linewidth": 5,
    "lines.markersize": 12,
    "lines.solid_capstyle": "round",
    "lines.dash_capstyle": "round",
    "xtick.major.width": 2,
    "ytick.major.width": 2,
    "legend.facecolor": "white",
    "legend.framealpha": 1,
    "legend.edgecolor": "#cccccc",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}
LOSS = "Knockout loss (pp)"
LAYER = r"Layer cutoff $\ell$"
TOKEN = r"Answer-token cutoff $\tau$"


def load_table(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        n = int(row["n"])
        applied = int(row.get("applied", "0"))
        row["n"] = n
        if "applied" in row:
            row["applied"] = applied
        for k in ("tau", "layer"):
            if row.get(k):
                row[k] = int(row[k])
        for k in ("estimate_pp", "low95_pp", "high95_pp"):
            row[k] = float(row[k])
        if not row["low95_pp"] <= row["estimate_pp"] <= row["high95_pp"]:
            raise ValueError(f"Inconsistent interval in {path}")
        if n <= 0 or not 0 <= applied <= n:
            raise ValueError(f"Inconsistent sample counts in {path}")
    return rows


def select(rows, **fields):
    return [r for r in rows if all(r[k] == v for k, v in fields.items())]


def curve(
    ax,
    rows,
    key,
    grid,
    color,
    marker,
    *,
    offset=0,
    label=None,
    linestyle="-",
    show_reach=False,
    markersize=12,
    alpha=0.10,
    zorder=2,
):
    rows = sorted(rows, key=lambda r: r[key])
    if [r[key] for r in rows] != list(grid):
        raise ValueError(f"Missing or duplicate {key} in profile {label}")
    x = np.array(grid) + offset
    y, lo, hi = ([r[k] for r in rows] for k in ("estimate_pp", "low95_pp", "high95_pp"))
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0, zorder=1)
    ax.plot(
        x,
        y,
        color=color,
        marker=None if show_reach else marker,
        ms=markersize,
        lw=5,
        label=label,
        ls=linestyle,
        zorder=zorder,
    )
    if show_reach:
        for pos, value, row in zip(x, y, rows):
            face = color if row["applied"] == row["n"] else "white"
            ax.plot(pos, value, marker, color=color, mfc=face, mew=3, zorder=3)


def response_format(rows):
    fig, axes = plt.subplots(1, 4, figsize=(32, 6.0), layout="constrained")
    direct_styles = [
        ("question", BLUE, "s", "Question processing"),
        ("header", RED, "^", "Assistant header"),
        ("decode", GRAY, "o", "Answer decoding"),
    ]
    cutoffs = [(1, 0.75, "s"), (32, 0.55, "^"), (64, 0.3, "D"), (128, 0, "v")]
    for task, caption, a, b, left, right, step in [
        ("synthetic", "Synthetic counting", "a", "b", axes[0], axes[1], 20),
        ("tallyqa", "TallyQA", "c", "d", axes[2], axes[3], 10),
    ]:
        right.sharey(left)
        for axis in (left, right):
            axis.axhline(0, color=GRAY, lw=1.5, ls=":", zorder=1)
            axis.set(yticks=[step * i for i in range(5)], ylim=(-5, 4 * step), xlabel=LAYER)
        left.set(title=f"({a}) Direct ({caption})", ylabel=LOSS, xticks=[0, 16, 32, 48, 60], xlim=(-2, 62))
        right.set(title=f"({b}) CoT ({caption})", xticks=[4, 16, 32, 48, 64], xlim=(2, 66))
        right.tick_params(labelleft=False)
        for arm, color, marker, label in direct_styles:
            data = select(rows, task=task, format="direct", row_group=arm)
            curve(
                left,
                data,
                "layer",
                range(0, 64, 4),
                color,
                marker,
                label=label,
                zorder=3 if arm == "question" else 2,
            )
        left.legend(loc="upper right", title="Access blocked during", title_fontsize=16, alignment="left")
        handles = []
        for tau, tint, marker in cutoffs:
            r, g, b = (v + (1 - v) * tint for v in mpl.colors.to_rgb(BLUE))
            color = (r, g, b)
            data = select(rows, task=task, format="cot", tau=tau)
            curve(right, data, "layer", range(4, 65, 4), color, marker, show_reach=True)
            handles.append(Line2D([], [], color=color, marker=marker, mew=3, label=str(tau)))
        right.legend(
            handles=handles,
            loc="upper right",
            ncol=2,
            columnspacing=1.0,
            handlelength=2.2,
            title=r"Token cutoff $\tau$",
            title_fontsize=16,
            alignment="left",
        )
    return fig


def description_type(rows):
    fig, axes = plt.subplots(1, 3, figsize=(24, 5.8), layout=ConstrainedLayoutEngine(h_pad=0.12))
    axes[1].sharey(axes[0])
    axes[1].tick_params(labelleft=False)
    styles = [("none", GRAY, "o"), ("complete", BLUE, "s"), ("partial", AMBER, "^"), ("unrelated", RED, "D")]
    panels = [
        ("single_turn", "allowed", "(a) Synthetic counting: single-turn"),
        ("follow_up", "allowed", "(b) Synthetic counting: follow-up"),
        ("gqa", "blocked", "(c) GQA"),
    ]
    for axis, (task, access, caption) in zip(axes, panels):
        axis.axhline(0, color="black", lw=1.5, zorder=1)
        for j, (label, color, marker) in enumerate(styles):
            subset = select(rows, task=task, description=label, access=access)
            curve(axis, subset, "tau", [0, 1, 32, 64, 128], color, marker, show_reach=True, offset=j - 1.5)
        top = 40 if task == "gqa" else 70
        axis.set(
            xticks=[0, 32, 64, 128],
            xlim=(-6, 134),
            yticks=range(0, top + 1, 10 if task == "gqa" else 20),
            ylim=(-12, top),
            xlabel=TOKEN,
            title=f"{caption}\n(question-time access: {access.capitalize()})",
        )
        if task != "follow_up":
            axis.set_ylabel(LOSS)
    handles = [Line2D([], [], color=c, marker=m, label=k.capitalize()) for k, c, m in styles]
    fig.legend(
        handles=handles, loc="outside lower center", ncol=4, handlelength=2.6, columnspacing=2, fontsize=18
    )
    return fig


def question_access(rows):
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    histories = [
        ("label_only", "Label-only", BLUE),
        ("attribute_stating", "Attribute-stating", AMBER),
        ("shape_only", "Shape-only", RED),
    ]
    styles = [("allowed", "-", "o"), ("blocked", (0, (1, 1.5)), "s")]
    ticks = [0, 8, 16, 24, 32, 64]
    axis.axhline(0, color="black", lw=1.5, zorder=1)
    for history, _, color in histories:
        for access, line, marker in styles:
            data = select(rows, history=history, access=access)
            curve(
                axis, data, "tau", ticks, color, marker, linestyle=line, markersize=10, alpha=0.12, zorder=3
            )
    axis.set(
        xticks=ticks,
        xlim=(-3, 67),
        ylim=(-8, 72),
        xlabel=TOKEN,
        ylabel=LOSS,
        title="Question-time image access × history",
    )
    handles = [Line2D([], [], color=c, label=label) for _, label, c in histories]
    handles.extend(
        Line2D([], [], color="black", lw=3, ls=ls, marker=m, ms=8, label=k.capitalize())
        for k, ls, m in styles
    )
    axis.legend(handles=handles, loc="upper right", ncol=2, columnspacing=1.0, fontsize=15)
    return fig


def attribute_expression(rows):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained", width_ratios=[1.2, 2.2])
    panels = [
        (["knockout"], ["Knockout"], LOSS, 35, 5),
        (
            ["lower_count", "higher_count"],
            ["KV swap\n(lower count)", "KV swap\n(higher count)"],
            "$\\Delta$ donor-answer\nrate (pp)",
            80,
            20,
        ),
    ]
    width = 0.36
    for axis, (names, labels, ylabel, top, step) in zip(axes, panels):
        axis.axhline(0, color="black", lw=1.5, zorder=4)
        x = np.arange(len(labels))
        for j, (stage, color) in enumerate([("before", BLUE), ("after", GRAY)]):
            values = []
            for name in names:
                (row,) = select(rows, stage=stage, intervention=name)
                values.append([row[k] for k in ("estimate_pp", "low95_pp", "high95_pp")])
            y, lo, hi = np.array(values).T
            pos = x + (j - 0.5) * width
            axis.bar(
                pos,
                y,
                width=width,
                color=color,
                edgecolor=color,
                linewidth=2,
                alpha=0.9,
                zorder=2,
                label=f"{stage.capitalize()} expression",
            )
            axis.errorbar(
                pos,
                y,
                yerr=np.stack([y - lo, hi - y]),
                fmt="none",
                ecolor="black",
                elinewidth=3,
                capsize=8,
                zorder=3,
            )
            # Keep the colored edge visible for effects of exactly zero.
            for p, value in zip(pos, y):
                if value == 0:
                    axis.plot(
                        [p - width / 2, p + width / 2],
                        [0, 0],
                        color=color,
                        lw=7,
                        solid_capstyle="butt",
                        zorder=5,
                    )
        axis.set(
            xticks=x,
            xticklabels=labels,
            xlim=(-0.6, len(x) - 0.4),
            ylim=(-0.06 * top, top),
            yticks=range(0, top + 1, step),
            ylabel=ylabel,
        )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    return fig


FIGURES = {3: response_format, 4: description_type, 5: question_access, 6: attribute_expression}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", choices=FIGURES, type=int)
    parser.add_argument("--format", choices=["png", "pdf"], default="pdf")
    args = parser.parse_args()
    plt.switch_backend("Agg")
    args.output.mkdir(parents=True, exist_ok=True)
    with plt.style.context("ggplot"), mpl.rc_context(STYLE):
        for number in [args.figure] if args.figure else FIGURES:
            rows = load_table(args.input / f"figure_{number}.csv")
            fig = FIGURES[number](rows)
            output = args.output / f"figure_{number}.{args.format}"
            fig.savefig(output, metadata={"CreationDate": None} if args.format == "pdf" else {})
            plt.close(fig)
            print(output)


if __name__ == "__main__":
    main()
