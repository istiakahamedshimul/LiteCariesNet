"""Colors, names and saving, shared by all figures."""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from litecariesnet.models import LABELS, MAIN_MODELS, PROPOSED  # noqa: E402,F401

BLUE, ORANGE, GREEN, GRAY = "#257de0", "#f47230", "#00b894", "#a6a6a6"
COLORS = {"litecariesnet": BLUE, "yolo11n": ORANGE, "yolov8s": GREEN}              # the other models are gray
LINES = {"yolov8n": "-", "yolo26n": "--", "yolo12n": ":", "ssdlite": "-.", "rtdetr-l": (0, (6, 2, 1, 2))}

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
    "axes.labelcolor": "#191919", "xtick.color": "#444444", "ytick.color": "#444444", "axes.grid": True,
    "grid.color": "#ececec", "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})


def color(model):
    return COLORS.get(model, GRAY)


def save(figure, folder, name):
    os.makedirs(folder, exist_ok=True)
    for ending in ("pdf", "png"):
        figure.savefig(os.path.join(folder, f"{name}.{ending}"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("saved", name)


def interval_plot(axis, table, value="map50", marker="o", colors=color, order=MAIN_MODELS):
    """One line per model: the value and its 95% confidence interval."""
    rows = table.set_index("model")
    for height, model in enumerate(order[::-1]):
        row = rows.loc[model]
        axis.errorbar(row[value], height, xerr=[[row[value] - row.low], [row.high - row[value]]], fmt=marker,
                      ms=7 if model in COLORS else 5.5, color=colors(model), elinewidth=1.6, mec="white", mew=0.8)
    axis.grid(axis="y", visible=False)


def model_names(axis, order=MAIN_MODELS):
    axis.set_yticks(range(len(order)))
    axis.set_yticklabels([LABELS[m] for m in order[::-1]])


def curve(axis, model, x, y, **options):
    width = 2.2 if model == PROPOSED else 1.7 if model in COLORS else 1.1
    height = 4 if model == PROPOSED else 3 if model in COLORS else 2
    options.setdefault("label", LABELS[model])
    axis.plot(x, y, color=color(model), lw=width, ls=LINES.get(model, "-"), zorder=height, **options)


def legend_proposed_first(axis, **options):
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(handles[::-1], labels[::-1], **options)
