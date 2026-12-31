"""Figures 4 to 7 and S1 to S7, drawn from tables. No model and no photograph is needed.

    python figures/draw_result_figures.py                         from the numbers of the article (results/)
    python figures/draw_result_figures.py --scores work/scores    from your own run
S1, S2 and S4 Fig need the curves that step 7 writes, so they are drawn only from your own run.
The phone results are read from the folder "phones" (results/phones by default).
"""

import argparse
import json
import os
from glob import glob

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
from style import (BLUE, COLORS, GREEN, LABELS, MAIN_MODELS, PROPOSED, color, curve, interval_plot, legend_proposed_first,
                   model_names, plt, save)

HERE = os.path.dirname(os.path.abspath(__file__))
PHONES = ("Infinix Note 30 Pro", "Samsung Galaxy A50")
PHONE_MODELS = tuple(m for m in MAIN_MODELS if m != "rtdetr-l")
CLOSER_LOOK = tuple(COLORS)
MAIN_GROUP = "all people"


def log_ticks(axis, values):
    axis.set_xscale("log")
    axis.xaxis.set_major_locator(FixedLocator(values))
    axis.xaxis.set_major_formatter(FixedFormatter([f"{v:,}" for v in values]))
    axis.xaxis.set_minor_locator(NullLocator())


def read_phones(folder, step):
    """Phone name -> list of results."""
    found = {}
    for path in glob(os.path.join(folder, f"result_{step}_*.json")):
        with open(path, encoding="utf-8") as handle:
            content = json.load(handle)
        found[content["phone"].get("name", content["phone"]["model"])] = content["result"]
    return {name: found[name] for name in sorted(found, key=lambda n: PHONES.index(n) if n in PHONES else 9)}


def figure4(scores, phones, out):
    """Accuracy against model size and against time on the first phone."""
    accuracy = pd.read_csv(f"{scores}/locked_map50.csv").query("group == @MAIN_GROUP").set_index("model")
    size = pd.read_csv(f"{scores}/server_time.csv").set_index("model").parameters / 1e6
    phone, results = next(iter(read_phones(phones, "speed").items()))
    time = {r["model"]: r["ms"] for r in results if r["threads"] == 4}
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    titles = ("Parameters, millions (log scale)", f"Time for one photograph on the {phone}, 4 threads, ms (log scale)")
    small_yolos = ("yolo11n", "yolov8n", "yolo26n", "yolo12n")
    for axis, x, title, ticks in zip(axes, (size.to_dict(), time), titles, ([0.5, 1, 2, 5, 10, 30], [30, 50, 100, 200, 400])):
        for model in x:
            row = accuracy.loc[model]
            axis.errorbar(x[model], row.map50, yerr=[[row.map50 - row.low], [row.high - row.map50]], fmt="o", ms=8,
                          color=color(model), elinewidth=1, mec="white", mew=1, zorder=5 if model in COLORS else 3)
        log_ticks(axis, ticks)
        axis.set_xlabel(title)
        axis.margins(x=0.16)
        axis.set_ylim(0.659, 0.925)
        near = sorted(small_yolos, key=lambda m: -x[m])               # four close points: names in a list with thin lines
        side = max(x[m] for m in near) * (1.38 if axis is axes[0] else 1.22)
        for k, model in enumerate(near):
            axis.annotate(LABELS[model], (x[model], accuracy.map50[model]), xytext=(side, 0.834 - 0.0125 * k), fontsize=7.5,
                          va="center", arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.6, shrinkA=1, shrinkB=4, relpos=(0, 0.5)))
        axis.annotate(LABELS[PROPOSED], (x[PROPOSED], accuracy.high[PROPOSED]), xytext=(-8, 4), textcoords="offset points", fontsize=7.5)
        for model in ("ssdlite", "yolov8s", "rtdetr-l"):
            if model in x:
                left = model == "rtdetr-l" or (model == "yolov8s" and axis is axes[1])
                axis.annotate(LABELS[model], (x[model], accuracy.map50[model]), xytext=(-8 if left else 8, -3),
                              ha="right" if left else "left", textcoords="offset points", fontsize=7.5)
    axes[0].set_ylabel("mAP50 (95% CI)")
    figure.tight_layout()
    save(figure, out, "fig4_accuracy_size_time")


def figure5a(scores, out):
    """mAP50 by the phone that took the photographs."""
    table = pd.read_csv(f"{scores}/by_phone.csv")
    names = {"Not recorded (main part)": "Not recorded, main part\n(used in training)", "Galaxy A23": "Galaxy A23\n(used in training)",
             "Galaxy A04": "Galaxy A04\n(never in training)", "Galaxy Note20 Ultra": "Galaxy Note20 Ultra\n(never in training)"}
    figure, axes = plt.subplots(1, 4, figsize=(8.6, 3.3), sharey=True, sharex=True)
    for axis, (phone, rows) in zip(axes, table.groupby("phone", sort=False)):
        interval_plot(axis, rows)
        axis.set_title(f"{names[phone]}\n{rows.people.iloc[0]} people, {rows.photographs.iloc[0]} photographs", fontsize=8, loc="left")
    model_names(axes[0])
    figure.supxlabel("mAP50 (95% CI)", fontsize=9)
    figure.tight_layout()
    save(figure, out, "fig5a_by_phone")


def figure5b(phones, out):
    """Time and peak memory on the two phones. On the log scale, equal distances are equal ratios."""
    speed = {name: {(r["model"], r["threads"]): r for r in results} for name, results in read_phones(phones, "speed").items()}
    first = next(iter(speed.values()))
    order = sorted(PHONE_MODELS, key=lambda m: -first[m, 4]["ms"])
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 4.9), sharey=True, gridspec_kw=dict(width_ratios=[2.1, 1]))
    style = list(zip(speed, ("o", "s"), (0.2, -0.2)))
    for k, model in enumerate(order):
        if k:
            for axis in axes:
                axis.axhline(k - 0.5, color="#e3e3e3", lw=0.8, zorder=0)
        for phone, marker, shift in style:
            four, one = speed[phone][model, 4]["ms"], speed[phone][model, 1]["ms"]
            memory, y, c = speed[phone][model, 4]["peak_memory_mb"], k + shift, color(model)
            axes[0].plot([four, one], [y, y], color=c, lw=1.4, zorder=2)
            axes[0].plot(four, y, marker, ms=7, color=c, mec="white", mew=0.8, zorder=3)
            axes[0].plot(one, y, marker, ms=6.5, color="white", mec=c, mew=1.5, zorder=3)
            text = dict(textcoords="offset points", va="center", fontsize=7.5)
            axes[0].annotate(f"{four:.1f}", (four, y), xytext=(-7, 0), ha="right", **text)
            axes[0].annotate(f"{one:.1f}", (one, y), xytext=(7, 0), ha="left", color="#555555", **text)
            axes[1].plot([0, memory], [y, y], color=c, lw=1.4, zorder=2)
            axes[1].plot(memory, y, marker, ms=7, color=c, mec="white", mew=0.8, zorder=3)
            axes[1].annotate(f"{memory:.1f}", (memory, y), xytext=(7, 0), **text)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([LABELS[m] for m in order])
    for axis in axes:
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="y", visible=False)
    axes[0].set_ylim(-0.55, len(order) - 0.45)
    log_ticks(axes[0], [30, 100, 300, 1000, 3000])
    axes[0].set_xlim(22, 3600)
    axes[1].set_xlim(0, 185)
    axes[0].set_xlabel("Time for one photograph, ms (log scale)")
    axes[1].set_xlabel("Peak memory of the test program,\nMB (4 threads)")
    handles = [Line2D([], [], marker=marker, ls="", ms=6.5, color="#666666" if full else "white", mec="#666666", mew=1.3,
                      label=f"{phone}, {'4 threads' if full else '1 thread'}") for phone, marker, _ in style for full in (True, False)]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 0.985), ncol=4, fontsize=8, handletextpad=0.3, columnspacing=1.4)
    figure.tight_layout()
    save(figure, out, "fig5b_phone_speed")


def figure6(scores, out):
    """LiteCariesNet minus each other model, on the same people."""
    table = pd.read_csv(f"{scores}/locked_differences.csv").query("group == @MAIN_GROUP")
    titles = dict(map50="mAP50", auc="AUC per person", specificity="People without marked caries, not referred")
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
    for axis, (measure, title) in zip(axes, titles.items()):
        interval_plot(axis, table[table.measure == measure], "difference", "s", lambda model: BLUE, MAIN_MODELS[1:])
        axis.axvline(0, color="#666666", lw=1)
        axis.set_title(title, fontsize=9.5, loc="left")
        axis.set_xlabel("LiteCariesNet minus the other model")
    model_names(axes[0], MAIN_MODELS[1:])
    figure.tight_layout()
    save(figure, out, "fig6_forest")


def figure7(scores, out):
    """The three answers, first training of every model."""
    table = pd.read_csv(f"{scores}/locked_three_answers.csv").query("group == @MAIN_GROUP and start == 0").set_index("model")
    answers = (("see a dentist", "See a dentist", BLUE), ("not sure", "Not sure", "#cfcfcf"), ("no visible caries", "No visible caries", GREEN))
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for axis, (group, title) in zip(axes, (("caries", "People with marked caries"), ("no caries", "People without marked caries"))):
        people = int(table.loc[PROPOSED, [f"{group}: {a}" for a, _, _ in answers]].sum())
        for k, model in enumerate(MAIN_MODELS[::-1]):
            start = 0
            for name, label, c in answers:
                count = int(table.loc[model, f"{group}: {name}"])
                width = 100 * count / people
                axis.barh(k, width, left=start, color=c, height=0.62, edgecolor="white", linewidth=1.5, label=label if k == 0 else None)
                if count:
                    axis.text(start + width / 2, k, str(count), ha="center", va="center", fontsize=8 if width > 4 else 6.5,
                              color="white" if c == BLUE else "#191919")
                start += width
        axis.set_title(f"{title} (n = {people})", fontsize=9.5, loc="left")
        axis.set_xlabel("Share of people, %")
        axis.set_xlim(0, 100)
        axis.grid(axis="y", visible=False)
    model_names(axes[0])
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    figure.tight_layout()
    save(figure, out, "fig7_three_answers")


def figure_s1(scores, out):
    """Receiver operating characteristic per person, and precision against recall of the detections."""
    table = pd.read_csv(f"{scores}/roc_precision_recall.csv")
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    band = table[table.curve == "roc_band"]
    axes[0].fill_between(band.x, band.low, band.high, color=BLUE, alpha=0.12, lw=0)
    for model in MAIN_MODELS[::-1]:
        roc = table[(table.curve == "roc") & (table.model == model)]
        if len(roc):
            area = roc.iloc[0]
            name = f"{LABELS[model]}: {area.auc:.2f} ({area.auc_low:.2f} to {area.auc_high:.2f})"
            curve(axes[0], model, roc.x, roc.y, label=name, drawstyle="steps-post")
            detections = table[(table.curve == "precision_recall") & (table.model == model)]
            curve(axes[1], model, detections.x, detections.y)
    axes[0].plot([0, 1], [0, 1], color="#cccccc", lw=1)
    axes[0].set_xlabel("People without marked caries who score above the cut-off")
    axes[0].set_ylabel("People with marked caries who score above it")
    legend_proposed_first(axes[0], fontsize=6.8, title="AUC per person (95% CI)", title_fontsize=7, loc="lower right")
    axes[1].set_xlabel("Caries boxes found (recall)")
    axes[1].set_ylabel("Detections that are right (precision)")
    axes[1].set_ylim(0, 1.02)
    legend_proposed_first(axes[1], fontsize=7, loc="lower left")
    figure.tight_layout()
    save(figure, out, "figS1_roc_precision_recall")


def figure_s2(scores, out):
    """Caries boxes found against false detections per photograph."""
    table = pd.read_csv(f"{scores}/found_against_false.csv")
    figure, axis = plt.subplots(figsize=(5.8, 4.4))
    for model in MAIN_MODELS[::-1]:
        rows = table[table.model == model]
        if model == PROPOSED:
            axis.fill_between(rows.false_per_photograph, rows.low, rows.high, color=BLUE, alpha=0.12, lw=0)
        curve(axis, model, rows.false_per_photograph, rows.found)
    log_ticks(axis, [0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 4])
    axis.set_xlabel("False detections per photograph (log scale)")
    axis.set_ylabel("Share of caries boxes found")
    axis.set_ylim(0, 1)
    legend_proposed_first(axis, fontsize=7.5, loc="lower right")
    figure.tight_layout()
    save(figure, out, "figS2_froc")


def figure_s4(scores, out):
    """Decision curves."""
    table = pd.read_csv(f"{scores}/net_benefit.csv")
    titles = {"as in the locked test": "As in the locked test", "assumed share": "If half of the people had caries (assumed)"}
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 4))
    for axis, (panel, title) in zip(axes, titles.items()):
        for model in MAIN_MODELS[::-1]:
            rows = table[(table.panel == panel) & (table.model == model)]
            curve(axis, model, rows.threshold, rows.net_benefit)
        everyone = table[(table.panel == panel) & (table.model == "refer everyone")]
        axis.plot(everyone.threshold, everyone.net_benefit, color="#191919", lw=1.2, ls=(0, (1, 1)), label="Refer everyone")
        axis.axhline(0, color="#191919", lw=1.2, label="Refer no one")
        axis.set_ylim(-0.05, table[table.panel == panel].net_benefit.max() * 1.08)
        axis.set_title(title, fontsize=9.5, loc="left")
        axis.set_xlabel("Probability of caries from which a visit is worth it")
    axes[0].set_ylabel("Net benefit")
    axes[0].legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 0.09))
    figure.tight_layout()
    save(figure, out, "figS4_decision_curve")


def figure_s3(scores, out):
    """Calibration of the scores of detections and of people."""
    table = pd.read_csv(f"{scores}/calibration.csv")
    panels = (("detection", "Raw score of the detection", "Share of detections that are right", "Detections (raw score, nothing fitted)"),
              ("person", "Predicted probability of caries", "Share of people with marked caries", "People (probability learned on the development people)"))
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    for axis, (level, x, y, title) in zip(axes, panels):
        axis.plot([0, 1], [0, 1], color="#bdbdbd", lw=1)
        for model in CLOSER_LOOK:
            rows = table[(table.level == level) & (table.model == model)]
            axis.errorbar(rows.predicted, rows.observed, yerr=[rows.observed - rows.low, rows.high - rows.observed], color=color(model),
                          marker="o", ms=6, lw=2 if model == PROPOSED else 1.5, elinewidth=0.9, mec="white", mew=0.8, label=LABELS[model])
        axis.set_xlabel(x)
        axis.set_ylabel(y)
        axis.set_title(title, fontsize=9.5, loc="left")
        axis.set_ylim(0, 1.03)
    axes[0].legend(loc="upper left")
    figure.tight_layout()
    save(figure, out, "figS3_calibration")


def figure_s5(scores, out):
    """Share of the caries boxes found by box size."""
    table = pd.read_csv(f"{scores}/found_by_box_size.csv")
    low, high = sorted(table.from_pixels.unique())[1:]
    labels = [f"Small\n(under {low:.0f} px)", f"Middle\n({low:.0f} to {high:.0f} px)", f"Large\n(over {high:.0f} px)"]
    figure, axis = plt.subplots(figsize=(6.6, 4))
    for k, model in enumerate(CLOSER_LOOK):
        rows = table[table.model == model].set_index("size").loc[["small", "middle", "large"]]
        x = np.arange(3) + (k - 1) * 0.27
        axis.bar(x, rows.found, width=0.25, color=color(model), label=LABELS[model], error_kw=dict(lw=1, ecolor="#444444"),
                 yerr=[rows.found - rows.low, rows.high - rows.found])
        for a, value in zip(x, rows.found):
            axis.text(a, 0.02, f"{value:.2f}", ha="center", fontsize=7.5, color="white" if k == 0 else "#191919")
    axis.set_xticks(range(3))
    axis.set_xticklabels(labels)
    axis.set_ylabel("Share of caries boxes found")
    axis.set_ylim(0, 1.05)
    axis.grid(axis="x", visible=False)
    axis.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    figure.tight_layout()
    save(figure, out, "figS5_box_size")


def figure_s6(scores, out):
    """With and without the mark of a cheek retractor."""
    table = pd.read_csv(f"{scores}/locked_map50.csv")
    panels = ((MAIN_GROUP, "Not marked as taken with a retractor"), ("all people, with a cheek retractor", "With a cheek retractor"))
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.7), sharey=True, sharex=True)
    for axis, (group, title) in zip(axes, panels):
        rows = table[table.group == group]
        interval_plot(axis, rows)
        axis.set_title(f"{title}:\n{rows.people.iloc[0]} people, {rows.photographs.iloc[0]:,} photographs", fontsize=9.5, loc="left")
    model_names(axes[0])
    figure.supxlabel("mAP50 (95% CI)", fontsize=9)
    figure.tight_layout()
    save(figure, out, "figS6_retractor")


def first_and_last_minute(series):
    """Median time of the points in the first and in the last 60 seconds."""
    first = [ms for second, ms, _ in series if second <= 60]
    last = [ms for second, ms, _ in series if second > series[-1][0] - 60]
    return float(np.median(first)), float(np.median(last))


def figure_s7(phones, out):
    """Five minutes of continuous use: time (top) and battery temperature (bottom)."""
    results = read_phones(phones, "steady")
    figure, axes = plt.subplots(2, len(results), figsize=(4.9 * len(results), 6.2), sharey="row", sharex=True, squeeze=False,
                                gridspec_kw=dict(height_ratios=[1.45, 1]))
    for column, (phone, runs) in zip(axes.T, results.items()):
        for run in runs:
            second, ms, battery = zip(*run["series"])
            first, last = first_and_last_minute(run["series"])
            look = dict(color=color(run["model"]), lw=1.8, marker="o", ms=5 if run["model"] == "yolov8s" else 3, mec="white", mew=0.4)
            column[0].plot(second, [100 * (v / first - 1) for v in ms], label=f"{LABELS[run['model']]}: {first:.1f} to {last:.1f} ms", **look)
            column[1].plot(second, battery, label=f"{LABELS[run['model']]}: {battery[0]:.1f} to {battery[-1]:.1f} °C", **look)
        column[0].set_title(phone, fontsize=9.5, loc="left")
        column[0].axhline(0, color="#999999", lw=0.8, zorder=1)
        column[0].legend(loc="upper left", fontsize=8, title="Median of the first and of the last minute", title_fontsize=8, alignment="left")
        column[1].legend(loc="lower left", fontsize=8, title="First and last reading; the models ran one after another", title_fontsize=8, alignment="left")
        column[1].set_xlabel("Seconds of continuous use, 4 threads")
        column[0].set_xlim(0, 345)
        column[0].set_ylim(-8, 92)
        column[1].set_ylim(20, 45)
    axes[0, 0].set_ylabel("Slower than in the first minute, %")
    axes[1, 0].set_ylabel("Battery temperature, °C")
    figure.tight_layout()
    save(figure, out, "figS7_steady_use")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", default=os.path.join(HERE, "..", "results"))
    parser.add_argument("--phones", default=os.path.join(HERE, "..", "results", "phones"))
    parser.add_argument("--out", default=os.path.join("work", "figures"))
    a = parser.parse_args()
    figure4(a.scores, a.phones, a.out)
    figure5a(a.scores, a.out)
    figure5b(a.phones, a.out)
    figure6(a.scores, a.out)
    figure7(a.scores, a.out)
    figure_s3(a.scores, a.out)
    figure_s5(a.scores, a.out)
    figure_s6(a.scores, a.out)
    figure_s7(a.phones, a.out)
    for draw, table in ((figure_s1, "roc_precision_recall"), (figure_s2, "found_against_false"), (figure_s4, "net_benefit")):
        if os.path.exists(os.path.join(a.scores, table + ".csv")):
            draw(a.scores, a.out)
