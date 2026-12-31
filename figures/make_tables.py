"""Tables of the article with results (2, 4 to 7, S3 to S9), written as Markdown files.

    python figures/make_tables.py                         from the numbers of the article (results/)
    python figures/make_tables.py --scores work/scores    from your own run
A table is skipped if a file it needs is not there.
"""

import argparse
import os

import numpy as np
import pandas as pd
from draw_result_figures import HERE, PHONE_MODELS, first_and_last_minute, read_phones
from style import LABELS, MAIN_MODELS, PROPOSED

MAIN_GROUP = "all people"
SEEN, UNSEEN = "new people, phones used in training", "new people, unseen phones"
ANSWERS = ["caries: see a dentist", "caries: not sure", "caries: no visible caries",
           "no caries: see a dentist", "no caries: not sure", "no caries: no visible caries"]


def ci(row, value="map50", low="low", high="high"):
    return f"{row[value]:.3f} ({row[low]:.3f} to {row[high]:.3f})"


def signed(row, value="difference", low="low", high="high"):
    return f"{row[value]:+.3f} ({row[low]:+.3f} to {row[high]:+.3f})"


class Numbers:
    def __init__(self, scores, phones):
        self.scores, self.phones = scores, phones

    def __call__(self, name, **choose):
        table = pd.read_csv(os.path.join(self.scores, name + ".csv"))
        for column, value in choose.items():
            table = table[table[column] == value]
        return table


def table_2(read):
    table = read("dataset_and_split")
    return table.rename(columns=lambda c: c.replace("_", " "))


def table_4(read):
    accuracy, difference = read("locked_map50", group=MAIN_GROUP), read("locked_differences", group=MAIN_GROUP, measure="map50")
    accuracy, difference = accuracy.set_index("model"), difference.set_index("model")
    files, server = read("android_files").set_index("name"), read("server_time").set_index("model")
    return pd.DataFrame([{
        "Model": LABELS[m], "Parameters, millions": f"{server.parameters[m] / 1e6:.2f}",
        "Android file, MB": f"{files.megabytes[m]:.2f}" if m in files.index else "",
        "mAP50 (95% CI)": ci(accuracy.loc[m]),
        "LiteCariesNet minus this model (95% CI)": signed(difference.loc[m]) if m in difference.index else "",
        "Time on one server core, ms": f"{server.milliseconds[m]:,.0f}"} for m in accuracy.index])


def table_5(read):
    single, groups = read("by_phone"), read("locked_map50")
    columns = [(phone, rows.set_index("model")) for phone, rows in single.groupby("phone", sort=False)]
    columns += [("Phones in training, together", groups[groups.group == SEEN].set_index("model")),
                ("Phones never in training, together", groups[groups.group == UNSEEN].set_index("model"))]
    first = {"Model": "People (without marked caries)"}
    second = {"Model": "Photographs"}
    for name, rows in columns:
        first[name], second[name] = f"{rows.people.iloc[0]} ({rows.without_caries.iloc[0]})", str(rows.photographs.iloc[0])
    return pd.DataFrame([first, second] + [{"Model": LABELS[m], **{name: ci(rows.loc[m]) for name, rows in columns}}
                                           for m in MAIN_MODELS if m in columns[0][1].index])


def table_6(read):
    files, rows = read("android_files").set_index("name"), []
    for phone, results in read_phones(read.phones, "speed").items():
        speed = {(r["model"], r["threads"]): r for r in results}
        ours = speed[PROPOSED, 4]["ms"]
        for m in PHONE_MODELS:
            four = speed[m, 4]
            rows.append({"Phone": phone, "Model": LABELS[m], "File size, MB": f"{files.megabytes[m]:.2f}",
                         "mAP50, same file on the server": f"{files.map50_locked[m]:.3f}",
                         "Time, 1 thread, ms": speed[m, 1]["ms"], "Time, 4 threads, ms": four["ms"],
                         "Faster by": "" if m == PROPOSED else f"{four['ms'] / ours:.1f}x",
                         "Slowest 5% above, 4 threads, ms": f"{four['ms_slowest_5_percent']:.1f}",
                         "Peak memory, 4 threads, MB": f"{four['peak_memory_mb']:.1f}"})
    return pd.DataFrame(rows)


def three_answers(read, group):
    rows = []
    for model, runs in read("locked_three_answers", group=group).groupby("model", sort=False):
        cells = {a: str(runs[a].iloc[0]) if len(runs) == 1 else f"{runs[a].mean():.1f} ({runs[a].min()} to {runs[a].max()})" for a in ANSWERS}
        rows.append({"Model": LABELS[model], **cells})
    return pd.DataFrame(rows)


def table_7(read):
    return three_answers(read, MAIN_GROUP)


def table_s3(read):
    table, rows = read("development_map50"), []
    for model, runs in table.groupby("model", sort=False):
        runs = runs.set_index("start")
        first = runs.loc[0]
        rows.append({"Model": LABELS[model], "mAP50, first start (95% CI)": ci(first),
                     **{name: f"{runs.map50[s]:.3f}" if s in runs.index else "" for s, name in ((1, "Second start"), (2, "Third start"))},
                     "LiteCariesNet minus this model (95% CI)":
                         "" if model == PROPOSED else signed(first, "difference", "difference_low", "difference_high")})
    return pd.DataFrame(rows)


def table_s4(read):
    table = read("published_split")
    return table.assign(**{"mAP50 (95% CI)": table.apply(ci, axis=1)}).drop(columns=["map50", "low", "high"])


def table_s5(read):
    table = read("design_variants")
    return table.assign(**{"difference (95% CI)": table.apply(signed, axis=1)}).drop(columns=["difference", "low", "high"])


def table_s6(read):
    table, rows = read("locked_two_answers", group=MAIN_GROUP), []
    for model, values in table.groupby("model", sort=False):
        values = values.set_index("measure")
        rows.append({"Model": LABELS[model], **{f"{name} (95% CI)": ci(values.loc[m], "value") for m, name in
                                                (("auc", "AUC"), ("sensitivity", "Sensitivity"), ("specificity", "Specificity"))}})
    return pd.DataFrame(rows)


def table_s7(read):
    return three_answers(read, UNSEEN)


def table_s8(read):
    plain, retractor = (read("locked_map50", group=g).set_index("model") for g in (MAIN_GROUP, "all people, with a cheek retractor"))
    return pd.DataFrame([{"Model": LABELS[m], "Without the mark": ci(plain.loc[m]), "With a retractor": ci(retractor.loc[m])}
                         for m in plain.index])


def table_s9(read):
    rows = []
    for phone, runs in read_phones(read.phones, "steady").items():
        for run in runs:
            second, ms, battery = (np.array(v) for v in zip(*run["series"]))
            first, last = first_and_last_minute(run["series"])
            slowest = len(ms) - 1 - ms[::-1].argmax()                    # the last one, if several are equally slow
            rows.append({"Phone": phone, "Model": LABELS[run["model"]], "First minute, ms": f"{first:.1f}", "Last minute, ms": f"{last:.1f}",
                         "Change": f"{100 * (last / first - 1):+.1f}%", "Slowest point, ms": f"{ms[slowest]:.1f} (at {second[slowest]} s)",
                         "Battery at the start, °C": battery[0], "Battery at the end, °C": battery[-1]})
    return pd.DataFrame(rows)


TABLES = {"table2_dataset_and_split": table_2, "table4_locked_test": table_4, "table5_by_phone": table_5, "table6_phones": table_6,
          "table7_three_answers": table_7, "tableS3_development": table_s3, "tableS4_published_split": table_s4,
          "tableS5_design_ideas": table_s5, "tableS6_two_answers": table_s6, "tableS7_unseen_phones": table_s7,
          "tableS8_retractor": table_s8, "tableS9_steady_use": table_s9}


def as_markdown(table):
    lines = [table.columns, ["---"] * len(table.columns), *table.astype(str).values]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", default=os.path.join(HERE, "..", "results"))
    parser.add_argument("--phones", default=os.path.join(HERE, "..", "results", "phones"))
    parser.add_argument("--out", default=os.path.join("work", "tables_of_the_article"))
    arguments = parser.parse_args()
    os.makedirs(arguments.out, exist_ok=True)
    numbers = Numbers(arguments.scores, arguments.phones)
    for name, make in TABLES.items():
        try:
            text = as_markdown(make(numbers))
        except FileNotFoundError as missing:
            print("skipped", name, "- not there:", os.path.basename(missing.filename))
            continue
        with open(os.path.join(arguments.out, name + ".md"), "w", encoding="utf-8") as handle:
            handle.write(text)
        print("saved", name)
