"""Step 10. The design ideas that were tested and left out (S5 Table). Development people only.

    python scripts/10_design_variants.py --round 1      own reference and fine layer      2 parts, 2,500 steps
    python scripts/10_design_variants.py --round 2      attention, LiteCariesNet, teacher 2 parts, 2,500 steps
    python scripts/10_design_variants.py --round 3      look-alikes, more healthy people  4 parts, 2,500 steps
    python scripts/10_design_variants.py --round full   larger version, own reference     4 parts, 5,000 steps

Rounds 1 and 2 used the first list of people. Make it in a separate work folder first:
    python scripts/02_people_and_split.py --first-list --work work_first_list
    python scripts/10_design_variants.py --round 1 --work work_first_list
The two YOLO11n rows of round 1 need Ultralytics 8.3.40, all other models 8.4.265.
"""

import argparse
import os

import numpy as np
import pandas as pd

import _start  # noqa: F401
from litecariesnet.folders import add_folder_arguments, folders_from
from litecariesnet.jobs import load_predictions, run_jobs
from litecariesnet.scoring import PhotoSet, interval, overlap
from litecariesnet.settings import PARTS, TrainingSettings, random_start
from litecariesnet.study_data import load_study_data
from litecariesnet.training import predict, split_training_people, train

ROUNDS = {                              # parts used, short training, models, comparisons (idea, partner)
    "1": (2, True, ("large", "large-own", "large-fine", "large-fine-own", "yolo11n-plain", "yolo11n-own"),
          (("large-own", "large"), ("large-fine", "large"), ("large-fine-own", "large-fine"), ("yolo11n-own", "yolo11n-plain"))),
    "2": (2, True, ("yolov8s", "large", "large-attention", "litecariesnet", "litecariesnet-own", "large+distill",
                    "litecariesnet+distill"),
          (("large-attention", "large"), ("litecariesnet", "large"), ("litecariesnet-own", "litecariesnet"),
           ("large+distill", "large"), ("litecariesnet+distill", "litecariesnet"))),
    "3": (4, True, ("litecariesnet", "litecariesnet+lookalike", "litecariesnet+balance", "yolo11n", "yolo11n+lookalike",
                    "large", "large+lookalike"),
          (("litecariesnet+lookalike", "litecariesnet"), ("litecariesnet+balance", "litecariesnet"),
           ("yolo11n+lookalike", "yolo11n"), ("large+lookalike", "large"))),
    "full": (4, False, ("litecariesnet", "large", "litecariesnet-own"),
             (("large", "litecariesnet"), ("litecariesnet-own", "litecariesnet"))),
}
WEAKEST_MARK = 0.1
MARK_COLUMNS = ["row", "person", "score", "box", "overlap", "boxes_here", "boxes_other_visit"]


def find_lookalikes(data, part, settings, downloads, model="large"):
    """Detections on training people of `part`, made by a model that was trained on the other half of these people."""
    training_people, _ = split_training_people(data, part)
    boxes = data.photos.groupby("person").boxes.sum()[training_people]
    generator, halves = np.random.default_rng(77 + part), [[], []]
    for group in (boxes[boxes > 0].index, boxes[boxes == 0].index):
        order = list(generator.permutation(group.to_numpy(object)))
        halves[0] += order[::2]
        halves[1] += order[1::2]
    count = {key: n for key, n in zip(zip(data.person, data.view, data.with_retractor), data.box_count)}
    rows = []
    for half in (0, 1):
        net, _ = train(data, model, part, random_start(part) + 50 + half, settings, downloads, people=halves[half])
        for i, (scores, found) in predict(net, data, np.where(np.isin(data.person, halves[1 - half]))[0]).items():
            other = count.get((data.person[i], data.view[i], not data.with_retractor[i]), 0)
            for score, box in zip(scores, found):
                if score >= WEAKEST_MARK:
                    share = float(overlap(box, data.boxes[i]).max()) if data.box_count[i] else 0.0
                    rows.append(dict(row=i, person=data.person[i], score=float(score), box=box.astype("float32"),
                                     overlap=share, boxes_here=data.box_count[i], boxes_other_visit=other))
    return pd.DataFrame(rows, columns=MARK_COLUMNS)


def compare(data, folder, parts, models, pairs, samples=1000):
    from importlib import import_module
    analysis = import_module("04_analyze_development")
    predictions = {m: [load_predictions(folder, m, p)["test"] for p in range(parts)] for m in models}
    draws = analysis.cross_validated_map50(data, predictions, parts, samples=samples)
    people = len({p for part in range(parts) for p in PhotoSet(data, data.rows(part, False), samples=1).people})
    rows = []
    for idea, partner in pairs:
        difference, low, high = interval(draws[idea] - draws[partner])
        rows.append(dict(idea=idea, partner=partner, map50_without=draws[partner][0], map50_with=draws[idea][0],
                         difference=difference, low=low, high=high, people=people))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_folder_arguments(parser)
    parser.add_argument("--round", choices=list(ROUNDS), required=True)
    arguments = parser.parse_args()
    folders = folders_from(arguments).make("designs", "scores")
    parts, short, models, pairs = ROUNDS[arguments.round]
    out = os.path.join(folders.designs, "round_" + arguments.round)
    os.makedirs(out, exist_ok=True)
    data = load_study_data(folders, include_locked=False)
    if arguments.round == "3":
        for part in range(PARTS):
            path = os.path.join(out, f"lookalike_marks_part{part}.pkl")
            if not os.path.exists(path):
                find_lookalikes(data, part, TrainingSettings.short(), folders.downloads).to_pickle(path)
    extra = ["--data", folders.data, "--work", folders.work] + (["--short"] if short else [])
    ordered = sorted(models, key=lambda m: m != "yolov8s")            # the teacher must be ready before its students
    for group in ([m for m in ordered if "+distill" not in m], [m for m in ordered if "+distill" in m]):
        run_jobs([(model, part, 0) for model in group for part in range(parts)], extra, out)
    table = compare(data, out, parts, models, pairs)
    table.to_csv(f"{folders.scores}/design_round_{arguments.round}.csv", index=False)
    print(table.round(3).to_string())
