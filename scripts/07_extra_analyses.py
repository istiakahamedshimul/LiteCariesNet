"""Step 7. Further analyses of the first final training of every model, and the time on one processor core.

Everything that needs a choice (score from which a mark is shown, size groups, probability model) uses development
people only. Writes the numbers behind the figures to work/scores:
    server_time.csv (Fig 4, Table 4)          by_phone.csv (Fig 5A, Table 5)       roc_precision_recall.csv (S1 Fig)
    found_against_false.csv (S2 Fig)          calibration.csv (S3 Fig)             net_benefit.csv (S4 Fig)
    found_by_box_size.csv (S5 Fig)            example_photographs.csv (Fig 8)      shown_from_score.json
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

import _start  # noqa: F401
from litecariesnet.folders import add_folder_arguments, folders_from
from litecariesnet.jobs import is_done, load_predictions
from litecariesnet.model import parameter_count
from litecariesnet.models import MAIN_MODELS, PROPOSED, make_model
from litecariesnet.person_answer import score_people
from litecariesnet.scoring import PhotoSet, auc, interval, match_detections, match_photo
from litecariesnet.settings import IMAGE_HEIGHT, IMAGE_WIDTH, LOCKED_PART, PARTS, SEED
from litecariesnet.study_data import load_study_data

CLOSER_LOOK = ("litecariesnet", "yolo11n", "yolov8s")      # the three models in S3 and S5 Fig
PHONES = {"": "Not recorded (main part)", "SM-A235F": "Galaxy A23", "SM-A045F": "Galaxy A04", "SM-N985F": "Galaxy Note20 Ultra"}
ASSUMED_SHARE = 0.5


# ---- Choices made on the development people ---------------------------------------------------
def best_f1_score(data, predictions, rows):
    """The score from which marks are shown: best balance of precision and recall on the development people."""
    matched = match_detections({i: predictions[i] for i in rows}, data.boxes)
    right, count = matched.hit.cumsum().values, np.arange(1, len(matched) + 1)
    f1 = 2 * right / (count + data.box_count[rows].sum())
    return float(matched.score.values[int(np.argmax(f1))])


def fit_probability(scores, caries):
    """Logistic model with two numbers (start and slope) that turns a person's score into a probability."""
    z, b = np.c_[np.ones(len(scores)), scores], np.zeros(2)
    ridge = np.array([0, 1e-3])
    for _ in range(60):
        p = 1 / (1 + np.exp(-z @ b))
        curvature = (z * (p * (1 - p))[:, None]).T @ z + np.diag([1e-6, 1e-3])
        b = b + np.linalg.solve(curvature, z.T @ (caries - p) - ridge * b)
    return b


def box_size(boxes):
    return np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))


# ---- Numbers of the figures ------------------------------------------------------------------
def server_time(models, downloads, runs=20, warmup=3):
    """Median time for one photograph on one processor core."""
    torch.set_num_threads(1)
    rows = []
    for model in models:
        net = make_model(model, downloads).float().eval()
        photo, group, times = torch.rand(1, 3, IMAGE_HEIGHT, IMAGE_WIDTH) * 255, torch.zeros(1, dtype=torch.long), []
        with torch.no_grad():
            for _ in range(warmup + runs):
                started = time.perf_counter()
                net(photo, group)
                times.append((time.perf_counter() - started) * 1000)
        rows.append(dict(model=model, parameters=parameter_count(net), milliseconds=float(np.median(times[warmup:]))))
    return pd.DataFrame(rows)


def by_phone(data, trainings, samples):
    rows, plain = [], (data.part == LOCKED_PART) & ~data.with_retractor
    for camera, name in PHONES.items():
        chosen = np.where(plain & (data.camera == camera))[0]
        if not len(chosen):
            continue
        photo_set = PhotoSet(data, chosen, samples=samples)
        for model, runs in trainings.items():
            value, low, high = interval(np.mean([photo_set.map50(p) for p in runs], 0))
            rows.append(dict(phone=name, people=len(photo_set.people), without_caries=int((photo_set.caries == 0).sum()),
                             photographs=len(chosen), model=model, map50=value, low=low, high=high))
    return pd.DataFrame(rows)


def roc_curve(scores, caries, weight):
    order = np.argsort(-scores, kind="stable")
    truth, weight = caries[order], weight[order]
    right, wrong = np.r_[0, np.cumsum(weight * truth)], np.r_[0, np.cumsum(weight * (1 - truth))]
    return wrong / max(1e-9, wrong[-1]), right / max(1e-9, right[-1])


def curves(photo_set, matched, scores):
    """Receiver operating characteristic per person, and precision against recall of the detections."""
    rows, grid = [], np.linspace(0, 1, 101)
    boxes = photo_set.data.box_count[photo_set.rows].sum()
    for model in matched:
        area = interval(np.array([auc(scores[model], photo_set.caries, w) for w in photo_set.draws]))
        x, y = roc_curve(scores[model], photo_set.caries, np.ones(len(photo_set.people)))
        rows += [dict(curve="roc", model=model, x=a, y=b, auc=area[0], auc_low=area[1], auc_high=area[2]) for a, b in zip(x, y)]
        right = np.cumsum(matched[model].hit.values)
        precision = np.maximum.accumulate((right / np.arange(1, len(right) + 1))[::-1])[::-1]
        rows += [dict(curve="precision_recall", model=model, x=a, y=b) for a, b in zip(right / boxes, precision)]
    band = np.array([np.interp(grid, *roc_curve(scores[PROPOSED], photo_set.caries, w)) for w in photo_set.draws[1:]])
    rows += [dict(curve="roc_band", model=PROPOSED, x=a, low=b, high=c)
             for a, b, c in zip(grid, np.percentile(band, 2.5, 0), np.percentile(band, 97.5, 0))]
    return pd.DataFrame(rows)


def found_against_false(photo_set, matched):
    """Share of the boxes found against the number of false detections per photograph."""
    grid, rows = np.geomspace(0.02, 4, 60), []

    def curve(model, draw):
        table = matched[model]
        weight = draw[photo_set.person_numbers(table)]
        false = np.cumsum((1 - table.hit.values) * weight) / (photo_set.photos_per_person * draw).sum()
        found = np.cumsum(table.hit.values * weight) / (photo_set.boxes_per_person * draw).sum()
        return np.interp(grid, false, found)

    band = np.array([curve(PROPOSED, draw) for draw in photo_set.draws[1:301]])
    low, high = np.percentile(band, 2.5, 0), np.percentile(band, 97.5, 0)
    for model in matched:
        for k, (x, y) in enumerate(zip(grid, curve(model, photo_set.draws[0]))):
            extra = dict(low=low[k], high=high[k]) if model == PROPOSED else {}
            rows.append(dict(model=model, false_per_photograph=x, found=y, **extra))
    return pd.DataFrame(rows)


def calibration(photo_set, matched, scores, probability_model):
    rows = []
    for model in CLOSER_LOOK:
        if model not in matched:
            continue
        table = matched[model][matched[model].score >= 0.05]
        numbers, hit = photo_set.person_numbers(table), table.hit.values
        edges = np.unique(np.quantile(table.score, np.linspace(0, 1, 11))) if len(table) else np.zeros(2)
        group = np.clip(np.digitize(table.score, edges[1:-1]), 0, len(edges) - 2)
        for g in range(len(edges) - 1 if len(table) else 0):           # nothing to show if training was cut very short
            chosen = group == g
            values = [(w[numbers[chosen]] * hit[chosen]).sum() / max(1e-9, w[numbers[chosen]].sum()) for w in photo_set.draws[:501]]
            share, low, high = interval(np.array(values))
            rows.append(dict(level="detection", model=model, predicted=table.score.values[chosen].mean(), observed=share,
                             low=low, high=high, count=int(chosen.sum())))
        start, slope = probability_model[model]
        p = 1 / (1 + np.exp(-(start + slope * scores[model])))
        group = np.clip(np.digitize(p, np.quantile(p, [0, 0.1, 0.2, 0.4, 0.7, 1])[1:-1]), 0, 4)
        for g in range(5):
            chosen = group == g
            if chosen.any():
                values = [(w[chosen] * photo_set.caries[chosen]).sum() / max(1e-9, w[chosen].sum()) for w in photo_set.draws]
                share, low, high = interval(np.array(values))
                rows.append(dict(level="person", model=model, predicted=p[chosen].mean(), observed=share, low=low, high=high,
                                 count=int(chosen.sum())))
    return pd.DataFrame(rows)


def net_benefit(scores, caries, probability_model, development_share):
    """Decision curve: as in this group of people, and for an assumed share of 50% with caries."""
    rows = []

    def logit(p):
        return np.log(p / (1 - p))

    for panel, share, top in (("as in the locked test", caries.mean(), 0.98), ("assumed share", ASSUMED_SHARE, 0.9)):
        grid = np.linspace(0.05, top, 120)
        odds = grid / (1 - grid)
        shift = 0 if panel == "as in the locked test" else logit(share) - logit(development_share)
        for model, s in scores.items():
            start, slope = probability_model[model]
            p = 1 / (1 + np.exp(-(start + slope * s + shift)))
            right = np.array([(p[caries == 1] >= t).mean() for t in grid])
            wrong = np.array([(p[caries == 0] >= t).mean() for t in grid])
            rows += [dict(panel=panel, model=model, threshold=t, net_benefit=b)
                     for t, b in zip(grid, right * share - wrong * (1 - share) * odds)]
        rows += [dict(panel=panel, model="refer everyone", threshold=t, net_benefit=b)
                 for t, b in zip(grid, share - (1 - share) * odds)]
    return pd.DataFrame(rows)


def found_by_size(photo_set, predictions, shown_from, edges):
    data, rows = photo_set.data, []
    for model in CLOSER_LOOK:
        if model not in predictions:
            continue
        person, size, found = [], [], []
        for i in photo_set.rows:
            true = data.boxes[i]
            if not len(true):
                continue
            scores, boxes = predictions[model][i]
            strong = scores >= shown_from[model]
            person += [photo_set.person_of_row[i]] * len(true)
            size += list(np.digitize(box_size(true), edges))
            found += list(match_photo(scores[strong], boxes[strong], true)[2])
        person, size, found = np.array(person), np.array(size), np.array(found)
        for g, name in enumerate(("small", "middle", "large")):
            chosen = size == g
            values = [(w[person[chosen]] * found[chosen]).sum() / max(1e-9, w[person[chosen]].sum()) for w in photo_set.draws]
            share, low, high = interval(np.array(values))
            rows.append(dict(size=name, from_pixels=np.r_[0, edges][g], model=model, found=share, low=low, high=high,
                             boxes=int(chosen.sum())))
    return pd.DataFrame(rows)


def draw_examples(photo_set, predictions, shown_from):
    """Three occlusal photographs per group, drawn at random by a rule that was fixed before the locked test."""
    data = photo_set.data
    groups = {"every box found, nothing extra": [], "at least one box missed": [], "at least one extra detection": []}
    for i in photo_set.rows:
        if not data.occlusal[i]:
            continue
        scores, boxes = predictions[i]
        strong = scores >= shown_from
        found, shown, true = sum(match_photo(scores[strong], boxes[strong], data.boxes[i])[1]), int(strong.sum()), data.box_count[i]
        if true > 0 and found == true and shown == found:
            groups["every box found, nothing extra"].append(i)
        if found < true:
            groups["at least one box missed"].append(i)
        if shown > found:
            groups["at least one extra detection"].append(i)
    generator, rows = np.random.default_rng(SEED), []
    for name, photos in groups.items():
        if photos:
            rows += [dict(group=name, row=int(i), person=data.person[i], view=data.view[i], stem=data.photos.stem[i])
                     for i in generator.choice(photos, min(3, len(photos)), replace=False)]
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_folder_arguments(parser)
    parser.add_argument("--models", nargs="+", default=list(MAIN_MODELS))
    parser.add_argument("--samples", type=int, default=1000)
    arguments = parser.parse_args()
    folders = folders_from(arguments).make("scores")
    models, out = arguments.models, folders.scores
    data = load_study_data(folders, include_locked=True)

    trainings = {m: [load_predictions(folders.final, m, LOCKED_PART, s)["test"] for s in range(3)
                     if is_done(folders.final, m, LOCKED_PART, s)] for m in models}
    first = {m: runs[0] for m, runs in trainings.items()}
    development_rows = np.where(data.part >= 0)[0]                    # row numbers of step 4 count development people only
    development = {m: {int(development_rows[i]): found for part in range(PARTS)
                       for i, found in load_predictions(folders.development, m, part)["test"].items()} for m in models}
    plain_development = development_rows[~data.with_retractor[development_rows]]

    shown_from = {m: best_f1_score(data, development[m], plain_development) for m in models}
    development_scores = {m: score_people(data, plain_development, development[m]) for m in models}
    development_caries = data.has_caries(development_scores[models[0]].index)
    probability_model = {m: fit_probability(s.values, development_caries) for m, s in development_scores.items()}
    sizes = np.concatenate([box_size(data.boxes[i]) for i in plain_development if data.box_count[i]])
    edges = np.quantile(sizes, [1 / 3, 2 / 3])

    photo_set = PhotoSet(data, data.rows(LOCKED_PART, retractor=False), samples=arguments.samples)
    matched = {m: photo_set.match(p) for m, p in first.items()}
    scores = {m: score_people(data, photo_set.rows, p)[photo_set.people].values for m, p in first.items()}

    tables = dict(
        by_phone=by_phone(data, trainings, arguments.samples),
        roc_precision_recall=curves(photo_set, matched, scores),
        found_against_false=found_against_false(photo_set, matched),
        calibration=calibration(photo_set, matched, scores, probability_model),
        net_benefit=net_benefit(scores, photo_set.caries, probability_model, development_caries.mean()),
        found_by_box_size=found_by_size(photo_set, first, shown_from, edges),
        example_photographs=draw_examples(photo_set, first[PROPOSED], shown_from[PROPOSED]),
        server_time=server_time(models, folders.downloads))
    for name, table in tables.items():
        table.to_csv(os.path.join(out, name + ".csv"), index=False)
    with open(os.path.join(out, "shown_from_score.json"), "w", encoding="utf-8") as handle:
        json.dump(shown_from, handle, indent=1)
    print("written to", out, ":", ", ".join(tables))


if __name__ == "__main__":
    main()
