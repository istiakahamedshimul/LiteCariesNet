"""Step 6. The locked test. In the study it was scored once, after every choice had been fixed.

    python scripts/06_locked_test.py --cutoffs-md5 <checksum printed by step 4>

Nothing is scored unless all trainings are there and the cut-offs are the ones that were noted. Writes, in work/scores:
    locked_map50.csv          mAP50 with 95% CI in four groups of people and photographs (Tables 4 and 5, S8 Table)
    locked_differences.csv    LiteCariesNet minus each model on the same people (Table 4, Fig 6)
    locked_two_answers.csv    AUC, sensitivity and specificity with the low cut-off (S6 Table)
    locked_three_answers.csv  the three answers of every training (Table 7, S7 Table)
"""

import argparse
import json

import numpy as np
import pandas as pd

import _start  # noqa: F401
from litecariesnet.folders import add_folder_arguments, folders_from
from litecariesnet.jobs import is_done, load_predictions
from litecariesnet.models import MAIN_MODELS, PROPOSED
from litecariesnet.person_answer import answer, count_answers, score_people
from litecariesnet.scoring import PhotoSet, auc, interval, weighted_share
from litecariesnet.settings import LOCKED_PART, UNSEEN_PHONES
from litecariesnet.study_data import load_study_data
from litecariesnet.zenodo import md5_of

MAIN_GROUP = "all people"


def locked_groups(data):
    """Name -> row numbers. All but the last group leave out photographs marked as taken with a cheek retractor."""
    locked = data.part == LOCKED_PART
    unseen_people = set(data.person[np.isin(data.camera, list(UNSEEN_PHONES))])
    unseen = np.isin(data.person, list(unseen_people))
    plain = ~data.with_retractor
    return {"new people, phones used in training": np.where(locked & ~unseen & plain)[0],
            "new people, unseen phones": np.where(locked & unseen & plain)[0],
            MAIN_GROUP: np.where(locked & plain)[0],
            "all people, with a cheek retractor": np.where(locked & ~plain)[0]}


def score_group(photo_set, trainings, cutoffs):
    """Draws of mAP50 and of (AUC, sensitivity, specificity), averaged over the trainings, and the three answers."""
    data, caries = photo_set.data, photo_set.caries
    map50, person, answers = [], [], []
    for predictions in trainings:
        map50.append(photo_set.map50(predictions))
        scores = score_people(data, photo_set.rows, predictions)[photo_set.people].values
        given = answer(scores, cutoffs["low"], cutoffs["high"])
        referred = (given > 0).astype(float)                          # low cut-off only: "not sure" counts as referred
        person.append([(auc(scores, caries, w), weighted_share(w, referred, caries), weighted_share(w, 1 - referred, 1 - caries))
                       for w in photo_set.draws])
        answers.append(count_answers(given, caries))
    return np.mean(map50, 0), np.mean(person, 0), answers


def score_locked_test(data, trainings, cutoffs, samples=1000):
    """trainings: model -> list of predictions. Returns the four tables."""
    map_rows, difference_rows, two_rows, three_rows = [], [], [], []
    for name, rows in locked_groups(data).items():
        if not len(rows):
            continue
        photo_set = PhotoSet(data, rows, samples=samples)
        draws = {model: score_group(photo_set, runs, cutoffs[model]) for model, runs in trainings.items()}
        for model, (map50, person, answers) in draws.items():
            facts = dict(group=name, model=model)
            value, low, high = interval(map50)
            map_rows.append(dict(facts, trainings=len(answers), people=len(photo_set.people), photographs=len(rows),
                                 without_caries=int((photo_set.caries == 0).sum()), map50=value, low=low, high=high))
            for k, measure in enumerate(("auc", "sensitivity", "specificity")):
                two_rows.append(dict(facts, measure=measure, **dict(zip(("value", "low", "high"), interval(person[:, k])))))
            three_rows += [dict(facts, start=s, **counts) for s, counts in enumerate(answers)]
            if model != PROPOSED and PROPOSED in draws:
                ours_map, ours_person, _ = draws[PROPOSED]
                pairs = [("map50", ours_map - map50)]
                pairs += [(m, ours_person[:, k] - person[:, k]) for k, m in enumerate(("auc", "sensitivity", "specificity"))]
                difference_rows += [dict(facts, measure=m, **dict(zip(("difference", "low", "high"), interval(d))))
                                    for m, d in pairs]
    return tuple(pd.DataFrame(rows) for rows in (map_rows, difference_rows, two_rows, three_rows))


def load_final_trainings(folder, models):
    wanted = [(m, s) for m in models for s in range(1 if m == "rtdetr-l" else 3)]
    missing = [job for job in wanted if not is_done(folder, job[0], LOCKED_PART, job[1])]
    if missing:
        raise SystemExit(f"nothing was scored: these trainings are missing: {missing}")
    return {m: [load_predictions(folder, m, LOCKED_PART, s)["test"] for q, s in wanted if q == m] for m in models}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_folder_arguments(parser)
    parser.add_argument("--models", nargs="+", default=list(MAIN_MODELS))
    parser.add_argument("--cutoffs-md5", required=True)
    arguments = parser.parse_args()
    folders = folders_from(arguments)
    if md5_of(folders.cutoffs) != arguments.cutoffs_md5:
        raise SystemExit("nothing was scored: the cut-offs are not the ones that were noted")
    final = load_final_trainings(folders.final, arguments.models)
    with open(folders.cutoffs, encoding="utf-8") as handle:
        frozen = json.load(handle)
    tables = score_locked_test(load_study_data(folders, include_locked=True), final, frozen)
    for name, table in zip(("map50", "differences", "two_answers", "three_answers"), tables):
        table.to_csv(f"{folders.scores}/locked_{name}.csv", index=False)
        print(f"\nlocked_{name}.csv\n", table.round(3).to_string())
