"""Step 4. Scores of the cross-validation, and the two cut-offs of every model for the answer per person.

Writes, in work/scores:
    development_map50.csv     mAP50 with 95% CI, and LiteCariesNet minus each model (S3 Table)
    development_people.csv    two and three answers per person; the cut-offs of a part come from the other three parts
    cutoffs.json              the cut-offs for the locked test; its MD5 checksum is printed, note it before step 6
The main analysis uses photographs that are not marked as taken with a cheek retractor.
"""

import argparse
import json

import numpy as np
import pandas as pd

import _start  # noqa: F401
from litecariesnet.folders import add_folder_arguments, folders_from
from litecariesnet.jobs import is_done, load_predictions
from litecariesnet.models import MAIN_MODELS, PROPOSED
from litecariesnet.person_answer import NO_CARIES, answer, choose_cutoffs, count_answers, score_people
from litecariesnet.scoring import PhotoSet, auc, interval
from litecariesnet.settings import PARTS
from litecariesnet.study_data import load_study_data
from litecariesnet.zenodo import md5_of


def finished(folder, models, parts, repeats=(0, 1, 2)):
    return [(m, s) for m in models for s in repeats if all(is_done(folder, m, p, s) for p in range(parts))]


def cross_validated_map50(data, predictions, parts, retractor=False, samples=1000):
    """model -> average over the parts, for every draw of people. All models are scored on the same draws."""
    generator = np.random.default_rng(7)
    per_part = {model: [] for model in predictions}
    for part in range(parts):
        photo_set = PhotoSet(data, data.rows(part, retractor), seed=generator, samples=samples)
        for model, by_part in predictions.items():
            per_part[model].append(photo_set.map50(by_part[part]))
    return {model: np.nanmean(np.array(values), 0) for model, values in per_part.items()}


def person_table(data, by_part, parts):
    """Score, truth and part of every person who has photographs not marked as taken with a retractor."""
    tables = []
    for part in range(parts):
        scores = score_people(data, data.rows(part, retractor=False), by_part[part])
        tables.append(pd.DataFrame(dict(score=scores, part=part)))
    table = pd.concat(tables)
    table["caries"] = data.has_caries(table.index)
    return table


def cross_fitted_answers(table):
    """Answers of the people of a part, with cut-offs from the people of the other parts."""
    answers = np.zeros(len(table), int)
    for part in table.part.unique():
        others, here = (table.part != part).values, (table.part == part).values
        low, high = choose_cutoffs(table.score[others], table.caries[others])
        answers[here] = answer(table.score[here], low, high)
    return answers


def analyze(data, folder, models, parts=PARTS, samples=1000):
    predictions = {(m, s): [load_predictions(folder, m, p, s)["test"] for p in range(parts)]
                   for m, s in finished(folder, models, parts)}
    draws = cross_validated_map50(data, predictions, parts, samples=samples)
    map_rows, people_rows, cutoffs = [], [], {}
    for (model, start), values in draws.items():
        value, low, high = interval(values)
        row = dict(model=model, start=start, map50=value, low=low, high=high)
        if model != PROPOSED and (PROPOSED, start) in draws:
            row.update(zip(("difference", "difference_low", "difference_high"), interval(draws[PROPOSED, start] - values)))
        map_rows.append(row)

        table = person_table(data, predictions[model, start], parts)
        answers = cross_fitted_answers(table)
        by_part = [auc(g.score.values, g.caries.values) for _, g in table.groupby("part")]
        people_rows.append(dict(model=model, start=start, people=len(table), without_caries=int((table.caries == 0).sum()),
                                auc=np.nanmean(by_part),
                                found_with_low_cutoff=int(((answers != NO_CARIES) & (table.caries == 1)).sum()),
                                wrongly_referred_with_low_cutoff=int(((answers != NO_CARIES) & (table.caries == 0)).sum()),
                                **count_answers(answers, table.caries.values)))
        if start == 0:                                                # the cut-offs use the first random start only
            cutoffs[model] = dict(zip(("low", "high"), choose_cutoffs(table.score, table.caries)))
    return pd.DataFrame(map_rows), pd.DataFrame(people_rows), cutoffs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_folder_arguments(parser)
    parser.add_argument("--models", nargs="+", default=list(MAIN_MODELS))
    arguments = parser.parse_args()
    folders = folders_from(arguments).make("scores")
    data = load_study_data(folders, include_locked=False)
    map50, people, cutoffs = analyze(data, folders.development, arguments.models)
    map50.to_csv(f"{folders.scores}/development_map50.csv", index=False)
    people.to_csv(f"{folders.scores}/development_people.csv", index=False)
    with open(folders.cutoffs, "w", encoding="utf-8") as handle:
        json.dump(cutoffs, handle, indent=1)
    print(map50.round(3).to_string(), people.round(3).to_string(), sep="\n\n")
    print("\ncut-offs:", {m: (round(c["low"], 4), round(c["high"], 4)) for m, c in cutoffs.items()})
    print("MD5 of cutoffs.json:", md5_of(folders.cutoffs))
