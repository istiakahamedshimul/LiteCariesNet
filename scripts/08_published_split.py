"""Step 8. The split published with the dataset against a split of similar size by person (S4 Table).

Run after the locked test: nothing here was used for any choice. Three models, two random starts each.
"""

import argparse
import os

import numpy as np
import pandas as pd

import _start  # noqa: F401
from litecariesnet.folders import add_folder_arguments, folders_from
from litecariesnet.jobs import load_predictions, run_jobs
from litecariesnet.scoring import PhotoSet, interval
from litecariesnet.study_data import load_study_data
from litecariesnet.zenodo import published_split

MODELS = ("litecariesnet", "yolo11n", "yolov8s")
STARTS = (0, 1)
TEST, TRAINING = 0, 1                   # part numbers


def make_splits(photos, published):
    """Two tables with stem, group, view, person and part.

    In the published split most people are in both parts; "|test" and "|train" after their name keep the two apart, so
    that the program, which allows nobody in both parts, can train on it.
    """
    benchmark = pd.DataFrame(published, columns=["split", "stem"]).drop_duplicates("stem")
    benchmark = benchmark.merge(photos[["stem", "group", "view", "person"]], on="stem")
    is_test = benchmark.split == "test"
    columns = ["stem", "group", "view", "person", "part"]
    official = benchmark.assign(part=np.where(is_test, TEST, TRAINING),
                                person=benchmark.person + np.where(is_test, "|test", "|train"))[columns]
    order = np.random.default_rng(3).permutation(np.sort(benchmark.person.unique()))
    photos_so_far = benchmark.groupby("person").size()[order].cumsum()
    test_people = set(photos_so_far.index[photos_so_far <= is_test.sum()])
    by_person = benchmark.assign(part=np.where(benchmark.person.isin(test_people), TEST, TRAINING))[columns]
    return dict(published=official, by_person=by_person)


def facts(split):
    person = split.person.str.split("|").str[0]
    test, training = set(person[split.part == TEST]), set(person[split.part == TRAINING])
    return dict(test_photographs=int((split.part == TEST).sum()), training_photographs=int((split.part == TRAINING).sum()),
                test_people=len(test), test_people_also_in_training=len(test & training))


def score(data, folder, models=MODELS, starts=STARTS, samples=1000):
    """The intervals draw real people, whatever part of the split their photographs are in."""
    data.person = np.array([p.split("|")[0] for p in data.person], dtype=object)
    data.caries_by_person = data.photos.boxes.groupby(data.person).sum()
    photo_set = PhotoSet(data, data.rows(TEST), samples=samples)
    rows = []
    for model in models:
        values = np.mean([photo_set.map50(load_predictions(folder, model, TEST, s)["test"]) for s in starts], 0)
        rows.append(dict(model=model, **dict(zip(("map50", "low", "high"), interval(values)))))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_folder_arguments(parser)
    parser.add_argument("--steps", type=int, help="fewer steps, only to try the program")
    arguments = parser.parse_args()
    folders = folders_from(arguments).make("split_check", "scores")
    result = []
    for name, split in make_splits(pd.read_csv(folders.photo_table, low_memory=False), published_split()).items():
        path, out = os.path.join(folders.split_check, name + ".csv"), os.path.join(folders.split_check, name)
        split.to_csv(path, index=False)
        extra = ["--data", folders.data, "--work", folders.work, "--own-split", path]
        extra += ["--steps", str(arguments.steps)] if arguments.steps else []
        run_jobs([(model, TEST, start) for start in STARTS for model in MODELS], extra, out)
        data = load_study_data(folders, include_locked=True, own_split=path)
        result += [dict(split=name, **facts(split), **row) for row in score(data, out)]
    table = pd.DataFrame(result)
    table.to_csv(f"{folders.scores}/published_split.csv", index=False)
    print(table.round(3).to_string())
