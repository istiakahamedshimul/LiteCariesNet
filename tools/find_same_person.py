"""List visits that may be one interrupted visit of the same person, and draw them side by side for a visual check.

    python tools/find_same_person.py --data data --work work

Run step 2 with --first-list before. A pair is listed if the two are neighbors in time in the main part, less than 20
minutes apart, at least one photograph set is incomplete, and no view is present twice. 28 of the pairs were joined after
a comparison of the teeth; they are the list CUT_VISITS in litecariesnet/people.py. The seven people in IN_BOTH_PARTS of
that file were found by matching points (SIFT) between photographs: the same photographs are stored in both parts.
"""

import argparse
import os
import sys

import matplotlib
import pandas as pd
from PIL import Image, ImageOps

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from litecariesnet.folders import add_folder_arguments, folders_from  # noqa: E402

COMPLETE = 10                            # five views with and five without a cheek retractor
LONGEST_GAP = 20                         # minutes


def candidates(photos):
    main = photos[photos.group != "pilot"].assign(slot=lambda t: t.group + " " + t["view"])
    people = main.groupby("person").agg(start=("time_ms", "min"), end=("time_ms", "max"), photographs=("stem", "size"),
                                        slots=("slot", set)).sort_values("start")
    names, rows = list(people.index), []
    for first, second in zip(names, names[1:]):
        a, b = people.loc[first], people.loc[second]
        minutes = (b.start - a.end) / 60_000
        if min(a.photographs, b.photographs) < COMPLETE and minutes < LONGEST_GAP and not a.slots & b.slots:
            rows.append(dict(first=first, second=second, minutes=round(minutes, 1), photographs=f"{a.photographs}+{b.photographs}"))
    return pd.DataFrame(rows, columns=["first", "second", "minutes", "photographs"])


def draw_pair(photos, folder, first, second, path):
    rows = pd.concat([photos[photos.person == first].sort_values("time_ms").tail(4),
                      photos[photos.person == second].sort_values("time_ms").head(4)])
    figure, axes = plt.subplots(1, len(rows), figsize=(2.6 * len(rows), 2.3))
    for axis, row in zip(axes, rows.itertuples()):
        with Image.open(os.path.join(folder, row.path)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((420, 420))
            axis.imshow(image)
        axis.set_title(f"{row.person} {row.view}", fontsize=8)
        axis.axis("off")
    figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_folder_arguments(parser)
    folders = folders_from(parser.parse_args())
    table = pd.read_csv(folders.photo_table, low_memory=False)
    pairs = candidates(table)
    out = os.path.join(folders.work, "same_person")
    os.makedirs(out, exist_ok=True)
    pairs.to_csv(os.path.join(out, "pairs.csv"), index=False)
    for pair in pairs.itertuples():
        draw_pair(table, folders.photographs, pair.first, pair.second, os.path.join(out, f"{pair.first}_{pair.second}.png"))
    print(pairs.to_string(), f"\n{len(pairs)} pairs, pictures in {out}")
