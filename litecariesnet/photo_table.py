"""Read the photographs and the dentists' boxes, and find out which photographs belong to one visit.

The dataset has no person number. File names hold a visit number and a time, for example
    anonymous_003-007-1214-00_1732862917124_Frontal_View
In the main part, a visit with a cheek retractor is followed by a visit of the same person
without one, at most 40 minutes later. This module gives every pair of such visits one label ("m0", "m1", ...). In the pilot part, the
photographs are cut into visits by time ("p0", "p1", ...). `people.py` then joins visits into people.
"""

import json
import os
import re

import numpy as np
import pandas as pd
from PIL import Image

from .settings import GROUPS, VIEWS

MAIN_NAME = re.compile(r"^anonymous_(\d+)[-_](\d+)[-_](\d+)(?:[-_](\d+))?_(\d{13})_(.*)$")
MINUTE = 60_000                         # in milliseconds
MAIN_PAIR_MINUTES = 40                  # longest time between the two visits of one person in the main part
PILOT_VISIT_MINUTES = 8                 # a longer break starts a new visit in the pilot part

EXIF_CAMERA_MODEL = 272
EXIF_ORIENTATION = 274


def photo_key(path):
    """(group, view, file name without ending) of a photograph or label file."""
    parts = path.replace("\\", "/").split("/")
    group = next((part for part in parts if part in GROUPS), "?")
    view = next((part for part in parts if part in VIEWS), "?")
    return group, view, os.path.splitext(parts[-1])[0]


def list_files(root):
    found = []
    for folder, _, names in os.walk(root):
        found += [os.path.relpath(os.path.join(folder, name), root).replace("\\", "/") for name in names]
    return ["/" + name for name in found]


def read_photos(root):
    """One row per photograph, in the order of the file paths."""
    paths = sorted(p for p in list_files(root) if "/Images/" in p and p.lower().endswith((".jpg", ".jpeg", ".png")))
    rows = []
    for path in paths:
        group, view, stem = photo_key(path)
        with Image.open(root + path) as image:
            exif = image.getexif()
            rows.append(dict(path=path[1:], group=group, view=view, stem=stem,
                             camera=str(exif.get(EXIF_CAMERA_MODEL, "")).strip("\x00 "),
                             orientation=int(exif.get(EXIF_ORIENTATION, 0) or 0)))
    return pd.DataFrame(rows)


def read_boxes(root):
    """The dentists' boxes from the LabelMe files, as shares of the width and height of the photograph."""
    rows = []
    for path in list_files(root):
        if "/Annotations/" not in path or "/Labelme/" not in path or not path.lower().endswith(".json"):
            continue
        with open(root + path, encoding="utf-8") as handle:
            label = json.load(handle)
        width, height = label["imageWidth"], label["imageHeight"]
        for shape in label["shapes"]:
            corners = np.array(shape["points"])
            (left, top), (right, bottom) = corners.min(0), corners.max(0)
            rows.append((*photo_key(path), shape["label"], left / width, top / height, right / width, bottom / height))
    return pd.DataFrame(rows, columns=["group", "view", "stem", "label", "x0", "y0", "x1", "y1"])


def main_part_visits(photos):
    """Visit label and time of every photograph of the main part."""
    main = photos[photos.group != "pilot"]
    fields = main.stem.str.extract(MAIN_NAME)
    if fields[4].isna().any():
        raise ValueError("file names of an unknown form: " + ", ".join(main.stem[fields[4].isna()].head(3)))
    main = main.assign(number=fields[2].astype(int), time_ms=fields[4].astype("int64"))
    visits = main.groupby("time_ms").agg(number=("number", "first"), group=("group", "first")).reset_index()
    visits = visits.sort_values("time_ms").reset_index(drop=True)

    label = [-1] * len(visits)
    current = 0
    for i in range(len(visits)):
        if label[i] >= 0:
            continue
        label[i] = current
        if i + 1 < len(visits):
            here, following = visits.iloc[i], visits.iloc[i + 1]
            same_person = (here.group == "retractors" and following.group == "no_retractors"
                           and 0 < following.number - here.number <= 2
                           and following.time_ms - here.time_ms < MAIN_PAIR_MINUTES * MINUTE)
            if same_person:
                label[i + 1] = current
        current += 1
    by_time = dict(zip(visits.time_ms, label))
    return main.time_ms, main.time_ms.map(lambda t: f"m{by_time[t]}")


def pilot_part_visits(photos):
    """Visit label and time of every pilot photograph: a view that comes again or a long break starts a new visit."""
    pilot = photos[photos.group == "pilot"]
    pilot = pilot.assign(time_ms=pilot.stem.str.extract(r"(\d{13})")[0].astype(float)).sort_values("time_ms")
    labels, seen, last, current = [], set(), None, 0
    for view, time_ms in zip(pilot["view"], pilot.time_ms):
        if last is not None and (view in seen and time_ms != last or time_ms - last > PILOT_VISIT_MINUTES * MINUTE):
            current += 1
            seen = set()
        seen.add(view)
        last = time_ms
        labels.append(f"p{current}")
    return pilot.time_ms, pd.Series(labels, index=pilot.index, dtype=object)


def build_photo_table(root):
    """Photographs with number of boxes, time and visit label, and the table of boxes."""
    photos, boxes = read_photos(root), read_boxes(root)
    count = boxes.groupby(["group", "view", "stem"]).size().to_dict()
    photos["boxes"] = [count.get(key, 0) for key in zip(photos.group, photos["view"], photos.stem)]
    main_time, main_visit = main_part_visits(photos)
    pilot_time, pilot_visit = pilot_part_visits(photos)
    photos["time_ms"] = pd.concat([main_time.astype(float), pilot_time]).reindex(photos.index)
    photos["visit"] = pd.concat([main_visit, pilot_visit]).reindex(photos.index)
    return photos, boxes
