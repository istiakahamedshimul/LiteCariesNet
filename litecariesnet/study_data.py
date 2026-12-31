"""Photographs, boxes and people of one experiment, ready for training and testing."""

import hashlib
import os
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from .images import prepare_photo
from .settings import (CARIES_CLASSES, IMAGE_HEIGHT, IMAGE_WIDTH, LOCKED_PART, MIN_BOX_PIXELS, MIN_BOX_SHARE,
                       OCCLUSAL_VIEWS)


class StudyData:
    """Row i of `photos` belongs to `pictures[i]`, `tooth_maps[i]` and `boxes[i]`.

    pictures    uint8, 480 x 640 x 3, red-green-blue
    tooth_maps  float32, 30 x 40
    boxes       one array per photograph: left, top, right, bottom in pixels of the picture
    """

    def __init__(self, photos, box_table, photo_folder, cache_folder, workers=4):
        self.photos = photos.reset_index(drop=True)
        self.pictures, self.tooth_maps, self.places = self._prepare(photo_folder, cache_folder, workers)
        self.boxes = self._boxes_in_pixels(box_table)
        self.person = self.photos.person.values
        self.part = self.photos.part.values
        self.view = self.photos["view"].values
        self.camera = self.photos.camera.fillna("").values
        self.with_retractor = (self.photos.group == "retractors").values
        self.occlusal = self.photos["view"].isin(OCCLUSAL_VIEWS).values
        self.box_count = np.array([len(b) for b in self.boxes])
        self.caries_by_person = self.photos.groupby("person").boxes.sum()        # all labels, before any box is dropped

    def __len__(self):
        return len(self.photos)

    def _prepare(self, photo_folder, cache_folder, workers):
        os.makedirs(cache_folder, exist_ok=True)
        names = "|".join(self.photos.stem.astype(str) + self.photos.group + self.photos["view"])
        base = os.path.join(cache_folder, f"{len(self.photos)}_{hashlib.md5(names.encode()).hexdigest()[:8]}")
        if not os.path.exists(base + "_done"):
            cv2.setNumThreads(1)
            files = [os.path.join(photo_folder, path) for path in self.photos.path]
            with Pool(workers) as pool:
                prepared = pool.map(prepare_photo, files, chunksize=8)
            np.save(base + "_pictures.npy", np.stack([item[0] for item in prepared]))
            np.save(base + "_tooth_maps.npy", np.stack([item[1] for item in prepared]).astype("float32"))
            np.save(base + "_places.npy", np.array([item[2] for item in prepared]))
            open(base + "_done", "w").close()
        return (np.load(base + "_pictures.npy", mmap_mode="r"), np.load(base + "_tooth_maps.npy"),
                np.load(base + "_places.npy"))

    def _boxes_in_pixels(self, table):
        wide = table.x1 - table.x0 > MIN_BOX_SHARE
        high = table.y1 - table.y0 > MIN_BOX_SHARE
        table = table[table.label.isin(CARIES_CLASSES) & wide & high]
        by_photo = {key: rows for key, rows in table.groupby(["group", "view", "stem"])}
        result = []
        for i, key in enumerate(zip(self.photos.group, self.photos["view"], self.photos.stem)):
            rows = by_photo.get(key)
            if rows is None:
                result.append(np.zeros((0, 4), "float32"))
                continue
            width, height, left, top = self.places[i]
            box = np.c_[rows.x0 * width + left, rows.y0 * height + top, rows.x1 * width + left, rows.y1 * height + top]
            box = np.clip(box, 0, [IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_HEIGHT]).astype("float32")
            result.append(box[((box[:, 2:] - box[:, :2]) > MIN_BOX_PIXELS).all(1)])
        return result

    def has_caries(self, people):
        """1 for people with at least one marked box, 0 for the others."""
        return (self.caries_by_person[people] > 0).astype(int).values

    def rows(self, part=None, retractor=None):
        """Row numbers of a part (None: all), with or without a cheek retractor (None: both)."""
        keep = np.ones(len(self), bool)
        if part is not None:
            keep &= self.part == part
        if retractor is not None:
            keep &= self.with_retractor == retractor
        return np.where(keep)[0]


def load_study_data(folders, include_locked, own_split=None):
    """Development people only, or (include_locked=True) everybody.

    own_split: file with stem, group, view, person and part, used only to compare two ways of splitting (S4 Table).
    """
    photos = pd.read_csv(folders.photo_table, low_memory=False)
    boxes = pd.read_csv(folders.box_table)
    if own_split is not None:
        chosen = pd.read_csv(own_split)
        photos = photos.drop(columns=["part", "person"]).merge(chosen, on=["stem", "group", "view"], how="inner")
    elif not include_locked:
        photos = photos[photos.part != LOCKED_PART]
    return StudyData(photos, boxes, folders.photographs, folders.cache)
