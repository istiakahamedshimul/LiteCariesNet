"""Join visits into people, and divide the people into development parts and the locked test."""

import numpy as np
import pandas as pd

from .settings import LOCKED_PART, LOCKED_SHARE, PARTS, SEED, UNSEEN_PHONES

# Seven people whose photographs are in the main part and, saved again, in the pilot part.
IN_BOTH_PARTS = [("m0", "p149"), ("m1", "p151"), ("m2", "p153"), ("m3", "p155"),
                 ("m4", "p157"), ("m5", "p159"), ("m6", "p160")]

# Visits of the main part that were stored under two numbers: neighbors in time, less than 16 minutes apart, whose
# views complete each other. Joined after a visual comparison of the teeth (tools/find_same_person.py lists the pairs).
CUT_VISITS = [
    (8, 9), (50, 51), (82, 83), (99, 100), (119, 120), (133, 134), (137, 138), (169, 170), (171, 172), (186, 187),
    (190, 191), (224, 225), (241, 242), (254, 255), (279, 280), (282, 283), (297, 298), (314, 315), (320, 321),
    (344, 345), (363, 364), (415, 416), (453, 454), (496, 497), (510, 511), (524, 525), (555, 556), (576, 577),
]
PILOT_JOIN_MS = 15 * 60_000             # pilot visits closer than this on one phone are one person
ROTATED = 6                             # EXIF orientation of four photographs that were left out


class Joiner:
    """Keeps track of which labels mean the same person."""

    def __init__(self, labels):
        self.parent = {label: label for label in labels}

    def __contains__(self, label):
        return label in self.parent

    def person(self, label):
        while self.parent[label] != label:
            label = self.parent[label]
        return label

    def join(self, first, second):
        self.parent[self.person(first)] = self.person(second)


def neighboring_pilot_visits(photos):
    """Pairs of pilot visits less than 15 minutes apart on one phone (with and without a retractor)."""
    visits = photos[photos.group == "pilot"].groupby("visit").agg(
        start=("time_ms", "min"), end=("time_ms", "max"), camera=("camera", "first")).sort_values("start")
    names = list(visits.index)
    return [(a, b) for a, b in zip(names, names[1:])
            if visits.camera[a] == visits.camera[b] and visits.start[b] - visits.end[a] < PILOT_JOIN_MS]


def draw_parts(photos, unseen_phone_people):
    """Locked test or development part of everybody on known phones, drawn within four groups by number of boxes."""
    known = photos[~photos.person.isin(unseen_phone_people)]
    people = known.groupby("person").agg(boxes=("boxes", "sum"), photos=("boxes", "size"))
    level = pd.cut(people.boxes, [-1, 0, 3, 8, 999], labels=False)
    generator = np.random.default_rng(SEED)
    people["part"] = LOCKED_PART
    for _, group in people.groupby(level):
        order = generator.permutation(group.index.to_numpy(object))
        locked = int(round(len(order) * LOCKED_SHARE))
        people.loc[order[locked:], "part"] = np.arange(len(order) - locked) % PARTS
    return people


def assign_people(photos, join_cut_visits=True):
    """Add the columns `person` and `part`. Returns the photographs in use and one row per person.

    The cut visits were found after the parts had been drawn. A joined person keeps the part of the largest piece
    that was already in use, and belongs to the locked test only if all pieces did, so that no person whose
    photographs had been used in development could enter the locked test.
    join_cut_visits=False gives the earlier list of people, used in the first design rounds only (S5 Table).
    """
    photos = photos.copy()
    photos["camera"] = photos.camera.fillna("")
    joiner = Joiner(photos.visit.unique())
    for first, second in IN_BOTH_PARTS + neighboring_pilot_visits(photos):
        if first in joiner and second in joiner:
            joiner.join(first, second)
    photos["person"] = photos.visit.map(joiner.person)

    unseen = set(photos[photos.camera.isin(UNSEEN_PHONES)].person)
    in_main_part = set(photos[photos.group != "pilot"].person)
    copies = (photos.group == "pilot") & photos.person.isin(in_main_part)
    photos = photos[~copies & (photos.orientation != ROTATED)].reset_index(drop=True)

    people = draw_parts(photos, unseen)
    if join_cut_visits:
        person_of_visit = dict(zip(photos.visit, photos.person))
        pieces = Joiner(photos.person.unique())
        for first, second in CUT_VISITS:
            first, second = f"m{first}", f"m{second}"
            if first in person_of_visit and second in person_of_visit:
                pieces.join(person_of_visit[first], person_of_visit[second])
        people = people.reset_index()
        people["joined"] = people.person.map(pieces.person)
        people["in_use"] = people.part >= 0
        people = people.sort_values(["in_use", "photos"], ascending=False)
        people = people.groupby("joined").agg(boxes=("boxes", "sum"), photos=("photos", "sum"), part=("part", "first"))
        people = people.rename_axis("person")
        photos["person"] = [p if p in unseen else pieces.person(p) for p in photos.person]

    photos["part"] = photos.person.map(people.part).fillna(LOCKED_PART).astype(int)
    everybody = photos.groupby("person").agg(part=("part", "first"), photos=("boxes", "size"), boxes=("boxes", "sum"))
    everybody["role"] = np.where(everybody.part >= 0, "development",
                                 np.where(everybody.index.isin(unseen), "locked, unseen phone", "locked, new person"))
    return photos, everybody.reset_index()


def describe(photos, people):
    """Numbers to compare with Table 2 of the article."""
    lines = [f"{len(photos)} photographs of {len(people)} people, {(people.boxes == 0).sum()} without marked caries"]
    for role, group in people.groupby("role"):
        lines.append(f"  {role}: {len(group)} people, {(group.boxes == 0).sum()} without, {group.photos.sum()} photographs")
    for part, group in people[people.part >= 0].groupby("part"):
        lines.append(f"  part {part}: {len(group)} people, {(group.boxes == 0).sum()} without, {group.photos.sum()} photographs")
    return "\n".join(lines)
