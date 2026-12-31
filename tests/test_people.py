import numpy as np
import pandas as pd

from litecariesnet.people import CUT_VISITS, assign_people
from litecariesnet.settings import LOCKED_PART


def made_up_photos(people=80):
    """People m100, m101, ... of the main part, 20 pilot people on a seen and 20 on an unseen phone."""
    generator, rows = np.random.default_rng(0), []
    for k in range(people):
        for group in ("no_retractors", "retractors"):
            for view in ("Frontal", "Mandibular"):
                rows.append(dict(visit=f"m{100 + k}", group=group, view=view, camera="", time_ms=k * 3_600_000))
    for k in range(40):
        for view in ("Frontal", "Mandibular"):
            rows.append(dict(visit=f"p{k}", group="pilot", view=view, camera=("SM-A235F", "SM-A045F")[k % 2], time_ms=k * 3_600_000))
    photos = pd.DataFrame(rows)
    photos["stem"], photos["orientation"], photos["path"] = photos.index.astype(str), 1, ""
    photos["boxes"] = generator.integers(0, 4, len(photos))
    return photos


def test_nobody_is_in_two_parts_and_unseen_phones_are_locked():
    photos, people = assign_people(made_up_photos())
    assert (photos.groupby("person").part.nunique() == 1).all()
    assert (photos[photos.camera == "SM-A045F"].part == LOCKED_PART).all()
    assert set(photos.part) == {-1, 0, 1, 2, 3}
    assert people.photos.sum() == len(photos)


def test_the_split_is_the_same_every_time():
    first, second = assign_people(made_up_photos())[0], assign_people(made_up_photos())[0]
    assert (first.part == second.part).all() and (first.person == second.person).all()


def test_cut_visits_become_one_person():
    photos, _ = assign_people(made_up_photos())
    person = dict(zip(photos.visit, photos.person))
    inside = [(f"m{a}", f"m{b}") for a, b in CUT_VISITS if f"m{a}" in person and f"m{b}" in person]
    assert len(CUT_VISITS) == 28 and inside
    assert all(person[a] == person[b] for a, b in inside)
