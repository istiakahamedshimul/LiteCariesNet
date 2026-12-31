"""Cut-offs, answers and average precision."""

import json
import os

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT
from detections import answer, detections, person_score
from litecariesnet import android
from litecariesnet.person_answer import choose_cutoffs
from litecariesnet.scoring import auc, average_precision

RESULTS = os.path.join(ROOT, "results")


def test_people_and_cutoffs_of_the_article():
    people = pd.read_csv(os.path.join(RESULTS, "locked_test_people.csv"))
    assert (len(people), people.photographs.sum()) == (176, 1012)
    assert (people.boxes == 0).sum() == 24        # 23 without marked caries, and one with boxes only in photographs with a retractor
    with open(os.path.join(RESULTS, "cutoffs.json"), encoding="utf-8") as handle:
        cutoffs = json.load(handle)["litecariesnet"]
    assert (round(cutoffs["low"], 3), round(cutoffs["high"], 3)) == (0.480, 0.621)


def test_every_locked_person_gets_an_answer():
    answers = pd.read_csv(os.path.join(RESULTS, "locked_three_answers.csv")).query("group == 'all people'")
    counts = answers.filter(like="caries: ")
    assert (counts.sum(axis=1) == 176).all()


def test_answer_from_the_three_strongest_detections():
    assert person_score([[0.9, 0.2], [0.8], []]) == pytest.approx((0.9 + 0.8 + 0.2) / 3)
    assert [answer(s, 0.48, 0.62) for s in (0.1, 0.48, 0.61, 0.62)] == [0, 1, 1, 2]


def test_cutoffs_hold_the_wanted_shares():
    scores = np.linspace(0, 1, 1001)
    caries = (scores > 0.05).astype(int)
    low, high = choose_cutoffs(pd.Series(scores), pd.Series(caries))
    assert np.mean(scores[caries == 1] < low) == pytest.approx(0.05, abs=0.002)
    assert np.mean((scores >= low) & (scores < high)) == pytest.approx(0.10, abs=0.002)


def test_average_precision_and_auc_by_hand():
    assert average_precision(np.array([1, 0, 1]), np.ones(3), 2) == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    assert auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1]), np.ones(4)) == pytest.approx(0.75)


def test_phone_and_computer_draw_the_same_boxes():
    generator = np.random.default_rng(1)
    scores, sides = generator.random(1200).astype("float32"), (generator.random((1200, 4)) * 4).astype("float32")
    first, second = android.detections_from_tables(scores, sides, [16]), detections(scores, sides, [16])
    assert np.allclose(first[0], second[0]) and np.allclose(first[1], second[1], atol=1e-3)
