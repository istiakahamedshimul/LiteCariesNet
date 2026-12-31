"""One of three answers per person, from the detections on all photographs of the person."""

import numpy as np
import pandas as pd

from .settings import ANSWERS, MISSED_AIM, NOT_SURE_AIM

NO_CARIES, NOT_SURE, SEE_DENTIST = 0, 1, 2


def person_score(scores_per_photo):
    """Mean of the three highest detection scores over all photographs of the person."""
    pooled = np.concatenate([np.asarray(s, float) for s in scores_per_photo] + [np.zeros(3)])
    return float(np.sort(pooled)[::-1][:3].mean())


def score_people(data, rows, predictions):
    """Person -> score, in alphabetical order of the persons."""
    groups = data.photos.loc[rows].groupby("person").groups
    return pd.Series({person: person_score([predictions[i][0] for i in photos]) for person, photos in groups.items()})


def choose_cutoffs(scores, caries, missed=MISSED_AIM, not_sure=NOT_SURE_AIM):
    """Low: 5% of the people with caries lie below it. High: 10% of all people lie between the two."""
    scores, caries = np.asarray(scores), np.asarray(caries)
    low = float(np.quantile(scores[caries == 1], missed))
    above = np.sort(scores[scores >= low])
    high = float(above[min(int(round(not_sure * len(scores))), len(above) - 1)])
    return low, high


def answer(scores, low, high):
    """0: no visible caries, 1: not sure, 2: see a dentist."""
    scores = np.asarray(scores)
    return np.where(scores < low, NO_CARIES, np.where(scores >= high, SEE_DENTIST, NOT_SURE))


def message(score, low, high):
    return ANSWERS[int(answer(score, low, high))]


def count_answers(answers, caries):
    """How many people with and without marked caries received each answer."""
    names = {SEE_DENTIST: "see a dentist", NOT_SURE: "not sure", NO_CARIES: "no visible caries"}
    return {f"{group}: {names[k]}": int(((answers == k) & (caries == flag)).sum())
            for flag, group in ((1, "caries"), (0, "no caries")) for k in (SEE_DENTIST, NOT_SURE, NO_CARIES)}
