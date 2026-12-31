"""Scores and their 95% confidence intervals. People, not photographs, are drawn for the intervals."""

import numpy as np
import pandas as pd

from .settings import BOOTSTRAP_SAMPLES, MATCH_OVERLAP


def overlap(box, others):
    """Intersection over union of one box with several others."""
    low, high = np.maximum(box[:2], others[:, :2]), np.minimum(box[2:], others[:, 2:])
    shared = np.clip(high - low, 0, None).prod(1)
    return shared / ((box[2:] - box[:2]).prod() + (others[:, 2:] - others[:, :2]).prod(1) - shared)


def match_photo(scores, boxes, true_boxes):
    """Strongest detection first: does it hit a dentist's box that no stronger one has hit?

    Returns the order of the detections, a hit (1) or not (0) for each, and which true boxes were found.
    """
    found = np.zeros(len(true_boxes), bool)
    order = np.argsort(-scores)
    hits = []
    for k in order:
        hit = 0
        if len(true_boxes):
            share = overlap(boxes[k], true_boxes)
            share[found] = 0
            best = int(share.argmax())
            hit = int(share[best] >= MATCH_OVERLAP)
            found[best] |= bool(hit)
        hits.append(hit)
    return order, hits, found


def match_detections(predictions, true_boxes):
    """All detections of many photographs, strongest first. predictions: row -> (scores, boxes)."""
    rows = []
    for i, (scores, boxes) in predictions.items():
        order, hits, _ = match_photo(scores, boxes, true_boxes[i])
        rows += [(i, scores[k], hit) for k, hit in zip(order, hits)]
    table = pd.DataFrame(rows, columns=["row", "score", "hit"])
    return table.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)


def average_precision(hit, weight, box_count):
    """Area under the precision-recall curve, with precision made non-increasing.

    weight: how often the person of each detection was drawn (1 for the plain score).
    """
    if box_count <= 0:
        return np.nan
    right, wrong = np.cumsum(hit * weight), np.cumsum((1 - hit) * weight)
    recall = right / box_count
    precision = right / np.maximum(right + wrong, 1e-9)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def auc(score, truth, weight=None):
    """Area under the receiver operating characteristic curve; ties count half."""
    weight = np.ones(len(score)) if weight is None else weight
    order = np.argsort(score, kind="stable")
    score, truth, weight = score[order], truth[order], weight[order]
    positive, negative = weight * truth, weight * (1 - truth)
    _, place = np.unique(score, return_inverse=True)
    here = np.bincount(place, negative)
    below = np.cumsum(here) - here
    pairs = positive.sum() * negative.sum()
    return float((positive * (below[place] + 0.5 * here[place])).sum() / pairs) if pairs > 0 else np.nan


def draw_people(count, generator, samples=BOOTSTRAP_SAMPLES):
    """Row 0: everybody once. Other rows: how often each person was drawn."""
    return np.r_[np.ones((1, count)), generator.multinomial(count, np.ones(count) / count, samples)]


def interval(values):
    """(value, low, high): row 0 of the draws and the 95% percentile interval of the others."""
    return values[0], np.nanpercentile(values[1:], 2.5), np.nanpercentile(values[1:], 97.5)


def show(values, digits=3):
    value, low, high = interval(values)
    return f"{value:.{digits}f} ({low:.{digits}f} to {high:.{digits}f})"


class PhotoSet:
    """A set of photographs with its people and the draws of people for the intervals."""

    def __init__(self, data, rows, seed=7, samples=BOOTSTRAP_SAMPLES):
        self.data, self.rows = data, np.asarray(rows)
        self.people = np.unique(data.person[self.rows])
        self.number = {person: k for k, person in enumerate(self.people)}
        self.person_of_row = {i: self.number[data.person[i]] for i in self.rows}
        generator = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        self.draws = draw_people(len(self.people), generator, samples)
        numbers = [self.person_of_row[i] for i in self.rows]
        self.boxes_per_person = np.bincount(numbers, data.box_count[self.rows], len(self.people))
        self.photos_per_person = np.bincount(numbers, None, len(self.people))
        self.caries = data.has_caries(self.people)

    def match(self, predictions):
        return match_detections({i: predictions[i] for i in self.rows if i in predictions}, self.data.boxes)

    def person_numbers(self, matched):
        return np.array([self.person_of_row[i] for i in matched.row], int)

    def map50(self, predictions):
        """mAP50 for every draw of people."""
        matched = self.match(predictions)
        numbers, hit = self.person_numbers(matched), matched.hit.values
        return np.array([average_precision(hit, draw[numbers], (self.boxes_per_person * draw).sum())
                         for draw in self.draws])


def weighted_share(weight, chosen, among):
    """Share of the chosen people among a group, for one draw of people."""
    return (weight * chosen * among).sum() / max(1e-9, (weight * among).sum())
