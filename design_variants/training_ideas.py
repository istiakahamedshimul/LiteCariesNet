"""Three ideas that change the training and not the network (S5 Table).

    +distill     learning from a YOLOv8s that was trained on the same people
    +lookalike   extra weight on places that look like caries but are not marked, plus the people of "+balance"
    +balance     people without marked caries are drawn three times as often
"""

import numpy as np
import torch
import torch.nn.functional as F

from litecariesnet.boxes import cell_centers, pad_boxes, relative_distance
from litecariesnet.model import LiteCariesNet

from .networks import LargeNet

# People without marked caries whose photographs may show unmarked caries (first list) or are hard to judge (second
# list), sorted by eye before any mark of a model had been seen. This was no dental reading, and no label was changed:
# these people were only not used as extra healthy examples or as look-alikes.
POSSIBLY_UNMARKED = "m462 m214 m557 p17 m433 m230 m13 m224 p80 m562 p56 m538".split()
HARD_TO_JUDGE = "m134 p3 p58 m286 m251 m291 m206 m342 m401 p22 m254 m437".split()

LOOKALIKE, DOUBTFUL = 1, 2              # kinds of marks in the fifth column of a box
LOOKALIKE_SCORES = (0.15, 0.5)          # weaker marks are ignored; stronger ones may be real, unmarked caries


def people_left_out(photos):
    """The two lists above as names of persons (a visit may have been joined with another one)."""
    person_of_visit = dict(zip(photos.visit, photos.person))
    return {person_of_visit[v] for v in POSSIBLY_UNMARKED + HARD_TO_JUDGE if v in person_of_visit}


def is_ours(net):
    return isinstance(net, (LiteCariesNet, LargeNet))


def score_places(net, outputs):
    """Scores before the sigmoid of all places, and the centers of these places."""
    if is_ours(net):
        return outputs[0].flatten(1), cell_centers(net.cell, outputs[0].device)
    scores, sizes = net.score_map(outputs)
    return scores, torch.cat([cell_centers(size, scores.device) for size in sizes])


class Teacher:
    """A larger trained model marks the same changed photographs; the small model also learns its scores."""

    strongest = 60

    def __init__(self, net):
        self.net = net.eval()

    @torch.no_grad()
    def _marks(self, photos):
        with torch.autocast("cuda", enabled=photos.is_cuda):
            scores, boxes = self.net.detect(photos, None)
        best, order = scores.topk(min(self.strongest, scores.shape[1]), 1)
        return best, torch.gather(boxes, 1, order[..., None].expand(-1, -1, 4))

    def loss(self, net, outputs, photos):
        logits, centers = score_places(net, outputs)
        strength, boxes = self._marks(photos)
        inside = relative_distance(centers, boxes) < 0.3
        target = (inside * strength[:, :, None]).amax(1)
        logits = logits.float()
        focal = F.binary_cross_entropy_with_logits(logits, target, reduction="none") * (logits.sigmoid() - target).abs() ** 2
        return (2.0 if is_ours(net) else 1.0) * focal.sum() / target.sum().clamp(min=len(logits))


class Lookalikes:
    """marks: table made by scripts/10_design_variants.py with false detections on people the model had not seen."""

    weight = 1 / 3

    def __init__(self, marks, data):
        low, high = LOOKALIKE_SCORES
        marks = marks[(marks.score >= low) & (marks.overlap < 0.3)]
        doubtful = ((marks.score >= high) | (marks.boxes_other_visit > marks.boxes_here)
                    | marks.person.isin(people_left_out(data.photos)))
        kind = np.where(doubtful, float(DOUBTFUL), float(LOOKALIKE))
        self.marks = {}
        for row, group in marks.assign(kind=kind).groupby("row"):
            self.marks[int(row)] = np.concatenate([np.stack(group.box.values), group.kind.values[:, None]], 1).astype("float32")
        self.person = data.person

    def _has_lookalike(self, row):
        return row in self.marks and bool((self.marks[row][:, 4] == LOOKALIKE).any())

    def people(self):
        return {self.person[row] for row in self.marks if self._has_lookalike(row)}

    def prefer(self, rows, chance):
        """Photographs with a look-alike come first in 70% of the cases."""
        return sorted(rows, key=lambda i: -int(self._has_lookalike(i) and chance.random() < 0.7))

    def with_marks(self, row, boxes):
        own = np.c_[boxes, np.zeros(len(boxes), "float32")]
        return np.concatenate([own, self.marks.get(row, np.zeros((0, 5), "float32"))])

    def separate(self, boxes, device):
        """The dentists' boxes, and the marks as one padded tensor."""
        real = [b[b[:, 4] == 0][:, :4] for b in boxes]
        marks = [b[b[:, 4] > 0] if len(b) else torch.zeros((0, 5)) for b in boxes]
        return real, pad_boxes(marks, device)[0]

    def _inside(self, centers, marks, kind, share):
        size = marks[..., 2:4] - marks[..., :2]
        near = relative_distance(centers, marks) < share
        return (near & (marks[..., 4:5] == kind) & (size[..., :1].clamp(min=1) > 1)).any(1)

    def apply(self, net, outputs, marks):
        """Take doubtful places out of the loss and return an extra loss for the look-alikes.

        SSDLite and RT-DETR have no map of scores here; for them only the choice of photographs changes.
        """
        if isinstance(outputs, dict) and "one2many" in outputs:       # YOLO26 has two heads
            first, a = self.apply(net, outputs["one2many"], marks)
            second, b = self.apply(net, outputs["one2one"], marks)
            return dict(outputs, one2many=first, one2one=second), (a + b) / 2
        if not is_ours(net) and not (isinstance(outputs, dict) and "scores" in outputs):
            return outputs, 0.0
        logits, centers = score_places(net, outputs)
        ignore = self._inside(centers, marks, DOUBTFUL, 0.5)
        wrong = self._inside(centers, marks, LOOKALIKE, 0.35)
        if is_ours(net):
            quiet = [torch.where(ignore.view_as(z), z.detach(), z) for z in outputs[:2]]
            outputs = (*quiet, *outputs[2:])
        else:
            scores = outputs["scores"]
            outputs = dict(outputs, scores=torch.where(ignore[:, None], scores.detach(), scores))
        logits = logits.float()
        return outputs, (F.softplus(logits) * logits.sigmoid() ** 2 * wrong).sum()


def extra_draws(data, lookalikes=None):
    """For PeopleSampler: people without marked caries twice more, and people with a look-alike once more."""
    boxes = data.photos.groupby("person").boxes.sum()
    healthy = set(boxes[boxes == 0].index) - people_left_out(data.photos)
    with_lookalike = lookalikes.people() if lookalikes else set()

    def draws(people):
        return [p for p in people if p in healthy] * 2 + [p for p in people if p in with_lookalike]
    return draws
