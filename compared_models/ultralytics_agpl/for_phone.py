"""The YOLO models in a form that can be converted for Android. Extends Ultralytics (AGPL-3.0)."""

import torch
import torch.nn as nn


class YoloForPhone(nn.Module):
    """YOLOv8, YOLO11 and YOLO12 (duplicates are removed afterwards) and YOLO26 (its own one-to-one head)."""

    def __init__(self, detector):
        super().__init__()
        self.net = detector.net
        self.head = self.net.model[-1]
        self.cells, self.anchors = [int(s) for s in self.head.stride], None
        one_to_one = bool(self.head.end2end)
        self.side_branches = self.head.one2one_cv2 if one_to_one else self.head.cv2
        self.score_branches = self.head.one2one_cv3 if one_to_one else self.head.cv3
        self.steps = self.head.reg_max
        self.register_buffer("step_values", torch.arange(self.steps).float().view(1, 1, self.steps, 1))
        self.head.forward = lambda maps: maps                         # stop before the head and apply its branches here

    def release(self):
        """Give the detector its own head back."""
        del self.head.forward

    def forward(self, photo):
        scores, sides = [], []
        for i, features in enumerate(self.net.predict(photo / 255.0)):
            scores.append(self.score_branches[i](features).sigmoid().flatten(1))
            side = self.side_branches[i](features).flatten(2)
            if self.steps > 1:                                        # a distribution over 16 distances -> its mean
                side = (side.view(1, 4, self.steps, -1).softmax(2) * self.step_values).sum(2)
            sides.append(side.transpose(1, 2))
        return torch.cat(scores, 1), torch.cat(sides, 1)
