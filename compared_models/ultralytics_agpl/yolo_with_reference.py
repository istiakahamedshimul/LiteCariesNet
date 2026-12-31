"""YOLO11n with a reference from the same person's teeth on each of its three scales (one row of S5 Table).

This file changes the detection head of Ultralytics, which is licensed under AGPL-3.0. The row in the article was made
with Ultralytics 8.3.40, whose loss takes the outputs in the form used here; newer versions expect another form.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.loss import v8DetectionLoss

from design_variants.networks import compare_with_person

from ..downloads import copy_matching
from .detectors import boxes_for_ultralytics, center_to_corners, published_state


class YoloWithReference(nn.Module):
    """own_reference=False is plain YOLO11n in the same program, the partner in the comparison."""

    learning_rate_factor = 1.0
    micro_batches = 1
    backbone_prefix = None

    def __init__(self, own_reference, download_folder, pretrained=True):
        super().__init__()
        self.own_reference = own_reference
        self.net = DetectionModel("yolo11n.yaml", nc=1, verbose=False)
        if pretrained:
            try:
                copy_matching(self.net, published_state("yolo11n", download_folder), "yolo11n")
            except Exception as problem:
                print("  WARNING: yolo11n starts without published weights:", repr(problem)[:120])
        self.net.args = get_cfg(DEFAULT_CFG)
        self.head = self.net.model[-1]
        self.criterion = None
        if own_reference:
            channels = [branch[-1].in_channels for branch in self.head.cv3]
            self.tooth_maps = nn.ModuleList(nn.Conv2d(c, 1, 1) for c in channels)
            self.corrections = nn.ModuleList(
                nn.Sequential(nn.Conv2d(2 * c, c, 1), nn.ReLU(), nn.Conv2d(c, 1, 1)) for c in channels)
            for correction in self.corrections:
                nn.init.zeros_(correction[2].weight)
                nn.init.zeros_(correction[2].bias)
        self.head.forward = self._head_forward

    def _head_forward(self, maps):
        head, self.teeth = self.head, []
        for i in range(head.nl):
            sides = head.cv2[i](maps[i])
            features = head.cv3[i][1](head.cv3[i][0](maps[i]))
            score = head.cv3[i][2](features)
            if self.own_reference:
                tooth = self.tooth_maps[i](features)
                self.teeth.append(tooth)
                with torch.autocast("cuda", enabled=False):
                    features = features.float()
                    difference = compare_with_person(features, score.float(), tooth.float(), self.group)
                    score = score.float() + self.corrections[i](torch.cat([features, difference], 1))
            maps[i] = torch.cat((sides, score.to(sides.dtype)), 1)
        return maps if self.training else (head._inference(maps), maps)

    def forward(self, photos, group):
        self.group = group
        return self.net(photos / 255.0)

    def loss(self, outputs, boxes, real, tooth_target):
        if self.criterion is None:
            self.criterion = v8DetectionLoss(self.net)
        batch = dict(boxes_for_ultralytics(boxes, real), img=None)
        loss, parts = self.criterion([o.float() for o in outputs], batch)
        loss, tooth_loss = loss / len(boxes), 0.0
        if self.own_reference:
            tooth_loss = sum(F.binary_cross_entropy_with_logits(
                t.float()[:, 0], F.interpolate(tooth_target[:, None], size=t.shape[2:], mode="bilinear")[:, 0])
                for t in self.teeth) / 3
            loss = loss + 0.3 * tooth_loss
        return loss, dict(box=float(parts[0]), caries=float(parts[1]), sides=float(parts[2]), tooth=float(tooth_loss))

    def detect(self, photos, group):
        answer = self(photos, group)[0].float()
        return answer[:, 4], center_to_corners(answer[:, :4].transpose(1, 2))
