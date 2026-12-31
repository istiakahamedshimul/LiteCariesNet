"""YOLOv8n, YOLOv8s, YOLO11n, YOLO12n, YOLO26n and RT-DETR-L with their own published losses.

This file imports and extends Ultralytics, which is licensed under AGPL-3.0.
"""

import torch
import torch.nn as nn
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel, RTDETRDetectionModel
from ultralytics.utils import DEFAULT_CFG

from litecariesnet.settings import IMAGE_HEIGHT, IMAGE_WIDTH

from ..downloads import copy_matching, fetch

RELEASES = "https://github.com/ultralytics/assets/releases/download"


def published_state(name, download_folder):
    release = "v8.4.0" if "26" in name else "v8.3.0"
    path = fetch(f"{RELEASES}/{release}/{name}.pt", download_folder)
    return torch.load(path, map_location="cpu", weights_only=False)["model"].float().state_dict()


def boxes_for_ultralytics(boxes, real):
    """Our boxes (corners in pixels) -> center, width and height as shares of the picture, with the photograph's number."""
    photo = real.nonzero()
    marked = boxes[real]
    size = torch.tensor([IMAGE_WIDTH, IMAGE_HEIGHT], device=boxes.device).float()
    center = (marked[:, :2] + marked[:, 2:]) / 2 / size
    extent = (marked[:, 2:] - marked[:, :2]) / size
    return dict(batch_idx=photo[:, 0].float(), cls=torch.zeros(len(photo), 1, device=boxes.device),
                bboxes=torch.cat([center, extent], 1))


def as_float(value):
    """Turn all tensors in a nested output into 32-bit numbers."""
    if isinstance(value, dict):
        return {key: as_float(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_float(item) for item in value]
    return value.float()


def center_to_corners(boxes):
    return torch.cat([boxes[..., :2] - boxes[..., 2:] / 2, boxes[..., :2] + boxes[..., 2:] / 2], -1)


class UltralyticsDetector(nn.Module):
    """name: yolov8n, yolov8s, yolo11n, yolo12n, yolo26n or rtdetr-l."""

    backbone_prefix = None                                            # one learning rate for the whole model

    def __init__(self, name, download_folder, pretrained=True):
        super().__init__()
        self.is_rtdetr = "rtdetr" in name
        self.learning_rate_factor = 0.05 if self.is_rtdetr else 1.0
        self.micro_batches = 2 if self.is_rtdetr else 1               # two halves, to fit into the memory of the GPU
        kind = RTDETRDetectionModel if self.is_rtdetr else DetectionModel
        self.net = kind(name + ".yaml", nc=1, verbose=False)
        self.net.args = get_cfg(DEFAULT_CFG)
        if pretrained:
            try:
                copy_matching(self.net, published_state(name, download_folder), name)
            except Exception as problem:
                print(f"  WARNING: {name} starts without published weights:", repr(problem)[:120])

    def forward(self, photos, group=None):
        if self.is_rtdetr and self.training:
            return photos                                             # its loss runs the network by itself
        return self.net(photos / 255.0)

    def loss(self, outputs, boxes, real, tooth_target):
        batch = boxes_for_ultralytics(boxes, real)
        if self.is_rtdetr:
            with torch.autocast("cuda", enabled=outputs.is_cuda):
                loss, parts = self.net.loss(dict(batch, img=outputs / 255.0))
        else:
            loss, parts = self.net.loss(batch, as_float(outputs))
            loss = loss / len(boxes)
        return loss.sum(), {str(key)[:4]: float(value) for key, value in parts.items()}

    def detect(self, photos, group=None):
        answer = self(photos, group)
        answer = (answer[0] if isinstance(answer, (tuple, list)) else answer).float()
        if self.is_rtdetr:                                            # boxes as shares of the picture
            size = torch.tensor([IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_HEIGHT], device=answer.device)
            return answer[..., 4], center_to_corners(answer[..., :4] * size)
        answer = answer.transpose(1, 2)
        return answer[..., 4], center_to_corners(answer[..., :4])

    def score_map(self, outputs):
        """Scores before the sigmoid and size of the cells, for the design variants."""
        return outputs["scores"][:, 0], [IMAGE_HEIGHT // f.shape[2] for f in outputs["feats"]]
