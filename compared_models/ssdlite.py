"""SSDLite with a MobileNetV3 backbone (torchvision), at the same picture size as the other models."""

import torch
import torch.nn as nn
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.transform import GeneralizedRCNNTransform

from litecariesnet.settings import DUPLICATE_OVERLAP, IMAGE_HEIGHT, IMAGE_WIDTH, MAX_DETECTIONS, MIN_SCORE

from .downloads import copy_matching, fetch

WEIGHTS = "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"


class SSDLite(nn.Module):
    learning_rate_factor = 1.0
    micro_batches = 1
    backbone_prefix = None              # one learning rate for the whole model

    def __init__(self, download_folder, pretrained=True):
        super().__init__()
        self.net = ssdlite320_mobilenet_v3_large(
            weights=None, weights_backbone=None, num_classes=2, score_thresh=MIN_SCORE,
            detections_per_img=MAX_DETECTIONS, nms_thresh=DUPLICATE_OVERLAP)
        self.net.transform = GeneralizedRCNNTransform(IMAGE_HEIGHT, IMAGE_WIDTH, [0.5] * 3, [0.5] * 3, size_divisible=1,
                                                      fixed_size=(IMAGE_WIDTH, IMAGE_HEIGHT))
        if pretrained:
            try:
                published = torch.load(fetch(WEIGHTS, download_folder), map_location="cpu", weights_only=True)
                copy_matching(self.net, published, "SSDLite")
            except Exception as problem:
                print("  WARNING: SSDLite starts without published weights:", repr(problem)[:120])

    def forward(self, photos, group=None):
        return photos if self.training else self.net(list(photos / 255.0))

    def loss(self, outputs, boxes, real, tooth_target):
        """torchvision's own loss; in training mode `forward` only hands the photographs over."""
        with torch.autocast("cuda", enabled=False):
            targets = [dict(boxes=b[keep], labels=torch.ones(int(keep.sum()), dtype=torch.int64, device=b.device))
                       for b, keep in zip(boxes, real)]
            parts = self.net(list(outputs.float() / 255.0), targets)
        return sum(parts.values()), {name[:4]: float(value) for name, value in parts.items()}

    def detect(self, photos, group=None):
        with torch.autocast("cuda", enabled=False):
            found = self(photos.float(), group)
        most = max(1, max(len(item["scores"]) for item in found))
        scores = torch.zeros(len(found), most, device=photos.device)
        boxes = torch.zeros(len(found), most, 4, device=photos.device)
        for i, item in enumerate(found):
            count = len(item["scores"])
            scores[i, :count] = item["scores"]
            boxes[i, :count] = item["boxes"]
        return scores, boxes
