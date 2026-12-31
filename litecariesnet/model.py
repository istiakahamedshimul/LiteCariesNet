"""LiteCariesNet: a single-scale, anchor-free caries detector with 433,224 parameters."""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .boxes import sides_to_boxes
from .losses import detection_loss
from .settings import CELL_SIZE, IMAGE_HEIGHT, IMAGE_WIDTH

BACKBONE = "mobilenetv4_conv_small"
BACKBONE_WEIGHTS = "mobilenetv4_conv_small.e2400_r224_in1k"          # published weights, trained on ImageNet-1k
CHANNELS = 64
SPREAD_FLOOR = 0.05


class MixingBlock(nn.Module):
    """y = x + P(ReLU(D5(x) + D3(x) + B(x))), Equation 1 of the article."""

    def __init__(self, channels):
        super().__init__()
        self.depthwise5 = nn.Sequential(nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False),
                                        nn.BatchNorm2d(channels))
        self.depthwise3 = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
                                        nn.BatchNorm2d(channels))
        self.identity = nn.BatchNorm2d(channels)
        self.pointwise = nn.Sequential(nn.Conv2d(channels, 2 * channels, 1, bias=False), nn.BatchNorm2d(2 * channels),
                                       nn.ReLU(), nn.Conv2d(2 * channels, channels, 1))

    def forward(self, x):
        return x + self.pointwise(F.relu(self.depthwise5(x) + self.depthwise3(x) + self.identity(x)))


def make_backbone(stages, pretrained=True):
    """MobileNetV4-Conv-Small that returns the feature maps of the given stages."""
    try:
        return timm.create_model(BACKBONE_WEIGHTS, pretrained=pretrained, features_only=True, out_indices=stages)
    except Exception as problem:                                      # no internet: start from random numbers, and say so
        print("WARNING: the published backbone weights could not be loaded:", repr(problem)[:120])
        return timm.create_model(BACKBONE, pretrained=False, features_only=True, out_indices=stages)


def projection(channels_in, channels):
    return nn.Sequential(nn.Conv2d(channels_in, channels, 1, bias=False), nn.BatchNorm2d(channels))


def compare_with_reference(features, mean, spread):
    """d = clip((c - r) / (|v| + 0.05), -8, 8), channel by channel, Equation 2 of the article."""
    return ((features - mean) / spread).clamp(-8, 8)


class LiteCariesNet(nn.Module):
    """Input: photographs (n, 3, 480, 640), colors 0 to 255. One answer for each of the 30 x 40 cells."""

    learning_rate_factor = 1.0
    micro_batches = 1                                                 # RT-DETR sees a batch in two halves, see compared_models
    backbone_prefix = "backbone."
    cell = CELL_SIZE

    def __init__(self, pretrained=True):
        super().__init__()
        c = CHANNELS
        self.backbone = make_backbone((2, 3), pretrained)
        self.backbone.blocks = self.backbone.blocks[:3]               # the last stage holds most of the parameters
        self.project = nn.ModuleList(projection(k, c) for k in self.backbone.feature_info.channels())
        self.mixing = nn.Sequential(MixingBlock(c), MixingBlock(c), MixingBlock(c))
        self.caries_block = MixingBlock(c)
        self.box_block = MixingBlock(c)
        self.first_score = nn.Conv2d(c, 1, 1)
        self.box_sides = nn.Conv2d(c, 4, 1)
        self.tooth_map = nn.Conv2d(c, 1, 1)                           # training only
        self.correction = nn.Sequential(nn.Conv2d(2 * c, c, 1), nn.ReLU(), nn.Conv2d(c, 1, 1))
        self.reference_mean = nn.Parameter(torch.zeros(1, c))         # r
        self.reference_spread = nn.Parameter(torch.ones(1, c))        # v
        self.box_offset = nn.Parameter(torch.tensor(3.0))             # boxes start at a likely size
        nn.init.constant_(self.first_score.bias, -4.0)                # caries is rare: start with low scores
        nn.init.zeros_(self.first_score.weight)
        nn.init.zeros_(self.correction[2].weight)
        nn.init.zeros_(self.correction[2].bias)
        self.register_buffer("color_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("color_spread", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def features(self, photos):
        """Fused features at 1/16 of the photograph's size."""
        maps = self.backbone((photos - self.color_mean) / self.color_spread)
        fine, coarse = [project(m) for project, m in zip(self.project, maps)]
        return self.mixing(F.avg_pool2d(fine, 2) + coarse)

    def difference(self, caries_features, first_score, tooth, group):
        mean = self.reference_mean.expand(len(caries_features), -1)
        spread = self.reference_spread.abs().expand(len(caries_features), -1) + SPREAD_FLOOR
        return compare_with_reference(caries_features, mean[:, :, None, None], spread[:, :, None, None])

    def forward(self, photos, group=None):
        """Score before the sigmoid, first score, distances to the four sides in pixels, tooth map.

        group (number of the person of each photograph) is used only by the design variants.
        """
        fused = self.features(photos)
        caries = self.caries_block(fused)
        first = self.first_score(caries)
        sides = F.softplus(self.box_sides(self.box_block(fused)) + self.box_offset) * self.cell
        tooth = self.tooth_map(fused)
        with torch.autocast("cuda", enabled=False):
            caries = caries.float()
            difference = self.difference(caries, first.float(), tooth.float(), group)
            score = first.float() + self.correction(torch.cat([caries, difference], 1))
        return score, first, sides, tooth

    def loss(self, outputs, boxes, real, tooth_target):
        return detection_loss(outputs, boxes, real, tooth_target)

    def detect(self, photos, group=None):
        """Score between 0 and 1 and box (left, top, right, bottom) of every cell."""
        score, _, sides, _ = self(photos, group)
        return score.float().sigmoid().flatten(1), sides_to_boxes(sides)


# ---- Weights ---------------------------------------------------------------------------------
# The study was run with shorter names for the parts of the network. Weights saved then load with this list.
STUDY_NAMES = {"enc": "backbone", "lat": "project", "mix": "mixing", "hc": "caries_block", "hb": "box_block",
               "cls": "first_score", "box": "box_sides", "tooth": "tooth_map", "cor": "correction",
               "r0": "reference_mean", "v0": "reference_spread", "scale": "box_offset", "mu": "color_mean",
               "sd": "color_spread"}
STUDY_BLOCK_NAMES = {"a": "depthwise5", "b": "depthwise3", "i": "identity", "p": "pointwise"}
BLOCKS = {"mixing": 2, "caries_block": 1, "box_block": 1}             # where the name inside a block stands


def current_names(state):
    """Rename the entries of a weights file from the study; other files are returned as they are."""
    if "r0" not in state:
        return state
    renamed = {}
    for name, value in state.items():
        parts = name.split(".")
        parts[0] = STUDY_NAMES[parts[0]]
        place = BLOCKS.get(parts[0])
        if place is not None:
            parts[place] = STUDY_BLOCK_NAMES[parts[place]]
        renamed[".".join(parts)] = value
    return renamed


def load_litecariesnet(weights, device="cpu"):
    """The trained model, ready to use."""
    net = LiteCariesNet(pretrained=False)
    net.load_state_dict(current_names(torch.load(weights, map_location="cpu", weights_only=True)))
    return net.to(device).eval()


def parameter_count(net):
    return sum(p.numel() for p in net.parameters())


def blank_photo(count=1):
    return torch.zeros(count, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
