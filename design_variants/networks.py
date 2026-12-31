"""Variants of the network: the larger version, a finer layer, and references from the same person's teeth.

    large               the version with the last backbone stage and 96 channels (1.60 million parameters)
    large-own           the reference comes from the healthy-looking teeth of the same person
    large-attention     the second form: every place looks at a short list of places of the same person
    large-fine          one more layer at twice the detail (cells of 8 x 8 pixels)
    large-fine-own      both
    litecariesnet-own   LiteCariesNet with the reference from the same person
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from litecariesnet.losses import detection_loss
from litecariesnet.model import SPREAD_FLOOR, LiteCariesNet, MixingBlock, compare_with_reference, make_backbone, projection

HEALTHY_POWER = 4                       # a place counts as healthy tooth with weight tooth x (1 - caries score)^4


def person_reference(features, first_score, tooth, group):
    """Mean and spread of the healthy-looking tooth places of the same person, for every photograph.

    group: number of the person (0, 1, ...) of every photograph in the batch.
    """
    weight = (tooth.sigmoid() * (1 - first_score.sigmoid()) ** HEALTHY_POWER).detach()
    people, channels, device = int(group.max()) + 1, features.shape[1], features.device
    empty = torch.zeros(people, channels, device=device)
    total = (torch.zeros(people, 1, device=device) + 1e-3).index_add(0, group, weight.sum((2, 3)))
    mean = empty.index_add(0, group, (features * weight).sum((2, 3))) / total
    squares = ((features - mean[group][:, :, None, None]) ** 2 * weight).sum((2, 3))
    spread = (empty.index_add(0, group, squares) / total + 1e-4).sqrt()
    return mean[group], spread[group] + SPREAD_FLOOR


def compare_with_person(features, first_score, tooth, group):
    mean, spread = person_reference(features, first_score, tooth, group)
    return compare_with_reference(features, mean[:, :, None, None], spread[:, :, None, None])


class PersonAttention(nn.Module):
    """Every place looks at 24 short notes per photograph of the same person: in each of 12 blocks, the most
    healthy-looking and the most suspicious place."""

    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(channels, channels)
        self.key = nn.Linear(channels, channels)
        self.value = nn.Linear(channels, channels)
        self.kind = nn.Parameter(torch.randn(2, channels) * 0.02)     # healthy or suspicious
        self.scores = nn.Linear(2, channels)
        self.norm_notes = nn.LayerNorm(channels)
        self.norm_places = nn.LayerNorm(channels)
        self.out = nn.Linear(channels, channels)

    def _split(self, x, count):
        return x.view(count, -1, self.heads, x.shape[-1] // self.heads).transpose(1, 2)

    def forward(self, features, first_score, tooth, group):
        count, channels, height, width = features.shape
        caries, teeth = first_score.sigmoid().detach(), tooth.sigmoid().detach()
        healthy = teeth * (1 - caries) ** HEALTHY_POWER
        places = features.flatten(2).transpose(1, 2)
        block = (height // 3, width // 4)
        notes = []
        for kind, strength in enumerate((healthy, caries)):
            best = F.max_pool2d(strength.float(), block, block, return_indices=True)[1].flatten(1)
            both = torch.stack([caries.flatten(1).gather(1, best), teeth.flatten(1).gather(1, best)], -1)
            chosen = places.gather(1, best[..., None].expand(-1, -1, channels))
            notes.append(self.norm_notes(chosen) + self.kind[kind] + self.scores(both))
        notes = torch.cat(notes, 1)
        per_photo = notes.shape[1]
        notes = notes.reshape(1, count * per_photo, channels).expand(count, -1, -1)
        same_person = (group[:, None] == group[None]).repeat_interleave(per_photo, 1)[:, None, None, :]
        answer = F.scaled_dot_product_attention(
            self._split(self.query(self.norm_places(places)), count), self._split(self.key(notes), count),
            self._split(self.value(notes), count), attn_mask=same_person)
        answer = answer.transpose(1, 2).reshape(count, height * width, channels)
        return self.out(answer).transpose(1, 2).reshape(count, channels, height, width)


class LargeNet(nn.Module):
    """The larger version. reference: learned (as in LiteCariesNet), own, or attention."""

    learning_rate_factor = 1.0
    micro_batches = 1
    backbone_prefix = "backbone."

    def __init__(self, reference="learned", fine=False, pretrained=True, channels=96):
        super().__init__()
        c = channels
        self.reference, self.cell = reference, 8 if fine else 16
        self.fine_layer = nn.Sequential(MixingBlock(c), MixingBlock(c)) if fine else None
        self.attention = PersonAttention(c) if reference == "attention" else None
        self.backbone = make_backbone((2, 3, 4), pretrained)
        self.project = nn.ModuleList(projection(k, c) for k in self.backbone.feature_info.channels())
        self.mixing = nn.Sequential(MixingBlock(c), MixingBlock(c), MixingBlock(c))
        self.caries_block, self.box_block = MixingBlock(c), MixingBlock(c)
        self.first_score, self.box_sides, self.tooth_map = nn.Conv2d(c, 1, 1), nn.Conv2d(c, 4, 1), nn.Conv2d(c, 1, 1)
        self.correction = nn.Sequential(nn.Conv2d(2 * c, c, 1), nn.ReLU(), nn.Conv2d(c, 1, 1))
        self.reference_mean = nn.Parameter(torch.zeros(1, c))
        self.reference_spread = nn.Parameter(torch.ones(1, c))
        self.box_offset = nn.Parameter(torch.tensor(5.0 if fine else 3.0))
        nn.init.constant_(self.first_score.bias, -4.0)
        nn.init.zeros_(self.first_score.weight)
        nn.init.zeros_(self.correction[2].weight)
        nn.init.zeros_(self.correction[2].bias)
        self.register_buffer("color_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("color_spread", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def features(self, photos):
        maps = self.backbone((photos - self.color_mean) / self.color_spread)
        fine, middle, coarse = [project(m) for project, m in zip(self.project, maps)]
        fused = self.mixing(F.avg_pool2d(fine, 2) + middle + F.interpolate(coarse, scale_factor=2.0, mode="nearest"))
        if self.fine_layer is not None:
            fused = self.fine_layer(fine + F.interpolate(fused, scale_factor=2.0, mode="nearest"))
        return fused

    def difference(self, caries_features, first_score, tooth, group):
        if self.attention is not None:
            return self.attention(caries_features, first_score, tooth, group)
        if self.reference == "own":
            return compare_with_person(caries_features, first_score, tooth, group)
        return LiteCariesNet.difference(self, caries_features, first_score, tooth, group)

    forward = LiteCariesNet.forward
    detect = LiteCariesNet.detect

    def loss(self, outputs, boxes, real, tooth_target):
        return detection_loss(outputs, boxes, real, tooth_target)


class LiteCariesNetOwn(LiteCariesNet):
    """LiteCariesNet with the reference from the same person's teeth in place of the learned one."""

    def difference(self, caries_features, first_score, tooth, group):
        return compare_with_person(caries_features, first_score, tooth, group)


def uses_person_reference(name):
    return name.endswith(("-own", "-attention"))


def make_variant(name, pretrained=True):
    variants = {
        "large": lambda: LargeNet(pretrained=pretrained),
        "large-own": lambda: LargeNet("own", pretrained=pretrained),
        "large-attention": lambda: LargeNet("attention", pretrained=pretrained),
        "large-fine": lambda: LargeNet(fine=True, pretrained=pretrained),
        "large-fine-own": lambda: LargeNet("own", fine=True, pretrained=pretrained),
        "litecariesnet-own": lambda: LiteCariesNetOwn(pretrained=pretrained),
    }
    if name not in variants:
        raise SystemExit(f"unknown model: {name}")
    return variants[name]()
