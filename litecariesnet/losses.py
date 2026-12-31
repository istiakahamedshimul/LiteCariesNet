"""Training loss of LiteCariesNet (Equation 3 of the article)."""

import torch
import torch.nn.functional as F

from .boxes import cell_centers, overlap_and_giou, relative_distance, sides_to_boxes
from .settings import IMAGE_WIDTH

POSITIVE_DISTANCE = 0.3                 # a cell belongs to a box if its center is this close to the center of the box
FAR = 1e3


def quality_focal(logits, target):
    """Quality focal loss with exponent 2, summed over all cells."""
    logits = logits.float().flatten(1)
    score = logits.sigmoid()
    return (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * (score - target).abs() ** 2).sum()


def assign_cells(centers, boxes, real):
    """For every cell: does it belong to a box, and which one? The closest cell of a box always belongs to it."""
    distance = relative_distance(centers, boxes)
    distance = distance + (~real)[:, :, None] * FAR
    candidate = (distance < POSITIVE_DISTANCE) | (distance <= distance.amin(-1, keepdim=True) + 1e-6)
    candidate &= real[:, :, None]
    nearest, box = torch.where(candidate, distance, torch.full_like(distance, FAR)).min(1)
    return nearest < FAR / 10, box


def detection_loss(outputs, boxes, real, tooth_target):
    """L = 2 QF(final score) + QF(first score) + 1.5 GIoU + 0.3 tooth map."""
    score, first_score, sides, tooth = outputs
    centers = cell_centers(IMAGE_WIDTH // sides.shape[-1], sides.device)
    tooth_target = F.interpolate(tooth_target[:, None], size=tooth.shape[2:], mode="bilinear")[:, 0]
    predicted = sides_to_boxes(sides)

    positive, box = assign_cells(centers, boxes, real)
    matched = torch.gather(boxes, 1, box[..., None].expand(-1, -1, 4))
    overlap, giou = overlap_and_giou(predicted, matched)
    target = torch.where(positive, 0.25 + 0.75 * overlap.detach().clamp(0, 1), torch.zeros_like(overlap))
    count = positive.sum().clamp(min=len(score))

    final_loss = quality_focal(score, target) / count
    first_loss = quality_focal(first_score, target) / count
    box_loss = ((1 - giou) * positive).sum() / count
    tooth_loss = F.binary_cross_entropy_with_logits(tooth.float()[:, 0], tooth_target)
    total = 2 * final_loss + first_loss + 1.5 * box_loss + 0.3 * tooth_loss
    return total, dict(caries=float(final_loss.detach()), box=float(box_loss.detach()), tooth=float(tooth_loss.detach()))
