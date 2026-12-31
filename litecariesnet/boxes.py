"""Box geometry shared by the models."""

import torch

from .settings import IMAGE_HEIGHT, IMAGE_WIDTH


def cell_centers(cell, device):
    """Center (x, y) of every cell, row by row."""
    y, x = torch.meshgrid(torch.arange(IMAGE_HEIGHT // cell), torch.arange(IMAGE_WIDTH // cell), indexing="ij")
    return torch.stack([(x + 0.5) * cell, (y + 0.5) * cell], -1).view(-1, 2).float().to(device)


def sides_to_boxes(sides):
    """Distances (left, top, right, bottom) of every cell -> corners of the boxes."""
    centers = cell_centers(IMAGE_WIDTH // sides.shape[-1], sides.device)
    flat = sides.float().flatten(2).transpose(1, 2)
    return torch.cat([centers - flat[..., :2], centers + flat[..., 2:]], -1)


def relative_distance(centers, boxes):
    """Distance of every cell center from the center of every box, as a share of the box size."""
    middle = (boxes[..., :2] + boxes[..., 2:4]) / 2
    size = (boxes[..., 2:4] - boxes[..., :2]).clamp(min=1)
    return ((centers[None, None] - middle[:, :, None]).abs() / size[:, :, None]).amax(-1)


def overlap_and_giou(first, second):
    """Intersection over union, and generalized intersection over union."""
    low = torch.max(first[..., :2], second[..., :2])
    high = torch.min(first[..., 2:], second[..., 2:])
    shared = (high - low).clamp(min=0).prod(-1)
    area_first = (first[..., 2:] - first[..., :2]).clamp(min=0).prod(-1)
    area_second = (second[..., 2:] - second[..., :2]).prod(-1)
    union = area_first + area_second - shared + 1e-6
    outer = torch.max(first[..., 2:], second[..., 2:]) - torch.min(first[..., :2], second[..., :2])
    outer = outer.prod(-1) + 1e-6
    overlap = shared / union
    return overlap, overlap - (outer - union) / outer


def pad_boxes(boxes, device):
    """List of box arrays -> one tensor (photographs, most boxes, columns) and a mask of the real boxes."""
    most = max(1, max(map(len, boxes)))
    columns = max([4] + [b.shape[1] for b in boxes])
    padded = torch.zeros(len(boxes), most, columns)
    real = torch.zeros(len(boxes), most, dtype=torch.bool)
    for i, b in enumerate(boxes):
        if len(b):
            padded[i, :len(b)] = b
            real[i, :len(b)] = True
    return padded.to(device), real.to(device)
