"""Random changes of the training photographs, made on the GPU: flip, zoom, rotation, shift, light, color, blur, noise."""

import math

import torch
import torch.nn.functional as F

from .settings import IMAGE_HEIGHT as H
from .settings import IMAGE_WIDTH as W

MIN_VISIBLE = 0.4                       # a box is kept if at least this share of its area is still in the picture


def _random_map(count, uniform, device):
    """Matrix (old pixel -> new pixel) and zoom of every photograph."""
    flip = (torch.rand(count, device=device) < 0.5).float() * 2 - 1
    zoom = uniform(0.8, 1.3)
    angle = uniform(-10, 10) * math.pi / 180
    shift_x, shift_y = uniform(-0.12, 0.12) * W, uniform(-0.12, 0.12) * H
    cosine, sine = angle.cos() * zoom, angle.sin() * zoom
    matrix = torch.zeros(count, 2, 3, device=device)
    matrix[:, 0, 0], matrix[:, 0, 1] = cosine * flip, -sine
    matrix[:, 1, 0], matrix[:, 1, 1] = sine * flip, cosine
    center = torch.tensor([W / 2, H / 2], device=device)
    matrix[:, :, 2] = center + torch.stack([shift_x, shift_y], 1) - torch.einsum("bij,j->bi", matrix[:, :, :2], center)
    return matrix, zoom


def _sampling_grid(matrix):
    """The inverse of the map in the units of torch.nn.functional.affine_grid (-1 to 1)."""
    device, count = matrix.device, len(matrix)
    full = torch.eye(3, device=device).repeat(count, 1, 1)
    full[:, :2] = matrix
    inverse = torch.eye(3, device=device).repeat(count, 1, 1)
    inverse[:, :2] = torch.linalg.inv(full)[:, :2]
    to_pixels = torch.tensor([[W / 2, 0, W / 2], [0, H / 2, H / 2], [0, 0, 1.0]], device=device)
    to_units = torch.tensor([[2 / W, 0, -1.0], [0, 2 / H, -1.0], [0, 0, 1.0]], device=device)
    return torch.einsum("ij,bjk,kl->bil", to_units, inverse, to_pixels)[:, :2]


def _move_boxes(boxes, matrix, zoom):
    """New boxes: the turned center, the zoomed size, cut at the edge. Columns after the fourth are carried along."""
    extra, boxes = boxes[:, 4:], boxes[:, :4]
    if not len(boxes):
        return torch.cat([boxes, extra], 1)
    corners = torch.stack([boxes[:, [0, 1]], boxes[:, [2, 1]], boxes[:, [2, 3]], boxes[:, [0, 3]]], 1)
    corners = torch.einsum("ij,nkj->nki", matrix[:, :2], corners) + matrix[:, 2]
    center = (corners.amin(1) + corners.amax(1)) / 2
    size = (boxes[:, 2:] - boxes[:, :2]) * zoom
    moved = torch.cat([center - size / 2, center + size / 2], 1)
    cut = moved.clone()
    cut[:, 0::2] = moved[:, 0::2].clamp(0, W)
    cut[:, 1::2] = moved[:, 1::2].clamp(0, H)
    visible = (cut[:, 2:] - cut[:, :2]).clamp(min=0).prod(1) > MIN_VISIBLE * size.prod(1)
    return torch.cat([cut[visible], extra[visible]], 1)


def augment(photos, boxes, tooth_maps, chance):
    """chance: a random.Random, used for the choices that hold for the whole batch (blur)."""
    count, device = len(photos), photos.device

    def uniform(low, high):
        return torch.rand(count, device=device) * (high - low) + low

    def per_photo(values):
        return values.view(-1, 1, 1, 1)

    matrix, zoom = _random_map(count, uniform, device)
    grid = _sampling_grid(matrix)
    photos = F.grid_sample(photos - 114, F.affine_grid(grid, (count, 3, H, W), align_corners=False),
                           align_corners=False) + 114
    map_grid = F.affine_grid(grid, (count, 1, *tooth_maps.shape[1:]), align_corners=False)
    tooth_maps = F.grid_sample(tooth_maps[:, None], map_grid, align_corners=False)[:, 0].clamp(0, 1)
    matrix, zoom = matrix.cpu(), zoom.cpu()                           # a few numbers only: faster on the processor
    boxes = [_move_boxes(b, matrix[i], zoom[i]) for i, b in enumerate(boxes)]

    photos = photos * per_photo(uniform(0.55, 1.35))                  # brightness
    mean = photos.mean((1, 2, 3), keepdim=True)
    photos = (photos - mean) * per_photo(uniform(0.7, 1.3)) + mean    # contrast
    cast = torch.stack([uniform(-0.02, 0.14), uniform(-0.05, 0.05), uniform(-0.22, 0.08)], 1)
    photos = photos * (1 + cast * uniform(0, 1).view(-1, 1)).view(count, 3, 1, 1)      # color cast, mostly toward yellow
    gray = photos.mean(1, keepdim=True)
    photos = gray + (photos - gray) * per_photo(uniform(0.7, 1.3))    # saturation
    if chance.random() < 0.3:                                         # blur: make smaller and larger again
        height = chance.choice([160, 240, 320])
        small = F.interpolate(photos, size=(height, height * W // H), mode="bilinear", antialias=True)
        photos = F.interpolate(small, size=(H, W), mode="bilinear")
    noise = torch.randn_like(photos) * per_photo(uniform(0, 8))
    return (photos + noise).clamp(0, 255), boxes, tooth_maps
