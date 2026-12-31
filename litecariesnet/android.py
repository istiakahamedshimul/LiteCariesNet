"""Turn a trained model into a 32-bit TensorFlow Lite file for Android, and run such a file on this computer.

Every file takes one photograph (1 x 3 x 480 x 640, 32-bit numbers, colors 0 to 255) and gives two tables: the score of
every place, and its box as distances to the left, top, right and bottom side in cells. Drawing the boxes and removing
duplicates happens outside the file, in the same way for every model.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import LiteCariesNet, compare_with_reference
from .settings import IMAGE_HEIGHT, IMAGE_WIDTH, MAX_DETECTIONS, MIN_SCORE


class LiteCariesNetForPhone(nn.Module):
    """The same calculation as LiteCariesNet.detect, without the tooth map."""

    def __init__(self, net):
        super().__init__()
        self.net, self.cells, self.anchors = net, [net.cell], None

    def forward(self, photo):
        net = self.net
        fused = net.features(photo)
        caries = net.caries_block(fused)
        spread = net.reference_spread.abs()[:, :, None, None] + 0.05
        difference = compare_with_reference(caries, net.reference_mean[:, :, None, None], spread)
        score = net.first_score(caries) + net.correction(torch.cat([caries, difference], 1))
        sides = F.softplus(net.box_sides(net.box_block(fused)) + net.box_offset)
        return score.sigmoid().flatten(1), sides.flatten(2).transpose(1, 2)


class SSDLiteForPhone(nn.Module):
    """Scores and raw box numbers; the boxes are drawn from fixed starting boxes (anchors)."""

    def __init__(self, detector):
        super().__init__()
        from torchvision.models.detection.image_list import ImageList
        self.net, self.cells = detector.net.eval(), []
        photo = torch.zeros(1, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
        maps = list(self.net.backbone(photo).values())
        anchors = self.net.anchor_generator(ImageList(photo, [(IMAGE_HEIGHT, IMAGE_WIDTH)]), maps)[0]
        self.anchors = anchors.detach().numpy().astype("float32")

    def forward(self, photo):
        maps = list(self.net.backbone((photo / 255.0 - 0.5) / 0.5).values())
        out = self.net.head(maps)
        return out["cls_logits"].softmax(-1)[..., 1], out["bbox_regression"]


def for_phone(net):
    if isinstance(net, LiteCariesNet):
        return LiteCariesNetForPhone(net).eval()
    if type(net).__name__ == "SSDLite":
        return SSDLiteForPhone(net).eval()
    from compared_models.ultralytics_agpl.for_phone import YoloForPhone
    return YoloForPhone(net).eval()


# ---- From the two tables to detections. phone_test/detections.py repeats this without PyTorch -------
def place_centers(cells):
    """Center x, center y and cell size of every place."""
    grids = []
    for cell in cells:
        columns, rows = IMAGE_WIDTH // cell, IMAGE_HEIGHT // cell
        x, y = np.tile(np.arange(columns), rows), np.repeat(np.arange(rows), columns)
        grids.append(np.stack([(x + 0.5) * cell, (y + 0.5) * cell, np.full(columns * rows, cell)], 1))
    return np.concatenate(grids).astype("float32")


def boxes_from_sides(sides, centers):
    x, y, cell = centers.T
    sides = sides.reshape(-1, 4)
    return np.stack([x - sides[:, 0] * cell, y - sides[:, 1] * cell, x + sides[:, 2] * cell, y + sides[:, 3] * cell], 1)


def boxes_from_anchors(numbers, anchors):
    """As in torchvision: move and stretch the starting box, and cut it at the edge of the picture."""
    numbers = numbers.reshape(-1, 4)
    width, height = anchors[:, 2] - anchors[:, 0], anchors[:, 3] - anchors[:, 1]
    x = anchors[:, 0] + width / 2 + numbers[:, 0] / 10 * width
    y = anchors[:, 1] + height / 2 + numbers[:, 1] / 10 * height
    largest = np.log(1000 / 16)
    half_w = np.exp(np.minimum(numbers[:, 2] / 5, largest)) * width / 2
    half_h = np.exp(np.minimum(numbers[:, 3] / 5, largest)) * height / 2
    return np.stack([(x - half_w).clip(0, IMAGE_WIDTH), (y - half_h).clip(0, IMAGE_HEIGHT),
                     (x + half_w).clip(0, IMAGE_WIDTH), (y + half_h).clip(0, IMAGE_HEIGHT)], 1).astype("float32")


def detections_from_tables(scores, numbers, cells=None, anchors=None):
    import torchvision
    scores = scores.reshape(-1)
    if anchors is None:
        boxes = boxes_from_sides(numbers, place_centers(cells))
    else:
        boxes = boxes_from_anchors(numbers, anchors)
        best = np.argsort(-scores, kind="stable")[:300]
        scores, boxes = scores[best], boxes[best]
    keep = scores > MIN_SCORE
    scores, boxes = scores[keep], boxes[keep].astype("float32")
    order = torchvision.ops.nms(torch.from_numpy(boxes), torch.from_numpy(scores), 0.5)[:MAX_DETECTIONS].numpy()
    return scores[order], boxes[order]


# ---- TensorFlow Lite files -------------------------------------------------------------------
class FileRunner:
    """Runs a TensorFlow Lite file on this computer. Returns the table of scores and the table of box numbers."""

    def __init__(self, path, threads=4):
        from ai_edge_litert.interpreter import Interpreter
        self.interpreter = Interpreter(path, num_threads=threads)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        outputs = self.interpreter.get_output_details()
        self.outputs = sorted(outputs, key=lambda o: len(o["shape"]))              # scores have fewer dimensions
        self.scores_first = outputs.index(self.outputs[0]) == 0

    def __call__(self, photo):
        self.interpreter.set_tensor(self.input["index"], photo)
        self.interpreter.invoke()
        return [self.interpreter.get_tensor(output["index"]) for output in self.outputs]

    def layout(self):
        """Where the scores and the box numbers stand in the output that the program on the phone writes."""
        score_values, box_values = (int(np.prod(output["shape"])) for output in self.outputs)
        return dict(score_start=0 if self.scores_first else box_values, score_values=score_values,
                    box_start=score_values if self.scores_first else 0, box_values=box_values)


def as_input(picture):
    return np.ascontiguousarray(picture).transpose(2, 0, 1)[None].astype("float32")


def convert(net, path, pictures):
    """Write the file. Returns the converted model, the name of the input, and the largest difference in score between
    the file and the model on the given pictures."""
    import litert_torch
    wrapped = for_phone(net.cpu().float())
    litert_torch.convert(wrapped, (torch.from_numpy(as_input(pictures[0])),)).export(path)
    runner, difference = FileRunner(path), 0.0
    with torch.no_grad():
        for picture in pictures:
            expected = wrapped(torch.from_numpy(as_input(picture)))[0].numpy()
            difference = max(difference, float(np.abs(runner(as_input(picture))[0].reshape(-1) - expected.reshape(-1)).max()))
    signatures = runner.interpreter.get_signature_list()
    return wrapped, signatures[next(iter(signatures))]["inputs"][0], difference


def file_size_mb(path):
    return round(os.path.getsize(path) / 1e6, 2)
