"""From the two output tables of a phone file to detections, mAP50 and one answer per person.

Needs NumPy only (and Pillow and OpenCV to prepare photographs), so that the phone test runs on any computer without
PyTorch. The steps are the same as in litecariesnet/android.py and litecariesnet/scoring.py; tests/ compares the two.
"""

import numpy as np

HEIGHT, WIDTH = 480, 640
MIN_SCORE, DUPLICATE_OVERLAP, MAX_DETECTIONS, MATCH_OVERLAP = 0.01, 0.5, 50, 0.5
ANSWERS = ("No visible caries found. See a dentist if you have pain.",
           "Not sure. Take the photograph again or ask a health assistant.",
           "Possible caries found. Please see a dentist.")


def prepare_photo(path):
    """Whole photograph fitted into 640 x 480 with a gray border, as 3 x 480 x 640 numbers from 0 to 255."""
    import cv2
    from PIL import Image
    pixels = np.asarray(Image.open(path).convert("RGB"))
    height, width = pixels.shape[:2]
    scale = min(WIDTH / width, HEIGHT / height)
    new_width, new_height = int(round(width * scale)), int(round(height * scale))
    resized = cv2.resize(pixels, (new_width, new_height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    picture = np.full((HEIGHT, WIDTH, 3), 114, "uint8")
    top, left = (HEIGHT - new_height) // 2, (WIDTH - new_width) // 2
    picture[top:top + new_height, left:left + new_width] = resized
    return picture.transpose(2, 0, 1).astype("float32")


def _overlap(box, others):
    shared = np.clip(np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2]), 0, None).prod(1)
    return shared / ((box[2:] - box[:2]).prod() + (others[:, 2:] - others[:, :2]).prod(1) - shared)


def _boxes_from_sides(numbers, cells):
    boxes, start = [], 0
    for cell in cells:
        columns, rows = WIDTH // cell, HEIGHT // cell
        x = (np.tile(np.arange(columns), rows) + 0.5) * cell
        y = (np.repeat(np.arange(rows), columns) + 0.5) * cell
        left, top, right, bottom = (numbers[start:start + columns * rows] * cell).T
        boxes.append(np.stack([x - left, y - top, x + right, y + bottom], 1))
        start += columns * rows
    return np.concatenate(boxes)


def _boxes_from_anchors(numbers, anchors):
    width, height = anchors[:, 2] - anchors[:, 0], anchors[:, 3] - anchors[:, 1]
    x = anchors[:, 0] + width / 2 + numbers[:, 0] / 10 * width
    y = anchors[:, 1] + height / 2 + numbers[:, 1] / 10 * height
    largest = np.log(1000 / 16)
    half_w = np.exp(np.minimum(numbers[:, 2] / 5, largest)) * width / 2
    half_h = np.exp(np.minimum(numbers[:, 3] / 5, largest)) * height / 2
    return np.stack([(x - half_w).clip(0, WIDTH), (y - half_h).clip(0, HEIGHT),
                     (x + half_w).clip(0, WIDTH), (y + half_h).clip(0, HEIGHT)], 1)


def detections(scores, numbers, cells=None, anchors=None):
    """Scores and boxes of the detections, strongest first, without duplicates."""
    numbers = numbers.reshape(-1, 4)
    if anchors is None:
        boxes = _boxes_from_sides(numbers, cells)
    else:
        boxes = _boxes_from_anchors(numbers, anchors)
        best = np.argsort(-scores, kind="stable")[:300]
        scores, boxes = scores[best], boxes[best]
    keep = scores > MIN_SCORE
    scores, boxes = scores[keep], boxes[keep]
    order = np.argsort(-scores, kind="stable")
    scores, boxes = scores[order], boxes[order]
    kept = []
    for i in range(len(scores)):
        if len(kept) == MAX_DETECTIONS:
            break
        if not kept or (_overlap(boxes[i], boxes[kept]) <= DUPLICATE_OVERLAP).all():
            kept.append(i)
    return scores[kept], boxes[kept]


def map50(found, true_boxes):
    """found: photograph -> (scores, boxes); true_boxes: photograph -> the dentists' boxes."""
    rows = []
    for photo, (scores, boxes) in found.items():
        true = np.array(true_boxes[photo], float).reshape(-1, 4)
        used = np.zeros(len(true), bool)
        for k in np.argsort(-scores, kind="stable"):
            hit = 0
            if len(true):
                share = _overlap(boxes[k], true)
                share[used] = 0
                best = int(share.argmax())
                hit = int(share[best] >= MATCH_OVERLAP)
                used[best] |= bool(hit)
            rows.append((scores[k], hit))
    count = sum(len(true_boxes[photo]) for photo in found)
    if not rows or not count:
        return None
    rows = np.array(rows)
    right = np.cumsum(rows[np.argsort(-rows[:, 0], kind="stable"), 1])
    precision = np.maximum.accumulate((right / np.arange(1, len(right) + 1))[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0, right / count]) * precision))


def person_score(strongest_of_each_photo):
    """Mean of the three highest scores over all photographs of the person."""
    pooled = sorted((s for scores in strongest_of_each_photo for s in list(scores)[:3]), reverse=True)
    return sum((pooled + [0.0] * 3)[:3]) / 3


def answer(score, low, high):
    return 0 if score < low else 2 if score >= high else 1


def count_answers(answers, caries):
    names = {2: "see a dentist", 1: "not sure", 0: "no visible caries"}
    return {f"{group}: {names[k]}": sum(a == k and c == flag for a, c in zip(answers, caries))
            for flag, group in ((1, "caries"), (0, "no caries")) for k in (2, 1, 0)}
