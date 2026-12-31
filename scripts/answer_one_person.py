"""One of three answers for one person, from one or more photographs of the teeth.

    python scripts/answer_one_person.py photo1.jpg photo2.jpg --weights weights/litecariesnet.pt --draw answer

For research only. This is not a medical device, and "no visible caries" does not mean that the teeth are healthy.
"""

import argparse
import json
import os

import cv2
import numpy as np
import torch

import _start  # noqa: F401
from litecariesnet.images import prepare_photo
from litecariesnet.model import load_litecariesnet
from litecariesnet.person_answer import message, person_score
from litecariesnet.training import remove_duplicates

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def find_caries(net, picture):
    photo = torch.from_numpy(picture.copy()).permute(2, 0, 1)[None].float()
    with torch.no_grad():
        scores, boxes = net.detect(photo, torch.zeros(1, dtype=torch.long))
    return remove_duplicates(scores[0], boxes[0])


def draw(picture, scores, boxes, from_score, path):
    image = cv2.cvtColor(picture, cv2.COLOR_RGB2BGR)
    for score, box in zip(scores, boxes):
        if score >= from_score:
            left, top, right, bottom = (int(round(float(v))) for v in box)
            cv2.rectangle(image, (left, top), (right, bottom), (48, 114, 244), 2)
            cv2.putText(image, f"{score:.2f}", (left, max(12, top - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (48, 114, 244), 1)
    cv2.imwrite(path, image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photographs", nargs="+")
    parser.add_argument("--weights", default=os.path.join(ROOT, "weights", "litecariesnet.pt"))
    parser.add_argument("--cutoffs", default=os.path.join(ROOT, "results", "cutoffs.json"))
    parser.add_argument("--draw", help="folder for pictures with the detections")
    parser.add_argument("--from-score", type=float, default=0.4, help="weakest detection to draw (default: 0.4)")
    arguments = parser.parse_args()
    net = load_litecariesnet(arguments.weights)
    with open(arguments.cutoffs, encoding="utf-8") as handle:
        cutoffs = json.load(handle)["litecariesnet"]
    all_scores = []
    for path in arguments.photographs:
        picture, _, _ = prepare_photo(path)
        scores, boxes = find_caries(net, np.asarray(picture))
        all_scores.append(scores)
        print(f"{path}: strongest detections {[round(float(s), 2) for s in scores[:3]]}")
        if arguments.draw:
            os.makedirs(arguments.draw, exist_ok=True)
            name = os.path.splitext(os.path.basename(path))[0] + ".png"
            draw(picture, scores, boxes, arguments.from_score, os.path.join(arguments.draw, name))
    score = person_score(all_scores)
    print(f"score of the person {score:.3f}: {message(score, cutoffs['low'], cutoffs['high'])}")
