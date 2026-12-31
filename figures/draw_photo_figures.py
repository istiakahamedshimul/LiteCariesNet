"""Figures 1 and 8. They show photographs, so they need the downloaded dataset (and, for Fig 8, a training).

    python figures/draw_photo_figures.py --dataset <photographs> --work work
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from style import plt, save

from litecariesnet.folders import add_folder_arguments, folders_from
from litecariesnet.jobs import is_done, load_predictions, weights_file
from litecariesnet.model import load_litecariesnet
from litecariesnet.models import PROPOSED
from litecariesnet.settings import IMAGE_HEIGHT, IMAGE_WIDTH, LOCKED_PART, SEED
from litecariesnet.study_data import load_study_data

TRUE, FOUND = "#008a17", "#f47230"
VIEWS = {"Maxillary_Occlusal": "Upper teeth", "Mandibular": "Lower teeth", "Frontal": "Front", "Left_Lateral": "Left side",
         "Right_Lateral": "Right side"}
NAMED_PHONES = {"SM-A235F": "Galaxy A23", "SM-A045F": "Galaxy A04", "SM-N985F": "Galaxy Note20 Ultra"}


def show_photo(axis, data, i):
    """Draw picture i without its gray border."""
    width, height, left, top = data.places[i]
    axis.imshow(data.pictures[i])
    axis.set_xlim(left, left + width)
    axis.set_ylim(top + height, top)


def show_boxes(axis, boxes, color, dashed=False):
    for left, top, right, bottom in boxes:
        shape = ((left, top), right - left, bottom - top)
        if not dashed:
            axis.add_patch(plt.Rectangle(*shape, fill=False, ec="white", lw=2.2))
        axis.add_patch(plt.Rectangle(*shape, fill=False, ec=color, lw=1.3, ls="--" if dashed else "-"))


def figure1(data, out):
    """Five views of one development person without and with a retractor, and one photograph of each named phone.
    The person and the photographs are drawn at random."""
    generator, photos = np.random.default_rng(SEED), data.photos
    main_part = photos[(data.part != LOCKED_PART) & (data.camera == "")]
    groups = ("no_retractors", "retractors")
    complete = [person for person, rows in main_part.groupby("person")
                if all(((rows["view"] == v) & (rows.group == g)).any() for g in groups for v in VIEWS)]
    figure, axes = plt.subplots(3, 5, figsize=(12, 6.6))
    for axis in axes.ravel():
        axis.axis("off")
    if complete:
        person = generator.choice(complete)
        for r, group in enumerate(groups):
            for c, (view, name) in enumerate(VIEWS.items()):
                i = photos.index[(data.person == person) & (data.view == view) & (photos.group == group)][0]
                show_photo(axes[r, c], data, i)
                show_boxes(axes[r, c], data.boxes[i], TRUE)
                axes[r, c].set_title(name if r == 0 else "", fontsize=9)
    for c, (camera, name) in enumerate(NAMED_PHONES.items()):
        rows = np.where((data.camera == camera) & (data.view == "Mandibular") & ~data.with_retractor)[0]
        if len(rows):
            i = generator.choice(rows)
            show_photo(axes[2, c], data, i)
            show_boxes(axes[2, c], data.boxes[i], TRUE)
            axes[2, c].set_title(name, fontsize=9)
    for r, name in enumerate(("No retractor", "With retractor", "By phone")):
        figure.text(0.005, 0.83 - 0.31 * r, name, rotation=90, va="center", fontsize=9)
    figure.tight_layout(rect=(0.02, 0.025, 1, 1))
    figure.text(0.02, 0.004, "Green: caries marked by the dentists. Zenodo 14827784, CC BY 4.0.", fontsize=7.5, color="#444444")
    save(figure, out, "fig1_input_photos")


def score_map(net, picture):
    """The score of LiteCariesNet at every place of the picture."""
    photo = torch.from_numpy(np.array(picture)).permute(2, 0, 1)[None].float()
    with torch.no_grad():
        score = net(photo, torch.zeros(1, dtype=torch.long))[0].sigmoid().float()
    return torch.nn.functional.interpolate(score, size=(IMAGE_HEIGHT, IMAGE_WIDTH), mode="bilinear")[0, 0].numpy()


def figure8(data, folders, out):
    """The photographs that step 7 drew at random, with the boxes and the score map of LiteCariesNet."""
    examples = pd.read_csv(os.path.join(folders.scores, "example_photographs.csv"))
    shown_from = pd.read_json(os.path.join(folders.scores, "shown_from_score.json"), typ="series")[PROPOSED]
    predictions = load_predictions(folders.final, PROPOSED, LOCKED_PART)["test"]
    net = load_litecariesnet(weights_file(folders.final, PROPOSED, LOCKED_PART))
    figure, axes = plt.subplots(3, 6, figsize=(13, 5.9))
    for axis in axes.ravel():
        axis.axis("off")
    for r, (group, rows) in enumerate(examples.groupby("group", sort=False)):
        axes[r, 0].set_title(group.capitalize(), loc="left", fontsize=9.5)
        for c, i in enumerate(rows.row):
            left, right = axes[r, 2 * c], axes[r, 2 * c + 1]
            scores, boxes = predictions[i]
            show_photo(left, data, i)
            show_boxes(left, data.boxes[i], TRUE)
            show_boxes(left, boxes[scores >= shown_from], FOUND, dashed=True)
            show_photo(right, data, i)
            values = score_map(net, data.pictures[i])
            image = right.imshow(values, cmap="magma", alpha=np.clip(values * 1.6, 0, 0.75), vmin=0, vmax=1)
            show_boxes(right, data.boxes[i], TRUE)
    figure.tight_layout(rect=(0, 0.045, 0.94, 1))
    figure.colorbar(image, cax=figure.add_axes((0.95, 0.3, 0.01, 0.4))).set_label("Score of the model at each place", fontsize=8)
    figure.text(0.01, 0.008, f"Green: boxes of the dentists. Orange, dashed: detections with score {shown_from:.2f} or more. Right of each "
                "photograph: score map. Zenodo 14827784, CC BY 4.0.", fontsize=7.5, color="#444444")
    save(figure, out, "fig8_examples_score_maps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_folder_arguments(parser)
    parser.add_argument("--out", default=os.path.join("work", "figures"))
    arguments = parser.parse_args()
    chosen = folders_from(arguments)
    study = load_study_data(chosen, include_locked=True)
    figure1(study, arguments.out)
    if is_done(chosen.final, PROPOSED, LOCKED_PART):
        figure8(study, chosen, arguments.out)
