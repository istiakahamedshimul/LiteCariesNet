"""Step 9. Android files (32-bit) of the first final training of every model except RT-DETR-L, and the package for the phones.

Writes work/phone_test with models, photographs of the locked test, cut-offs, and the scores that the same files give on
this computer, and work/scores/android_files.csv (Table 6). Needs the packages in requirements-android.txt.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

import _start  # noqa: F401
from litecariesnet import android
from litecariesnet.folders import add_folder_arguments, folders_from
from litecariesnet.jobs import weights_file
from litecariesnet.models import MAIN_MODELS, make_model
from litecariesnet.scoring import average_precision, match_detections
from litecariesnet.settings import LOCKED_PART
from litecariesnet.study_data import load_study_data

PHONE_MODELS = tuple(m for m in MAIN_MODELS if m != "rtdetr-l")
STEADY_USE = ("litecariesnet", "yolo11n", "yolov8s")                  # models of the five-minute test


def plain_map50(data, predictions):
    matched = match_detections(predictions, data.boxes)
    return average_precision(matched.hit.values, np.ones(len(matched)), data.box_count[list(predictions)].sum())


def run_file(path, data, rows, wrapped):
    runner = android.FileRunner(path)
    found = {i: android.detections_from_tables(*runner(android.as_input(data.pictures[i])), wrapped.cells, wrapped.anchors)
             for i in rows}
    return found, runner.layout()


def one_core_time(path, picture, runs=5):
    runner, photo = android.FileRunner(path, threads=1), android.as_input(picture)
    runner(photo)
    started = time.time()
    for _ in range(runs):
        runner(photo)
    return round((time.time() - started) / runs * 1000)


def photo_name(data, i):
    return f"{data.person[i]}_{data.view[i]}_{i}.jpg"


def export_model(model, data, folders, cutoffs):
    """Convert one model and test its file. Returns its entry for models.json and the expected scores."""
    test = data.rows(LOCKED_PART, retractor=False)
    net = make_model(model, folders.downloads, pretrained=False)
    net.load_state_dict(torch.load(weights_file(folders.final, model, LOCKED_PART), map_location="cpu", weights_only=True))
    path = os.path.join(folders.phone, "models", model + ".tflite")
    wrapped, input_name, difference = android.convert(net.eval(), path, np.array(data.pictures[data.rows(part=0)[:4]]))
    print(f"{model}: largest difference in score between the file and the model: {difference:.7f}", flush=True)
    if wrapped.anchors is not None:
        np.save(os.path.join(folders.phone, "models", model + "_anchors.npy"), wrapped.anchors)
    found, layout = run_file(path, data, test, wrapped)
    entry = dict(name=model, file=f"models/{model}.tflite", input=input_name, cells=wrapped.cells,
                 anchors=f"models/{model}_anchors.npy" if wrapped.anchors is not None else None,
                 cutoff_low=cutoffs[model]["low"], cutoff_high=cutoffs[model]["high"], steady_use=model in STEADY_USE,
                 megabytes=android.file_size_mb(path), map50_locked=plain_map50(data, found),
                 ms_one_server_core=one_core_time(path, data.pictures[0]), **layout)
    return entry, {photo_name(data, i): ([float(s) for s in found[i][0][:3]] + [0.0] * 3)[:3] for i in test}


def write_people(data, folders):
    test, people = data.rows(LOCKED_PART, retractor=False), {}
    for i in test:
        shutil.copy(os.path.join(folders.photographs, data.photos.path[i]), os.path.join(folders.phone, "photographs", photo_name(data, i)))
        person = people.setdefault(data.person[i], dict(caries=int(data.has_caries([data.person[i]])[0]), photographs=[]))
        person["photographs"].append(dict(file=photo_name(data, i), view=data.view[i],
                                          boxes=[[round(float(v), 1) for v in b] for b in data.boxes[i]]))
    return people


def save_json(folder, name, content):
    with open(os.path.join(folder, name), "w", encoding="utf-8") as handle:
        json.dump(content, handle, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_folder_arguments(parser)
    parser.add_argument("--models", nargs="+", default=list(PHONE_MODELS))
    parser.add_argument("--only", help=argparse.SUPPRESS)             # one model in a process of its own, to free its memory
    arguments = parser.parse_args()
    folders = folders_from(arguments).make("phone", "scores")
    for name in ("models", "photographs", "parts"):
        os.makedirs(os.path.join(folders.phone, name), exist_ok=True)
    if arguments.only:
        with open(folders.cutoffs, encoding="utf-8") as handle:
            cutoffs = json.load(handle)
        result = export_model(arguments.only, load_study_data(folders, include_locked=True), folders, cutoffs)
        save_json(os.path.join(folders.phone, "parts"), arguments.only + ".json", result)
        raise SystemExit
    entries, expected = [], {}
    for model in arguments.models:
        subprocess.run([sys.executable, __file__, "--data", folders.data, "--work", folders.work, "--only", model], check=True)
        with open(os.path.join(folders.phone, "parts", model + ".json"), encoding="utf-8") as handle:
            entry, expected[model] = json.load(handle)
        entries.append(entry)
    save_json(folders.phone, "models.json", entries)
    save_json(folders.phone, "expected.json", expected)
    save_json(folders.phone, "people.json", write_people(load_study_data(folders, include_locked=True), folders))
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phone_test")
    for name in ("phone_test.py", "detections.py", "README.md"):
        shutil.copy(os.path.join(here, name), folders.phone)
    shutil.rmtree(os.path.join(folders.phone, "parts"))
    table = pd.DataFrame(entries)[["name", "megabytes", "map50_locked", "ms_one_server_core"]]
    table.to_csv(f"{folders.scores}/android_files.csv", index=False)
    print(table.round(4).to_string())
