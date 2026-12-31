"""Train one model once, and save its weights and its detections on the test part.

The steps 3, 5, 6, 8 and 11 call this script. By hand:
    python scripts/train_one.py --model litecariesnet --part 0 --out work/development
"""

import argparse
import os
import pickle
import time

import torch

import _start  # noqa: F401
from litecariesnet.folders import add_folder_arguments, folders_from
from litecariesnet.jobs import prediction_file, weights_file
from litecariesnet.model import parameter_count
from litecariesnet.settings import LOCKED_PART, TrainingSettings, random_start
from litecariesnet.study_data import load_study_data
from litecariesnet.training import predict, train


def training_ideas(name, data, part, folders, arguments):
    """Teacher, look-alikes and extra draws, only for the design variants with a "+" in their name."""
    if "+" not in name:
        return {}
    from design_variants.training_ideas import Lookalikes, Teacher, extra_draws
    from litecariesnet.models import make_model
    import pandas as pd
    ideas = {}
    if "+distill" in name:
        teacher = make_model("yolov8s", folders.downloads, pretrained=False)
        teacher.load_state_dict(torch.load(weights_file(arguments.out, "yolov8s", part), map_location="cpu", weights_only=True))
        ideas["teacher"] = Teacher(teacher.to("cuda" if torch.cuda.is_available() else "cpu"))
    if "+lookalike" in name:
        marks = pd.read_pickle(os.path.join(arguments.out, f"lookalike_marks_part{part}.pkl"))
        ideas["lookalikes"] = Lookalikes(marks, data)
    if "+lookalike" in name or "+balance" in name:
        ideas["extra_people"] = extra_draws(data, ideas.get("lookalikes"))
    return ideas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_folder_arguments(parser)
    parser.add_argument("--model", required=True)
    parser.add_argument("--part", type=int, required=True, help="0 to 3: test part; -1: final training for the locked test")
    parser.add_argument("--repeat", type=int, default=0, help="0, 1, 2: random start")
    parser.add_argument("--out", required=True)
    parser.add_argument("--short", action="store_true", help="2,500 steps, as in the short design rounds")
    parser.add_argument("--steps", type=int, help="another number of steps, to try the program")
    parser.add_argument("--own-split", help="file with another split (step 8)")
    arguments = parser.parse_args()
    folders = folders_from(arguments)
    os.makedirs(arguments.out, exist_ok=True)

    settings = TrainingSettings.short() if arguments.short else TrainingSettings.full()
    if arguments.steps:
        settings = TrainingSettings(steps=arguments.steps, warmup_steps=min(300, max(1, arguments.steps // 10)))
    data = load_study_data(folders, include_locked=arguments.part == LOCKED_PART, own_split=arguments.own_split)
    started = time.time()
    net, kept_aside = train(data, arguments.model, arguments.part, random_start(arguments.part, arguments.repeat), settings,
                            folders.downloads, **training_ideas(arguments.model, data, arguments.part, folders, arguments))
    test_rows = data.rows(part=arguments.part)
    result = dict(model=arguments.model, part=arguments.part, repeat=arguments.repeat,
                  test=predict(net, data, test_rows), kept_aside=sorted(kept_aside),
                  parameters=parameter_count(net), minutes=(time.time() - started) / 60)
    torch.save(net.state_dict(), weights_file(arguments.out, arguments.model, arguments.part, arguments.repeat))
    with open(prediction_file(arguments.out, arguments.model, arguments.part, arguments.repeat), "wb") as handle:
        pickle.dump(result, handle)


if __name__ == "__main__":
    main()
