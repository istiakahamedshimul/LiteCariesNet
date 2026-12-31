"""Step 5. Final trainings on all 475 development people, with three random starts (RT-DETR-L: one).

The detections on the people of the locked test are saved but not scored here.
"""

import argparse

import _start  # noqa: F401
from litecariesnet.folders import add_folder_arguments, folders_from
from litecariesnet.jobs import run_jobs
from litecariesnet.models import MAIN_MODELS
from litecariesnet.settings import LOCKED_PART


def final_jobs(models=MAIN_MODELS):
    return [(model, LOCKED_PART, start) for start in range(3) for model in models if not (start and model == "rtdetr-l")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_folder_arguments(parser)
    parser.add_argument("--models", nargs="+", default=list(MAIN_MODELS))
    parser.add_argument("--steps", type=int, help="fewer steps, only to try the program")
    arguments = parser.parse_args()
    folders = folders_from(arguments).make("final")
    extra = ["--data", folders.data, "--work", folders.work] + (["--steps", str(arguments.steps)] if arguments.steps else [])
    run_jobs(final_jobs(arguments.models), extra, folders.final)
