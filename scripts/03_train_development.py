"""Step 3. Four-part cross-validation of all eight models on the development people (32 trainings).

Each development person is tested once, by models that never saw that person. Photographs of the locked test are not
opened. --repeats trains the four models with the best chance on a phone again with two other random starts (S3 Table).
"""

import argparse

import _start  # noqa: F401
from litecariesnet.folders import add_folder_arguments, folders_from
from litecariesnet.jobs import run_jobs
from litecariesnet.models import MAIN_MODELS
from litecariesnet.settings import PARTS

REPEATED = ("litecariesnet", "yolo11n", "yolov8n", "yolo26n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_folder_arguments(parser)
    parser.add_argument("--models", nargs="+", help="default: all eight, or with --repeats the four repeated ones")
    parser.add_argument("--repeats", action="store_true")
    parser.add_argument("--steps", type=int, help="fewer steps, only to try the program")
    arguments = parser.parse_args()
    folders = folders_from(arguments).make("development")
    models = arguments.models or (REPEATED if arguments.repeats else MAIN_MODELS)
    starts = (1, 2) if arguments.repeats else (0,)
    jobs = [(model, part, start) for start in starts for model in models for part in range(PARTS)]
    extra = ["--data", folders.data, "--work", folders.work] + (["--steps", str(arguments.steps)] if arguments.steps else [])
    run_jobs(jobs, extra, folders.development)
