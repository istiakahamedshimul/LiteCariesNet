"""Where the scripts read and write. Change the two main folders with --data and --work."""

import os


class Folders:
    def __init__(self, data="data", work="work"):
        self.data, self.work = data, work
        self.photographs = os.path.join(data, "photographs")
        self.cache = os.path.join(work, "cache")
        self.photo_table = os.path.join(work, "tables", "photographs.csv")
        self.box_table = os.path.join(work, "tables", "boxes.csv")
        self.people_table = os.path.join(work, "tables", "people.csv")
        self.development = os.path.join(work, "development")       # four-part cross-validation and its repeats
        self.final = os.path.join(work, "final")                   # trainings on all development people
        self.split_check = os.path.join(work, "split_check")
        self.designs = os.path.join(work, "design_variants")
        self.phone = os.path.join(work, "phone_test")
        self.scores = os.path.join(work, "scores")                 # tables with the results
        self.figures = os.path.join(work, "figures")
        self.cutoffs = os.path.join(self.scores, "cutoffs.json")
        self.downloads = os.path.join(work, "downloads")           # published starting weights

    def make(self, *names):
        for name in names:
            os.makedirs(getattr(self, name), exist_ok=True)
        return self


def add_folder_arguments(parser):
    parser.add_argument("--data", default="data", help="folder with the dataset (default: data)")
    parser.add_argument("--work", default="work", help="folder for everything the scripts write (default: work)")


def folders_from(arguments):
    return Folders(arguments.data, arguments.work)
