"""Step 2. Find out which photographs belong to one person, and divide the people into development and locked test."""

import argparse
import os

import pandas as pd

import _start  # noqa: F401
from litecariesnet.folders import add_folder_arguments, folders_from
from litecariesnet.people import assign_people, describe
from litecariesnet.photo_table import build_photo_table

REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "locked_test_people.csv")


def check_against_study(people):
    """Are the people of the locked test the same as in the article?"""
    study = set(pd.read_csv(REFERENCE).person)
    here = set(people[people.part < 0].person)
    if here == study:
        print("The locked test holds the same 176 people as in the article.")
    else:
        print(f"WARNING: the locked test differs from the article: {len(here - study)} people more, {len(study - here)} missing.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_folder_arguments(parser)
    parser.add_argument("--first-list", action="store_true",
                        help="list of people before cut visits were joined (first design rounds only, S5 Table)")
    arguments = parser.parse_args()
    folders = folders_from(arguments).make("scores")
    os.makedirs(os.path.dirname(folders.photo_table), exist_ok=True)
    photos, boxes = build_photo_table(folders.photographs)
    print(f"{len(photos)} photographs and {len(boxes)} boxes read")
    photos, people = assign_people(photos, join_cut_visits=not arguments.first_list)
    photos.to_csv(folders.photo_table, index=False)
    boxes.to_csv(folders.box_table, index=False)
    people.to_csv(folders.people_table, index=False)
    print(describe(photos, people))
    if not arguments.first_list:
        check_against_study(people)
