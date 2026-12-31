"""Step 1. Download the public photographs and labels (Zenodo record 14827784, CC BY 4.0) and check them."""

import argparse

import _start  # noqa: F401
from litecariesnet.folders import add_folder_arguments, folders_from
from litecariesnet.zenodo import download_dataset

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_folder_arguments(parser)
    download_dataset(folders_from(parser.parse_args()).data)
