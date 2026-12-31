"""Download of the public dataset (Zenodo record 14827784, CC BY 4.0)."""

import hashlib
import io
import os
import subprocess
import zipfile

import requests

RECORD = "14827784"
RECORD_API = f"https://zenodo.org/api/records/{RECORD}"
DATASET_FILE = "Dataset.zip"
BENCHMARK_FILE = "Benchmarking Dataset.zip"


def record_files():
    """Name -> size, checksum and address of every file in the record."""
    files = requests.get(RECORD_API, timeout=60).json()["files"]
    return {entry["key"]: entry for entry in files}


def md5_of(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def download_dataset(folder):
    """Download, check and unpack the photographs and labels. Returns the folder with the files."""
    os.makedirs(folder, exist_ok=True)
    target = os.path.join(folder, "photographs")
    if os.path.isdir(target):
        print("already unpacked:", target)
        return target
    entry = record_files()[DATASET_FILE]
    archive = os.path.join(folder, DATASET_FILE)
    if not (os.path.exists(archive) and os.path.getsize(archive) == entry["size"]):
        address = f"https://zenodo.org/records/{RECORD}/files/{DATASET_FILE}?download=1"
        subprocess.run(["curl", "-L", "--fail", "--retry", "8", "-C", "-", "-o", archive, address], check=True)
    if not entry["checksum"].endswith(md5_of(archive)):
        raise SystemExit(f"{archive} is damaged (checksum differs). Delete it and start again.")
    with zipfile.ZipFile(archive) as packed:
        packed.extractall(target + ".part")
    os.rename(target + ".part", target)
    print("unpacked:", target)
    return target


class RemoteFile(io.RawIOBase):
    """A file on a server that is read piece by piece, so that a large archive need not be downloaded."""

    def __init__(self, address, size):
        self.address, self.size, self.position = address, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = {0: offset, 1: self.position + offset, 2: self.size + offset}[whence]
        return self.position

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        header = {"Range": f"bytes={self.position}-{self.position + count - 1}"}
        answer = requests.get(self.address, headers=header, timeout=120)
        if answer.status_code != 206:
            raise OSError(f"the server did not send a part of the file (status {answer.status_code})")
        buffer[: len(answer.content)] = answer.content
        self.position += len(answer.content)
        return len(answer.content)


def published_split():
    """List of (split, file name without ending) of the benchmark published with the dataset."""
    entry = record_files()[BENCHMARK_FILE]
    remote = io.BufferedReader(RemoteFile(entry["links"]["self"], entry["size"]), 1 << 20)
    rows = []
    for item in zipfile.ZipFile(remote).infolist():
        if item.filename.lower().endswith(".jpg"):
            split = next(part for part in item.filename.split("/") if part in ("train", "test", "valid"))
            rows.append((split, os.path.splitext(os.path.basename(item.filename))[0]))
    return rows
