"""Download and verify the official DermaMNIST 64 × 64 archive."""

import argparse
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from src.dataset import DEFAULT_PATH


URL = "https://zenodo.org/records/10519652/files/dermamnist_64.npz?download=1"
MD5 = "b70a2f5635c6199aeaa28c31d7202e1f"


def matches_checksum(path):
    with path.open("rb") as handle:
        return file_digest(handle, "md5").hexdigest() == MD5


def download(destination=DEFAULT_PATH):
    destination = Path(destination)
    if destination.is_file() and matches_checksum(destination):
        print(f"Verified cached archive: {destination}")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(URL, headers={"User-Agent": "gen-vis-tps/1.0 (educational DermaMNIST benchmark)"})
    with NamedTemporaryFile(dir=destination.parent, suffix=".partial", delete=False) as handle:
        partial = Path(handle.name)
    try:
        with urlopen(request, timeout=90) as response, partial.open("wb") as handle:
            copyfileobj(response, handle)
        if not matches_checksum(partial):
            raise ValueError("Downloaded data does not match the MD5 published by Zenodo")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Verified downloaded archive: {destination}")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH)
    download(parser.parse_args().output)
