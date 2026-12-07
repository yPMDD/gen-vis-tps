"""Download only the Wikimedia files listed in the audit manifest."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import requests

from src.dataset import read_manifest, source_path


def download_sources(manifest, source_dir):
    sources = {row["source_id"]: row for row in read_manifest(manifest)}
    Path(source_dir).mkdir(parents=True, exist_ok=True)
    cached = 0
    with requests.Session() as session:
        session.headers["User-Agent"] = "GenVisZellige/0.1 (educational inpainting pilot)"
        for row in sources.values():
            destination = source_path(source_dir, row)
            expected_digest = row["sha256"]
            if destination.is_file() and sha256(destination.read_bytes()).hexdigest() == expected_digest:
                cached += 1
                continue
            response = session.get(row["download_url"], timeout=(10, 30))
            response.raise_for_status()
            if sha256(response.content).hexdigest() != expected_digest:
                raise ValueError(f"Source changed: {row['source_url']}")

            with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
                temporary_path = Path(handle.name)
            try:
                temporary_path.write_bytes(response.content)
                temporary_path.replace(destination)
            finally:
                temporary_path.unlink(missing_ok=True)
            time.sleep(0.25)
    print(f"{len(sources)} verified source images ({cached} already cached).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/zellige_pilot.csv")
    parser.add_argument("--source-dir", default="data/raw/wikimedia")
    args = parser.parse_args()
    download_sources(args.manifest, args.source_dir)
