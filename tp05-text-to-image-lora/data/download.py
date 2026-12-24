"""Recreate the licensed 512-pixel door dataset from its pinned Commons manifest."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

from PIL import Image, ImageOps
import requests


USER_AGENT = "GenVisDoors/1.0 (educational Wikimedia Commons dataset)"


def normalize(payload, center_x, center_y, source_crop=None):
    with Image.open(BytesIO(payload)) as original:
        rgb = ImageOps.exif_transpose(original).convert("RGB")
        if source_crop:
            rgb = rgb.crop(source_crop)
        square = ImageOps.fit(rgb, (512, 512), method=Image.Resampling.LANCZOS,
                              centering=(center_x, center_y))
        buffer = BytesIO()
        square.save(buffer, format="JPEG", quality=94, subsampling=0)
    return buffer.getvalue()


def fetch(session, url):
    for attempt in range(4):
        try:
            response = session.get(url, timeout=(10, 45))
            response.raise_for_status()
            return response.content
        except requests.RequestException as error:
            status = error.response.status_code if error.response is not None else None
            if attempt == 3 or status in (401, 403, 404):
                raise
            retry = error.response.headers.get("Retry-After", "") if error.response is not None else ""
            time.sleep(int(retry) if retry.isdecimal() else 2 ** attempt)


def prepare(manifest, project):
    project = Path(project).resolve()
    image_directory = (project / "data/raw/images").resolve()
    image_directory.mkdir(parents=True, exist_ok=True)
    with Path(manifest).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("The dataset manifest is empty")
    cached = 0
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        for row in rows:
            path = (project / row["relative_path"]).resolve()
            if not path.is_relative_to(image_directory):
                raise ValueError(f"Image path is outside the dataset directory: {path}")
            if path.is_file() and sha256(path.read_bytes()).hexdigest() == row["sha256"]:
                cached += 1
                continue
            source = fetch(session, row["download_url"])
            if sha256(source).hexdigest() != row["source_sha256"]:
                raise ValueError(f"Commons source bytes changed: {row['source_url']}")
            crop = row.get("source_crop", "")
            source_crop = tuple(int(value) for value in crop.split(",")) if crop else None
            prepared = normalize(source, float(row["crop_center_x"]), float(row["crop_center_y"]), source_crop)
            if sha256(prepared).hexdigest() != row["sha256"]:
                raise ValueError(f"Prepared bytes differ. Use the pinned Pillow version: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(prepared)
            try:
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            time.sleep(0.25)
    print(f"Verified {len(rows)} door images at 512×512 ({cached} already cached).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--project", type=Path, default=Path("."))
    args = parser.parse_args()
    prepare(args.manifest, args.project)
