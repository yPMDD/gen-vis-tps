import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def read_manifest(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    sample_ids = set()
    group_splits = {}
    source_groups = {}
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id in sample_ids:
            raise ValueError(f"Duplicate sample: {sample_id}")
        sample_ids.add(sample_id)

        group = row["group"]
        split = row["split"]
        if group_splits.setdefault(group, split) != split:
            raise ValueError(f"Group appears in multiple splits: {group}")
        source_id = row["source_id"]
        if source_groups.setdefault(source_id, group) != group:
            raise ValueError(f"Source appears in multiple groups: {source_id}")
    if not rows:
        raise ValueError(f"Empty dataset manifest: {path}")
    return rows


def source_path(source_dir, row):
    return Path(source_dir) / f'{row["source_id"]}.jpg'


def load_crop(row, source_dir, image_size):
    left, top, side = (int(row[key]) for key in ("left", "top", "side"))
    with Image.open(source_path(source_dir, row)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if not (
            left >= 0 and top >= 0 and side >= image_size
            and left + side <= image.width and top + side <= image.height
        ):
            raise ValueError(f'Invalid crop for {row["sample_id"]}')
        crop = image.crop((left, top, left + side, top + side))
        return np.asarray(crop.resize((image_size, image_size), Image.Resampling.LANCZOS))
