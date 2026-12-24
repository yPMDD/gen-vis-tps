"""Prepare the selected ModelNet10 meshes and the LLFF T-Rex sequence."""

import csv
import io
from pathlib import Path
import shutil
import zipfile

import numpy as np
import requests
import trimesh


ROOT = Path("data/raw")
SOURCES = {
    "ModelNet10.zip": "https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip",
    "trex.zip": "https://huggingface.co/datasets/nerfbaselines/nerfbaselines-data/resolve/main/llff/trex.zip",
}
CLASSES = ("chair", "table")


def fetch(name):
    path = ROOT / name
    if not zipfile.is_zipfile(path):
        pending = path.with_suffix(".part")
        with requests.get(SOURCES[name], stream=True, timeout=(20, 60)) as response:
            response.raise_for_status()
            with pending.open("wb") as handle:
                shutil.copyfileobj(response.raw, handle)
        if not zipfile.is_zipfile(pending):
            raise ValueError(f"Invalid archive: {name}")
        pending.replace(path)
    return zipfile.ZipFile(path)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    with fetch("trex.zip") as archive:
        for name in archive.namelist():
            if name.startswith(("trex/images_8/", "trex/sparse/0/")) or name == "trex/license_CC_BY.txt":
                archive.extract(name, ROOT)

    records, clouds = [], []
    with fetch("ModelNet10.zip") as archive:
        for label, category in enumerate(CLASSES):
            for split, count in (("train", 350), ("test", 75)):
                prefix = f"ModelNet10/{category}/{split}/"
                paths = sorted(name for name in archive.namelist()
                               if name.startswith(prefix) and name.endswith(".off"))
                for path in rng.choice(paths, size=count, replace=False):
                    mesh = trimesh.load_mesh(io.BytesIO(archive.read(path)), file_type="off", process=False)
                    if not len(mesh.faces) or mesh.area <= 0:
                        raise ValueError(f"Degenerate ModelNet mesh: {path}")
                    points = trimesh.sample.sample_surface(mesh, 1024, seed=rng)[0]
                    points -= points.mean(axis=0)
                    points /= np.max(np.linalg.norm(points, axis=1))
                    records.append((path, category, split, label))
                    clouds.append(points)
    with Path("data/shapes.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("archive_member", "category", "split", "label"))
        writer.writerows(records)
    np.save(ROOT / "clouds.npy", np.asarray(clouds, dtype=np.float32))
    print(f"Prepared {len(clouds)} independent shapes with 1,024 points each.")


if __name__ == "__main__":
    main()
