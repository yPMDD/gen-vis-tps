"""Fetch official Fashion-MNIST and record the four-class split manifest."""

import argparse
import csv
from pathlib import Path

from src.dataset import CLASS_IDS, CLASS_NAMES, SPLITS, source_data, split_indices


def prepare(root, manifest):
    source_data("train", root, download=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    split_entries = {}
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("split", "source_partition", "source_index", "label", "original_label", "class_name"))
        for split in SPLITS:
            source = source_data(split, root)
            indices, labels = split_indices(source.targets, split)
            partition = "test" if split == "test" else "train"
            split_entries[split] = set(indices.tolist())
            writer.writerows((split, partition, index, label, CLASS_IDS[label], CLASS_NAMES[label])
                             for index, label in zip(indices.tolist(), labels.tolist(), strict=True))
            print(f"{split}: {len(indices):,} images", flush=True)
    if split_entries["train"] & split_entries["validation"]:
        raise ValueError("Train and validation source indices overlap")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    args = parser.parse_args()
    prepare(args.root, args.manifest)
