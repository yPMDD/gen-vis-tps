"""Read the original MedMNIST+ 64-pixel DermaMNIST arrays."""

from pathlib import Path

import numpy as np


DEFAULT_PATH = Path("data/raw/dermamnist_64.npz")
CLASS_NAMES = (
    "actinic keratoses and intraepithelial carcinoma",
    "basal cell carcinoma",
    "benign keratosis-like lesions",
    "dermatofibroma",
    "melanoma",
    "melanocytic nevi",
    "vascular lesions",
)
SPLIT_SIZES = {"train": 7007, "val": 1003, "test": 2005}


def load_split(split, path=DEFAULT_PATH):
    """Return uint8 NHWC RGB images and flat int64 class labels."""
    if split == "validation":
        split = "val"
    if split not in SPLIT_SIZES:
        raise ValueError(f"Unknown split {split!r}. Use train, val, validation, or test.")
    with np.load(path, allow_pickle=False) as data:
        images = data[f"{split}_images"]
        labels = data[f"{split}_labels"].ravel().astype(np.int64)

    count = SPLIT_SIZES[split]
    if images.dtype != np.uint8 or images.shape != (count, 64, 64, 3):
        raise ValueError(f"Unexpected DermaMNIST images for {split}: {images.dtype} {images.shape}")
    if labels.shape != (count,) or not ((0 <= labels) & (labels < len(CLASS_NAMES))).all():
        raise ValueError(f"Invalid DermaMNIST labels for {split}")
    return images, labels
