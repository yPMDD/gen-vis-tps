"""Four-class Fashion-MNIST subset with a fixed split."""

import numpy as np
import torch
from torchvision.datasets import FashionMNIST


CLASS_IDS = (0, 1, 8, 9)
CLASS_NAMES = ("T-shirt/top", "Trouser", "Bag", "Ankle boot")
SPLITS = ("train", "validation", "test")
SEED = 42


class OfficialFashionMNIST(FashionMNIST):
    mirrors = ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"]


def source_data(split, root, download=False):
    if split not in SPLITS:
        raise ValueError(f"Expected split in {SPLITS}")
    return OfficialFashionMNIST(str(root), train=split != "test", download=download)


def split_indices(targets, split):
    rng = np.random.default_rng(SEED)
    indices, labels = [], []
    for label, class_id in enumerate(CLASS_IDS):
        candidates = np.flatnonzero(np.asarray(targets) == class_id)
        if split == "test":
            selected = candidates
        else:
            order = rng.permutation(candidates)
            selected = order[:4000] if split == "train" else order[4000:4500]
        indices.extend(selected.tolist())
        labels.extend([label] * len(selected))
    return torch.tensor(indices, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def load_split(split, root="data/raw"):
    source = source_data(split, root)
    indices, labels = split_indices(source.targets, split)
    images = source.data[indices, None].float().div_(127.5).sub_(1)
    return images, labels
