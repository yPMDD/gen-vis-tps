"""Load fixed SR benchmark splits and create modcropped bicubic image pairs."""

from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image


SCALES = (2, 4)
FOLDERS = {
    "train": "DIV2K_train_HR",
    "validation": "DIV2K_valid_HR",
    "set5": "Set5",
    "set14": "Set14",
}
IMAGE_IDS = {"train": range(1, 201), "validation": range(801, 851)}


def list_images(split, root="data/raw"):
    """Return the prepared paths for train, validation, Set5, or Set14."""
    split = split.lower()
    if split == "val":
        split = "validation"
    if split not in FOLDERS:
        raise ValueError(f"Unknown SR split {split!r}. Use train, validation, Set5, or Set14.")
    folder = Path(root) / FOLDERS[split]
    if split in IMAGE_IDS:
        paths = [folder / f"{index:04d}.png" for index in IMAGE_IDS[split]]
        paths = [path for path in paths if path.is_file()]
    else:
        paths = sorted(path for path in folder.glob("*.png") if path.is_file())
    if not paths:
        raise FileNotFoundError(f"No images in {folder}. Run `python -m data.download` from TP3.")
    return paths


def make_pair(image, scale):
    """Return Pillow RGB (LR, HR), trimming the right and bottom edges first."""
    if scale not in SCALES:
        raise ValueError(f"Scale must be one of {SCALES}")
    width, height = image.size
    width -= width % scale
    height -= height % scale
    if min(width, height) == 0:
        raise ValueError("HR image must be at least one scale factor in both dimensions")
    target = image.crop((0, 0, width, height)).convert("RGB")
    low = target.resize((width // scale, height // scale), Image.Resampling.BICUBIC)
    return low, target


def bicubic_upscale(image, scale):
    """Use the same Pillow bicubic convention as make_pair for the baseline."""
    if scale not in SCALES:
        raise ValueError(f"Scale must be one of {SCALES}")
    width, height = image.size
    return image.convert("RGB").resize((width * scale, height * scale), Image.Resampling.BICUBIC)


class RandomPatchDataset:
    """Sample paired LR and HR patches without pre-decoding a complete split."""

    def __init__(self, split, scale, patch_size, samples, seed, root="data/raw", cache_size=4,
                 patches_per_image=4):
        if scale not in SCALES or patch_size < scale or patch_size % scale:
            raise ValueError("Patch width must be positive and divisible by scale 2 or 4")
        if samples <= 0 or seed < 0 or cache_size < 0 or patches_per_image <= 0:
            raise ValueError("Use positive sample and patch counts and nonnegative seed and cache size")
        self.paths = list_images(split, root)
        self.scale = scale
        self.patch_size = patch_size
        self.samples = samples
        self.seed = seed
        self.cache_size = cache_size
        self.patches_per_image = patches_per_image
        self.cache = OrderedDict()
        self.set_epoch(0)

    def set_epoch(self, epoch):
        """Change the patch coordinates and source order deterministically."""
        if epoch < 0:
            raise ValueError("Epoch must be nonnegative")
        self.epoch = epoch
        self.source_order = np.random.default_rng((self.seed, epoch)).permutation(len(self.paths))

    def __len__(self):
        return self.samples

    def source_image(self, path):
        if path not in self.cache:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
            if self.cache_size == 0:
                return rgb
            self.cache[path] = rgb
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(path)
        return self.cache[path]

    def __getitem__(self, index):
        import torch

        if not 0 <= index < self.samples:
            raise IndexError(index)
        source_index = int(self.source_order[index // self.patches_per_image % len(self.paths)])
        path = self.paths[source_index]
        image = self.source_image(path)
        side = self.patch_size
        if min(image.size) < side:
            raise ValueError(f"Requested {side}-pixel patch is larger than {path} {image.size}")
        rng = np.random.default_rng((self.seed, self.epoch, index))
        left = int(rng.integers(image.width - side + 1))
        top = int(rng.integers(image.height - side + 1))
        patch = image.crop((left, top, left + side, top + side))
        low, target = make_pair(patch, self.scale)

        def tensor(rgb):
            pixels = np.array(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
            return torch.from_numpy(pixels)

        return tensor(low), tensor(target)
