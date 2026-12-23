"""Shared configuration, device selection and fixed benchmark cases."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from src.dataset import load_crop, read_manifest
from src.masks import make_mask
from src.models import InpaintingGenerator, VQVAE
from src.pixelcnn import ConditionalPixelCNN


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    return parser


def read_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return device


def models(config):
    return (
        InpaintingGenerator(base_channels=config["gan_channels"]),
        VQVAE(config["codes"], config["embedding_dim"], config["vq_channels"]),
        ConditionalPixelCNN(config["codes"], config["prior_channels"], config["prior_layers"]),
    )


def rgb_tensor(image):
    return torch.from_numpy(image.copy()).permute(2, 0, 1).float().div_(255)


class Zellige(torch.utils.data.Dataset):
    def __init__(self, config, split):
        self.config = config
        self.rows = [row for row in read_manifest(config["manifest"]) if row["split"] == split]
        if not self.rows:
            raise ValueError(f"No manifest rows for {split}")
        self.conditions = list(product(config["coverages"], config["mask_shapes"]))

    def __len__(self):
        return len(self.rows) * len(self.conditions)

    def case(self, index):
        row_index, condition_index = divmod(index, len(self.conditions))
        row = self.rows[row_index]
        coverage, shape = self.conditions[condition_index]
        mask = make_mask(self.config["image_size"], shape, coverage, self.config["seed"], row["sample_id"])
        return row, coverage, shape, mask

    def crop(self, row):
        return load_crop(row, self.config["source_dir"], self.config["image_size"])

    def __getitem__(self, index):
        row, _, _, mask = self.case(index)
        image = self.crop(row)
        return rgb_tensor(image), torch.from_numpy(np.expand_dims(mask, 0))
