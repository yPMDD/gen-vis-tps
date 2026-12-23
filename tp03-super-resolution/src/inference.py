"""Unified local inference for bicubic and all three learned SR methods."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from src.dataset import bicubic_upscale
from src.models import build_models


METHODS = ("bicubic", "cnn", "gan", "diffusion")


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return device


def tile_starts(length, side, overlap):
    if length <= side:
        return [0]
    return list(range(0, length - side, side - overlap)) + [length - side]


def _weights(side, overlap):
    line = np.ones(side, dtype=np.float32)
    trim = overlap // 2
    if trim:
        taper = np.linspace(0.05, 1.0, trim, dtype=np.float32)
        line[:trim] = taper
        line[-trim:] = taper[::-1]
    return (line[:, None] * line)[..., None]


class Upscaler:
    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.models = build_models(config)
        weights = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
        for name, model in self.models.items():
            model.load_state_dict(weights[name])
            model.to(device, memory_format=torch.channels_last).eval()

    def _model_batch(self, method, image, scales, noise):
        model = self.models[method]
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            if method == "diffusion":
                return model.sample(image, scales, noise, self.config["diffusion_steps"])
            return model(image, scales)

    @torch.inference_mode()
    def __call__(self, method, low_rgb, scale, seed=0):
        if method not in METHODS:
            raise ValueError(f"Unknown method {method!r}; choose one of {METHODS}")
        if scale not in (2, 4):
            raise ValueError("Scale must be 2 or 4.")
        if (not isinstance(low_rgb, np.ndarray) or low_rgb.dtype != np.uint8
                or low_rgb.ndim != 3 or low_rgb.shape[2] != 3 or min(low_rgb.shape[:2]) == 0):
            raise ValueError("Expected a nonempty RGB uint8 HWC image.")
        upscaled = np.asarray(bicubic_upscale(Image.fromarray(low_rgb), scale))
        if method == "bicubic":
            return upscaled.copy()

        height, width = upscaled.shape[:2]
        tile, overlap = self.config["inference_tile"], self.config["inference_overlap"]
        canvas = np.pad(upscaled, ((0, max(0, tile - height)), (0, max(0, tile - width)), (0, 0)), mode="edge")
        positions = [(y, x) for y in tile_starts(canvas.shape[0], tile, overlap)
                     for x in tile_starts(canvas.shape[1], tile, overlap)]
        weight = _weights(tile, overlap)
        restored = np.zeros(canvas.shape, dtype=np.float32)
        weight_sum = np.zeros((*canvas.shape[:2], 1), dtype=np.float32)
        noise = None
        if method == "diffusion":
            rng = np.random.default_rng(seed)
            noise = rng.standard_normal(canvas.shape, dtype=np.float32)
        n_tiles = self.config["inference_batch_size"]
        for start in range(0, len(positions), n_tiles):
            block = positions[start:start + n_tiles]
            image = np.stack([canvas[y:y + tile, x:x + tile] for y, x in block])
            tensors = torch.from_numpy(image).to(self.device).permute(0, 3, 1, 2).float().div(255)
            scales = torch.full((len(block),), scale, device=self.device)
            noise_batch = None
            if noise is not None:
                noise_block = np.stack([noise[y:y + tile, x:x + tile] for y, x in block])
                noise_batch = torch.from_numpy(noise_block).to(self.device).permute(0, 3, 1, 2)
            predictions = self._model_batch(method, tensors, scales, noise_batch)
            arrays = predictions.float().permute(0, 2, 3, 1).cpu().numpy()
            for (y, x), prediction in zip(block, arrays, strict=True):
                restored[y:y + tile, x:x + tile] += prediction * weight
                weight_sum[y:y + tile, x:x + tile] += weight
        restored /= weight_sum
        return np.rint(np.clip(restored[:height, :width], 0, 1) * 255).astype(np.uint8)


def make_upscaler(config_path="configs/models.json", device="auto"):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    return Upscaler(config, choose_device(device))
