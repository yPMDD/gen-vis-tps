"""Restore an RGB image from an explicit Boolean hole mask."""

import numpy as np
import torch

from src.baseline import inpaint_telea
from src.experiment import choose_device, models, read_config, rgb_tensor


class Restorer:
    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.gan, self.vq, self.prior = (model.to(device).eval() for model in models(config))
        params = torch.load(config["checkpoint"], map_location=device, weights_only=True)
        self.gan.load_state_dict(params["gan"])
        self.vq.load_state_dict(params["vq"])
        self.prior.load_state_dict(params["prior"])

    def telea(self, damaged, mask):
        return inpaint_telea(damaged, mask, self.config["radius"])

    def _inputs(self, damaged, mask):
        return rgb_tensor(damaged)[None].to(self.device), torch.from_numpy(mask.copy())[None, None].to(self.device)

    @staticmethod
    def _output(prediction, damaged, mask):
        pixels = prediction[0].clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        pixels[~mask] = damaged[~mask]
        return pixels

    @torch.inference_mode()
    def adversarial(self, damaged, mask):
        image, hole = self._inputs(damaged, mask)
        return self._output(self.gan(image, hole.float()), damaged, mask)

    @torch.inference_mode()
    def discrete(self, damaged, mask, seed):
        return self.discrete_batch([damaged], [mask], seed)[0]

    @torch.inference_mode()
    def discrete_batch(self, damaged, masks, seed):
        image = torch.stack([rgb_tensor(pixels) for pixels in damaged]).to(self.device)
        hole = torch.from_numpy(np.stack(masks))[:, None].to(self.device).float()
        rng = torch.Generator(device=self.device).manual_seed(seed)
        tokens = self.prior.sample(self.vq.encode_indices(image), image, hole, generator=rng)
        predictions = self.vq.decode_indices(tokens).clamp(0, 1).mul(255).round().to(torch.uint8)
        outputs = predictions.permute(0, 2, 3, 1).cpu().numpy()
        for output, source, mask in zip(outputs, damaged, masks, strict=True):
            output[~mask] = source[~mask]
        return outputs

    def complete(self, damaged, mask, seed):
        size = self.config["image_size"]
        if damaged.shape != (size, size, 3) or damaged.dtype != np.uint8:
            raise ValueError(f"Expected a {size}×{size} uint8 RGB image")
        if mask.shape != (size, size) or mask.dtype != np.bool_ or not mask.any():
            raise ValueError(f"Expected a nonempty {size}×{size} Boolean mask")
        damaged = damaged.copy()
        damaged[mask] = 0
        return [
            ("Telea", self.telea(damaged, mask)),
            ("GAN", self.adversarial(damaged, mask)),
            ("VQ-VAE + PixelCNN A", self.discrete(damaged, mask, seed)),
            ("VQ-VAE + PixelCNN B", self.discrete(damaged, mask, seed + 1)),
        ]


def make_completer(config_path, device="auto"):
    return Restorer(read_config(config_path), choose_device(device)).complete
