"""Compact neural inpainting models for RGB images scaled to [0, 1]."""

import torch
from torch import nn
from torch.nn import functional as F


class InpaintingGenerator(nn.Module):
    """U-Net generator conditioned on visible pixels, the hole, and optional noise."""

    def __init__(self, base_channels=32):
        super().__init__()
        width = base_channels
        self.stem = nn.Conv2d(5, width, 3, padding=1)
        self.down_one = nn.Conv2d(width, 2 * width, 4, stride=2, padding=1)
        self.down_two = nn.Conv2d(2 * width, 4 * width, 4, stride=2, padding=1)
        self.down_three = nn.Conv2d(4 * width, 4 * width, 4, stride=2, padding=1)
        self.context = nn.Sequential(
            nn.Conv2d(4 * width, 4 * width, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(4 * width, 4 * width, 3, padding=4, dilation=4),
        )
        self.up_two = nn.Conv2d(8 * width, 2 * width, 3, padding=1)
        self.up_one = nn.Conv2d(4 * width, width, 3, padding=1)
        self.up_stem = nn.Conv2d(2 * width, width, 3, padding=1)
        self.output = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, damaged, mask, noise=None):
        if noise is None:
            noise = torch.zeros_like(mask)
        mask = mask.to(damaged.dtype)
        stem = F.silu(self.stem(torch.cat((damaged, mask, noise * mask), dim=1)))
        level_one = F.silu(self.down_one(stem))
        level_two = F.silu(self.down_two(level_one))
        bottleneck = F.silu(self.down_three(level_two))
        bottleneck = bottleneck + self.context(bottleneck)

        up_two = F.interpolate(bottleneck, size=level_two.shape[-2:], mode="nearest")
        up_two = F.silu(self.up_two(torch.cat((up_two, level_two), dim=1)))
        up_one = F.interpolate(up_two, size=level_one.shape[-2:], mode="nearest")
        up_one = F.silu(self.up_one(torch.cat((up_one, level_one), dim=1)))
        up_stem = F.interpolate(up_one, size=stem.shape[-2:], mode="nearest")
        up_stem = F.silu(self.up_stem(torch.cat((up_stem, stem), dim=1)))
        prediction = self.output(up_stem).sigmoid()
        return torch.where(mask.bool(), prediction, damaged)


class PatchDiscriminator(nn.Module):
    """Return local real/fake logits conditioned on the damaged input."""

    def __init__(self, base_channels=32):
        super().__init__()
        width = base_channels
        self.layers = nn.Sequential(
            nn.Conv2d(7, width, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(width, 2 * width, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(2 * width, 4 * width, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(4 * width, 1, 3, padding=1),
        )

    def forward(self, image, damaged, mask):
        return self.layers(torch.cat((image, damaged, mask.to(image.dtype)), dim=1))


class VQVAE(nn.Module):
    """Learn a discrete visual code at one eighth of the input resolution."""

    def __init__(self, num_codes=64, embedding_dim=32, base_channels=32):
        super().__init__()
        width = base_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, 2 * width, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(2 * width, 2 * width, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(2 * width, embedding_dim, 1),
        )
        self.codebook = nn.Embedding(num_codes, embedding_dim)
        nn.init.uniform_(self.codebook.weight, -0.1, 0.1)
        self.decoder = nn.Sequential(
            nn.Conv2d(embedding_dim, 2 * width, 3, padding=1),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(2 * width, 2 * width, 3, padding=1),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(2 * width, width, 3, padding=1),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(width, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    @torch.no_grad()
    def initialize_codebook(self, images, generator=None):
        """Seed codes with clusters of training encodings before the first update."""
        latent = self.encoder(images)
        vectors = latent.permute(0, 2, 3, 1).reshape(-1, latent.shape[1]).float()
        code_count = self.codebook.num_embeddings
        if len(vectors) < code_count:
            raise ValueError("Codebook initialization needs at least one latent per code.")
        selection = torch.randperm(len(vectors), device=vectors.device, generator=generator)
        centers = vectors[selection[:code_count]]
        for _ in range(5):
            closest = torch.cdist(vectors, centers).argmin(dim=1)
            assignments = F.one_hot(closest, num_classes=code_count).to(vectors.dtype)
            counts = assignments.sum(dim=0).unsqueeze(1)
            averages = (assignments.T @ vectors) / counts.clamp_min(1)
            centers = torch.where(counts > 0, averages, centers)
        self.codebook.weight.copy_(centers)

    @torch.no_grad()
    def _nearest_indices(self, latent):
        # Float32 distances avoid rounding near codebook decision boundaries.
        with torch.autocast(device_type=latent.device.type, enabled=False):
            vectors = latent.permute(0, 2, 3, 1).float()
            codes = self.codebook.weight.float()
            distances = (
                vectors.square().sum(dim=-1, keepdim=True)
                - 2 * (vectors @ codes.T)
                + codes.square().sum(dim=-1)
            )
        return distances.argmin(dim=-1)

    def _embeddings(self, indices):
        return self.codebook(indices).permute(0, 3, 1, 2).contiguous()

    def forward(self, image):
        latent = self.encoder(image)
        indices = self._nearest_indices(latent)
        quantized = self._embeddings(indices)
        codebook_loss = F.mse_loss(quantized.float(), latent.detach().float())
        commitment_loss = F.mse_loss(latent.float(), quantized.detach().float())
        loss = codebook_loss + 0.25 * commitment_loss
        straight_through = latent + (quantized.to(latent.dtype) - latent).detach()
        return self.decoder(straight_through), loss, indices

    @torch.no_grad()
    def encode_indices(self, image):
        return self._nearest_indices(self.encoder(image))

    def decode_indices(self, indices):
        return self.decoder(self._embeddings(indices))
