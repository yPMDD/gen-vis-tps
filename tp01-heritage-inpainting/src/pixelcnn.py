"""Conditional autoregressive prior for VQ-VAE inpainting."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def latent_hole_mask(mask, latent_size):
    """Mark each latent cell whose image-space bin intersects the hole."""
    return F.adaptive_max_pool2d(mask.float(), latent_size)[:, 0].bool()


class MaskedConv2d(nn.Conv2d):
    """Raster-causal 3-by-3 convolution, optionally including the center."""

    def __init__(self, channels, include_center):
        super().__init__(channels, channels, 3, padding=1)
        stencil = torch.tensor(
            [[1, 1, 1], [1, int(include_center), 0], [0, 0, 0]]
        )
        self.register_buffer("stencil", stencil, persistent=False)

    def masked_weight(self):
        return self.weight * self.stencil

    def forward(self, features):
        return F.conv2d(features, self.masked_weight(), self.bias, padding=1)


class ConditionalPixelCNN(nn.Module):
    """Predict each code from previous codes and independently visible RGB pixels."""

    def __init__(self, num_codes=64, hidden_channels=64, layers=5):
        super().__init__()
        if layers < 1:
            raise ValueError("PixelCNN needs at least one masked layer.")
        self.embedding = nn.Embedding(num_codes, hidden_channels)
        self.condition = nn.Sequential(
            nn.Conv2d(4, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
        )
        self.input_layer = MaskedConv2d(hidden_channels, include_center=False)
        self.residual_layers = nn.ModuleList(
            MaskedConv2d(hidden_channels, include_center=True)
            for _ in range(layers - 1)
        )
        self.output = nn.Conv2d(hidden_channels, num_codes, 1)

    def _condition(self, damaged, mask, latent_size):
        # Zero the hole explicitly so its RGB values never condition the model.
        visible = damaged.masked_fill(mask.bool(), 0)
        context = torch.cat((visible, mask.to(damaged.dtype)), dim=1)
        return self.condition(F.adaptive_avg_pool2d(context, latent_size))

    def _tokens(self, indices):
        return self.embedding(indices).permute(0, 3, 1, 2).contiguous()

    def forward(self, indices, damaged, mask):
        condition = self._condition(damaged, mask, indices.shape[-2:])
        features = F.silu(self.input_layer(self._tokens(indices)) + condition)
        for layer in self.residual_layers:
            features = features + F.silu(layer(features))
        return self.output(features)

    @torch.no_grad()
    def sample(self, initial_indices, damaged, mask, temperature=1.0, generator=None):
        """Sample the missing codes in raster order, preserving visible codes."""
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be positive and finite.")
        height, width = initial_indices.shape[-2:]
        holes = latent_hole_mask(mask, (height, width))
        condition = self._condition(damaged, mask, (height, width))
        indices = initial_indices.clone()
        layers = (self.input_layer, *self.residual_layers)
        weights = [layer.masked_weight().flatten(1) for layer in layers]

        # Cache already computed features. Masked kernels need only the local
        # patch, so sampling avoids re-running full-image convolutions per code.
        caches = [F.pad(self._tokens(indices), (1, 1, 1, 1))]
        caches.extend(
            condition.new_zeros(
                condition.shape[0], condition.shape[1], height + 2, width + 2
            )
            for _ in self.residual_layers
        )
        output_weight = self.output.weight[:, :, 0, 0]
        for row in range(height):
            for column in range(width):
                patch = caches[0][:, :, row:row + 3, column:column + 3]
                features = F.linear(patch.flatten(1), weights[0], layers[0].bias)
                features = F.silu(features + condition[:, :, row, column])
                for cache, weight, layer in zip(caches[1:], weights[1:], layers[1:]):
                    cache[:, :, row + 1, column + 1] = features
                    patch = cache[:, :, row:row + 3, column:column + 3]
                    update = F.linear(patch.flatten(1), weight, layer.bias)
                    features = features + F.silu(update)
                logits = F.linear(features, output_weight, self.output.bias)
                probabilities = (logits.float() / temperature).softmax(dim=1)
                draw = torch.multinomial(probabilities, 1, generator=generator)[:, 0]
                selected = torch.where(
                    holes[:, row, column], draw, indices[:, row, column]
                )
                indices[:, row, column] = selected
                caches[0][:, :, row + 1, column + 1] = self.embedding(selected)
        return indices
