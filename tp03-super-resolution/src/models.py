"""Compact shared-scale networks for low-cost super-resolution."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def scale_plane(scales, image):
    codes = scales.to(image.dtype).div(2).sub(1)
    return codes[:, None, None, None].expand(-1, 1, *image.shape[-2:])


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, features):
        return features + 0.2 * self.layers(features)


class ResidualSR(nn.Module):
    """Predict the RGB correction to a bicubic input at ×2 or ×4."""

    def __init__(self, width=24, blocks=4):
        super().__init__()
        self.stem = nn.Conv2d(4, width, 3, padding=1)
        self.blocks = nn.Sequential(*(ResidualBlock(width) for _ in range(blocks)))
        self.output = nn.Conv2d(width, 3, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, image, scales):
        features = self.stem(torch.cat((image, scale_plane(scales, image)), dim=1))
        return image + self.output(self.blocks(features))


class PatchDiscriminator(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(7, width, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(width, 2 * width, 4, stride=2, padding=1),
            nn.GroupNorm(4, 2 * width),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(2 * width, 3 * width, 4, stride=2, padding=1),
            nn.GroupNorm(4, 3 * width),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(3 * width, 1, 3, padding=1),
        )

    def forward(self, image, bicubic, scales):
        return self.layers(torch.cat((image, bicubic, scale_plane(scales, image)), dim=1))


class ConditionedBlock(nn.Module):
    def __init__(self, input_channels, output_channels, embedding_dim):
        super().__init__()
        self.first = nn.Sequential(
            nn.GroupNorm(4, input_channels), nn.SiLU(),
            nn.Conv2d(input_channels, output_channels, 3, padding=1),
        )
        self.embedding = nn.Linear(embedding_dim, output_channels)
        self.second = nn.Sequential(
            nn.GroupNorm(4, output_channels), nn.SiLU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
        )
        self.skip = nn.Identity() if input_channels == output_channels else nn.Conv2d(
            input_channels, output_channels, 1
        )

    def forward(self, features, embedding):
        hidden = self.first(features)
        hidden = hidden + self.embedding(F.silu(embedding))[:, :, None, None]
        return self.skip(features) + self.second(hidden)


class ResidualDiffusion(nn.Module):
    """A conditioned U-Net that diffuses packed RGB residuals."""

    def __init__(self, width=24, timesteps=50, residual_scale=2.5):
        super().__init__()
        project_dim = 4 * width
        self.timesteps = timesteps
        self.residual_scale = residual_scale
        frequencies = torch.exp(-math.log(10_000) * torch.arange(16) / 15)
        self.register_buffer("time_frequencies", frequencies, persistent=False)
        schedule = torch.linspace(0, 1, timesteps + 1, dtype=torch.float64)
        cumulative = torch.cos((schedule + 0.008) / 1.008 * (math.pi / 2)).square()
        beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(0, 0.999)
        self.register_buffer("alphas", (1 - beta).cumprod(0).float(), persistent=False)
        self.embedding = nn.Sequential(nn.Linear(33, project_dim), nn.SiLU(), nn.Linear(project_dim, project_dim))
        self.stem = nn.Conv2d(24, width, 3, padding=1)
        self.level_one = ConditionedBlock(width, width, project_dim)
        self.down = nn.Conv2d(width, 2 * width, 4, stride=2, padding=1)
        self.level_two = ConditionedBlock(2 * width, 2 * width, project_dim)
        self.middle = ConditionedBlock(2 * width, 2 * width, project_dim)
        self.up = nn.Conv2d(2 * width, width, 3, padding=1)
        self.finish = ConditionedBlock(2 * width, width, project_dim)
        self.output = nn.Conv2d(width, 12, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, noisy, bicubic, times, scales):
        angles = times[:, None].float() * self.time_frequencies
        scale_code = scales[:, None].float().div(2).sub(1)
        embedding = self.embedding(torch.cat((angles.sin(), angles.cos(), scale_code), dim=1))
        condition = F.pixel_unshuffle(bicubic, 2)
        features = self.stem(torch.cat((noisy, condition), dim=1))
        level_one = self.level_one(features, embedding)
        level_two = self.level_two(self.down(level_one), embedding)
        low = self.middle(level_two, embedding)
        up = self.up(F.interpolate(low, size=level_one.shape[-2:], mode="nearest"))
        return self.output(self.finish(torch.cat((level_one, up), dim=1), embedding))

    def training_pair(self, bicubic, target, times, noise):
        residual = F.pixel_unshuffle((target - bicubic) * self.residual_scale, 2)
        alpha = self.alphas[times][:, None, None, None].sqrt()
        sigma = (1 - self.alphas[times])[:, None, None, None].sqrt()
        return alpha * residual + sigma * noise, alpha * noise - sigma * residual

    def sample(self, bicubic, scales, initial_noise, steps):
        noisy = F.pixel_unshuffle(initial_noise, 2)
        times = torch.linspace(self.timesteps - 1, 0, steps, device="cpu").round().long().tolist()
        for step_index, step in enumerate(times):
            times_batch = torch.full((len(bicubic),), step, device=bicubic.device, dtype=torch.long)
            alpha, sigma = self.alphas[step].sqrt(), (1 - self.alphas[step]).sqrt()
            velocity = self(noisy, bicubic, times_batch, scales).float()
            residual = (alpha * noisy - sigma * velocity).clamp(-self.residual_scale, self.residual_scale)
            if step_index + 1 < len(times):
                next_alpha = self.alphas[times[step_index + 1]]
                noise = (noisy - alpha * residual) / sigma
                noisy = next_alpha.sqrt() * residual + (1 - next_alpha).sqrt() * noise
        return bicubic + F.pixel_shuffle(residual, 2) / self.residual_scale


def build_models(config):
    return {
        "cnn": ResidualSR(config["cnn_width"], config["cnn_blocks"]),
        "gan": ResidualSR(config["cnn_width"], config["cnn_blocks"]),
        "diffusion": ResidualDiffusion(config["diffusion_width"], config["diffusion_timesteps"], config["residual_scale"]),
    }
