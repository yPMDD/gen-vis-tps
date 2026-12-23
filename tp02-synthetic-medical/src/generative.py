"""Small class-conditioned generators for 64 × 64 DermaMNIST images."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def _decoder_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(0.2, inplace=True),
    )


class ConditionalGenerator(nn.Module):
    """Generate a normalized RGB image from Gaussian noise and a class index."""

    def __init__(self, num_classes=7, latent_dim=64, width=32):
        super().__init__()
        self.latent_dim = latent_dim
        self.initial_channels = 4 * width
        self.labels = nn.Embedding(num_classes, 16)
        self.project = nn.Linear(latent_dim + 16, self.initial_channels * 4 * 4)
        self.decoder = nn.Sequential(
            _decoder_block(self.initial_channels, 4 * width),
            _decoder_block(4 * width, 2 * width),
            _decoder_block(2 * width, width),
            _decoder_block(width, max(width // 2, 8)),
            nn.Conv2d(max(width // 2, 8), 3, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, latent, labels):
        conditioned = torch.cat((latent, self.labels(labels)), dim=1)
        spatial = self.project(conditioned).reshape(-1, self.initial_channels, 4, 4)
        return self.decoder(spatial)

    def sample(self, latent, labels):
        return self(latent, labels)


def _encoder_block(in_channels, out_channels, normalize=False, spectral=False):
    conv = nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1)
    if spectral:
        conv = nn.utils.spectral_norm(conv)
    layers = [conv]
    if normalize:
        layers.append(nn.GroupNorm(4, out_channels))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


class ConditionalVAE(nn.Module):
    """Encode images and labels to a Gaussian posterior and reconstruct conditionally."""

    def __init__(self, num_classes=7, latent_dim=48, width=24):
        super().__init__()
        self.latent_dim = latent_dim
        self.labels = nn.Embedding(num_classes, 16)
        self.encoder = nn.Sequential(
            _encoder_block(3, width),
            _encoder_block(width, 2 * width, normalize=True),
            _encoder_block(2 * width, 4 * width, normalize=True),
            _encoder_block(4 * width, 4 * width, normalize=True),
            nn.Flatten(),
        )
        hidden_size = 4 * width * 4 * 4 + 16
        self.mean = nn.Linear(hidden_size, latent_dim)
        self.log_variance = nn.Linear(hidden_size, latent_dim)
        self.decoder = ConditionalGenerator(num_classes, latent_dim, width)

    def forward(self, images, labels):
        hidden = torch.cat((self.encoder(images), self.labels(labels)), dim=1)
        mean = self.mean(hidden)
        log_variance = self.log_variance(hidden).clamp(-10, 8)
        latent = mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)
        return self.decoder(latent, labels), mean, log_variance

    def sample(self, latent, labels):
        return self.decoder(latent, labels)


class ProjectionDiscriminator(nn.Module):
    """Spectrally normalized discriminator with a class-dependent projection."""

    def __init__(self, num_classes=7, width=32):
        super().__init__()
        channels = 4 * width
        self.features = nn.Sequential(
            _encoder_block(3, width, spectral=True),
            _encoder_block(width, 2 * width, spectral=True),
            _encoder_block(2 * width, channels, spectral=True),
            _encoder_block(channels, channels, spectral=True),
        )
        self.real = nn.utils.spectral_norm(nn.Linear(channels, 1))
        self.labels = nn.utils.spectral_norm(nn.Embedding(num_classes, channels))

    def forward(self, images, labels):
        features = self.features(images).mean(dim=(2, 3))
        return self.real(features)[:, 0] + (self.labels(labels) * features).sum(dim=1)


def model_pair(config):
    return {
        "cvae": ConditionalVAE(7, config["cvae_latent"], config["cvae_width"]),
        "gan": ConditionalGenerator(7, config["gan_latent"], config["gan_width"]),
    }


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return device


def load_generators(path, device):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    models = model_pair(bundle["architecture"])
    for method, model in models.items():
        model.load_state_dict(bundle[method])
        model.to(device).eval()
    return models


@torch.inference_mode()
def generate(model, labels, seed=None):
    device = next(model.parameters()).device
    labels = torch.as_tensor(labels, dtype=torch.long, device=device).reshape(-1)
    rng = None if seed is None else torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(len(labels), model.latent_dim, generator=rng, device=device)
    images = model.sample(noise, labels)
    return images.permute(0, 2, 3, 1).add(1).mul(127.5).round().clamp(0, 255).to(torch.uint8)


def make_sampler(config_path="configs/generators.json", device="auto"):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    models = load_generators(config["checkpoint"], choose_device(device))

    def sample(method, label_index, seed, count):
        if method not in models:
            raise ValueError(f"Unknown generator: {method}")
        if not 0 <= label_index < 7 or count < 1:
            raise ValueError("Choose a class from 0 to 6 and a positive sample count.")
        return generate(models[method], [label_index] * count, seed).cpu().numpy()

    return sample
