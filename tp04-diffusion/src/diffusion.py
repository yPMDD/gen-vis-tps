"""Conditional U-Net and DDPM/DDIM samplers for Fashion-MNIST."""

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class ConditionedBlock(nn.Module):
    """Residual block modulated by the combined timestep and label embedding."""

    def __init__(self, incoming, outgoing, condition_width):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(8, incoming), nn.SiLU(), nn.Conv2d(incoming, outgoing, 3, padding=1))
        self.modulation = nn.Linear(condition_width, 2 * outgoing)
        self.norm = nn.GroupNorm(8, outgoing)
        self.second = nn.Conv2d(outgoing, outgoing, 3, padding=1)
        self.skip = nn.Identity() if incoming == outgoing else nn.Conv2d(incoming, outgoing, 1)

    def forward(self, x, condition):
        activation = self.norm(self.first(x))
        gain, shift = self.modulation(F.silu(condition))[:, :, None, None].chunk(2, dim=1)
        activation = activation * (1 + gain) + shift
        return self.skip(x) + self.second(F.silu(activation))


class ConditionalUNet(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.null_class = classes
        condition = width * 4
        frequencies = torch.exp(-math.log(10_000) * torch.arange(width // 2) / (width // 2 - 1))
        self.register_buffer("time_frequencies", frequencies, persistent=False)
        self.time_embed = nn.Sequential(nn.Linear(width, condition), nn.SiLU(), nn.Linear(condition, condition))
        self.class_embed = nn.Embedding(classes + 1, condition)
        self.input = nn.Conv2d(1, width, 3, padding=1)
        self.level_28 = ConditionedBlock(width, width, condition)
        self.down_14 = nn.Conv2d(width, 2 * width, 4, stride=2, padding=1)
        self.level_14 = ConditionedBlock(2 * width, 2 * width, condition)
        self.down_7 = nn.Conv2d(2 * width, 3 * width, 4, stride=2, padding=1)
        self.middle = nn.ModuleList(ConditionedBlock(3 * width, 3 * width, condition) for _ in range(2))
        self.decode_14 = ConditionedBlock(5 * width, 2 * width, condition)
        self.decode_28 = ConditionedBlock(3 * width, width, condition)
        self.output = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 1, 3, padding=1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, x, timestep, labels):
        angles = timestep[:, None].float() * self.time_frequencies[None, :]
        condition = self.time_embed(torch.cat((angles.sin(), angles.cos()), dim=1)) + self.class_embed(labels)
        fine = self.level_28(self.input(x), condition)
        coarse = self.level_14(self.down_14(fine), condition)
        middle = self.down_7(coarse)
        for block in self.middle:
            middle = block(middle, condition)
        middle = F.interpolate(middle, scale_factor=2, mode="nearest")
        decoded = self.decode_14(torch.cat((middle, coarse), dim=1), condition)
        decoded = F.interpolate(decoded, scale_factor=2, mode="nearest")
        return self.output(self.decode_28(torch.cat((decoded, fine), dim=1), condition))


class NoiseSchedule:
    """Cosine cumulative noise and velocity targets for a fixed number of steps."""

    def __init__(self, timesteps, device):
        positions = torch.arange(timesteps + 1, dtype=torch.float64, device=device) / timesteps
        cumulative = torch.cos(((positions + 0.008) / 1.008) * math.pi / 2).square()
        self.betas = (1 - cumulative[1:] / cumulative[:-1]).clamp(1e-6, 0.999).float()
        self.alphas = 1 - self.betas
        self.cumulative = self.alphas.cumprod(0)
        self.signal = self.cumulative.sqrt()
        self.noise = (1 - self.cumulative).sqrt()
        self.timesteps = timesteps

    def velocity_target(self, image, timestep, noise):
        signal = self.signal[timestep, None, None, None]
        perturbation = self.noise[timestep, None, None, None]
        return signal * image + perturbation * noise, signal * noise - perturbation * image

    def recover(self, state, timestep, velocity):
        signal = self.signal[timestep]
        noise = self.noise[timestep]
        clean = (signal * state - noise * velocity).clamp(-1, 1)
        return clean, (state - signal * clean) / noise


def select_device(device):
    if str(device) == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return device


def predict_velocity(model, state, times, labels, guidance, mixed):
    with torch.autocast(state.device.type, enabled=mixed):
        if guidance == 1:
            return model(state, times, labels).float()
        null = torch.full_like(labels, model.null_class)
        joint = model(torch.cat((state, state)), torch.cat((times, times)), torch.cat((null, labels)))
    unconditioned, conditioned = joint.float().chunk(2)
    return unconditioned + guidance * (conditioned - unconditioned)


class Sampler:
    def __init__(self, model, schedule, device):
        self.model = model
        self.schedule = schedule
        self.device = device

    @torch.inference_mode()
    def __call__(self, labels, sampler, steps, guidance, seed):
        labels = torch.as_tensor(labels, device=self.device, dtype=torch.long).reshape(-1)
        if not len(labels) or ((labels < 0) | (labels >= self.model.null_class)).any():
            raise ValueError("Labels must identify at least one configured class")
        total = self.schedule.timesteps
        if sampler == "ddpm" and steps != total:
            raise ValueError(f"DDPM takes all {total} steps")
        if sampler not in {"ddpm", "ddim"} or not 2 <= steps <= total:
            raise ValueError(f"Use DDPM or DDIM with a valid number of steps (2–{total})")
        if not math.isfinite(guidance) or guidance < 0:
            raise ValueError("Guidance must be finite and nonnegative")

        rng = torch.Generator(device=self.device).manual_seed(seed)
        state = torch.randn((len(labels), 1, 28, 28), device=self.device, generator=rng)
        state = state.contiguous(memory_format=torch.channels_last)
        schedule = self.schedule
        indices = torch.linspace(total - 1, 0, steps).round().long().tolist()
        mixed = self.device.type == "cuda"
        for index, timestep in enumerate(indices):
            times = torch.full_like(labels, timestep)
            velocity = predict_velocity(self.model, state, times, labels, guidance, mixed)
            clean, noise = schedule.recover(state, timestep, velocity)
            if index == len(indices) - 1:
                state = clean
                break
            previous = indices[index + 1]
            if sampler == "ddim":
                state = schedule.signal[previous] * clean + schedule.noise[previous] * noise
            else:
                innovation = torch.randn(state.shape, generator=rng, device=self.device)
                variance_ratio = (1 - schedule.cumulative[previous]) / (1 - schedule.cumulative[timestep])
                mean = schedule.signal[previous] * schedule.betas[timestep] * clean
                mean += schedule.alphas[timestep].sqrt() * (1 - schedule.cumulative[previous]) * state
                mean /= 1 - schedule.cumulative[timestep]
                state = mean + (variance_ratio * schedule.betas[timestep]).sqrt() * innovation
        return state.clamp(-1, 1).add(1).mul(0.5).cpu()


def load_sampler(config_path="configs/model.json", device="auto"):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    device = select_device(device)
    model = ConditionalUNet(config["channels"], len(config["class_labels"]))
    model = model.to(device, memory_format=torch.channels_last).eval()
    state = torch.load(config["checkpoint"], weights_only=True, map_location=device)
    model.load_state_dict(state["ema"])
    return Sampler(model, NoiseSchedule(config["timesteps"], device), device)
