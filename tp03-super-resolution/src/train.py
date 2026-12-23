"""Train shared ×2/×4 residual CNN, GAN, and conditional diffusion models."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from src.dataset import bicubic_upscale, list_images, make_pair
from src.inference import choose_device
from src.models import PatchDiscriminator, build_models


SCALES = (2, 4)


def source_patches(path, patch_side, count, seed):
    rng = np.random.default_rng(seed)
    target = np.empty((count, patch_side, patch_side, 3), dtype=np.uint8)
    bicubic = np.empty((2, *target.shape), dtype=np.uint8)
    with Image.open(path) as source:
        image = source.convert("RGB")
        for index in range(count):
            left = int(rng.integers(image.width - patch_side + 1))
            top = int(rng.integers(image.height - patch_side + 1))
            patch = image.crop((left, top, left + patch_side, top + patch_side))
            target[index] = np.asarray(patch)
            for scale_index, scale in enumerate(SCALES):
                low, _ = make_pair(patch, scale)
                bicubic[scale_index, index] = np.asarray(bicubic_upscale(low, scale))
    return bicubic, target


class PatchBank:
    """Cache small aligned pairs and sample both scales from the same HR patches."""

    def __init__(self, config, split):
        paths = list_images(split, config["data_root"])
        count = config["train_patches_per_source" if split == "train" else "val_patches_per_source"]
        side = config["patch_size"]
        seed = config["seed"] + (10_000 if split != "train" else 0)
        shape = (len(paths) * count, side, side, 3)
        self.target = np.empty(shape, dtype=np.uint8)
        self.bicubic = np.empty((2, *shape), dtype=np.uint8)
        self.sources = len(paths)

        def prepare(item):
            index, path = item
            return source_patches(path, side, count, seed + index)

        with ThreadPoolExecutor(max_workers=config["decode_workers"]) as pool:
            for index, (bases, targets) in enumerate(pool.map(prepare, enumerate(paths))):
                start = index * count
                self.target[start:start + count] = targets
                self.bicubic[:, start:start + count] = bases

    def batches(self, batch_size, device, seed=None, steps=None):
        count = len(self.target)
        if steps is None:
            indices = np.arange(2 * count)
        else:
            rng = np.random.default_rng(seed)
            indices = rng.permutation(2 * count)[:steps * batch_size]
        for start in range(0, len(indices), batch_size):
            block = indices[start:start + batch_size]
            rows, scales = block % count, block // count
            target = torch.from_numpy(self.target[rows]).to(device)
            base = torch.from_numpy(self.bicubic[scales, rows]).to(device)
            scale_values = torch.from_numpy(np.asarray(SCALES)[scales]).to(device)
            base = base.permute(0, 3, 1, 2).float().div_(255)
            target = target.permute(0, 3, 1, 2).float().div_(255)
            if steps is not None:
                flip = torch.rand(len(base), 1, 1, 1, device=device) < 0.5
                base = torch.where(flip, base.flip((3,)), base)
                target = torch.where(flip, target.flip((3,)), target)
            yield base, target, scale_values


def log_epoch(history, stage, epoch, started_at, losses, validation):
    entry = {"stage": stage, "epoch": epoch, "seconds": round(perf_counter() - started_at, 3),
             **{name: round(value, 8) for name, value in losses.items()},
             "validation_loss": round(validation, 8)}
    if not all(np.isfinite(value) for value in entry.values() if isinstance(value, float)):
        raise RuntimeError(f"Non-finite SR loss: {entry}")
    history.append(entry)
    print(json.dumps(entry), flush=True)


def train_batches(bank, config, epoch, device):
    return bank.batches(config["batch_size"], device, config["seed"] + epoch, config["steps_per_epoch"])


@torch.inference_mode()
def validation_l1(model, bank, config, device):
    model.eval()
    total = torch.zeros((), device=device)
    count = 0
    for base, target, scales in bank.batches(config["batch_size"], device):
        total += F.l1_loss(model(base, scales), target, reduction="sum")
        count += target.numel()
    return (total / count).item()


def snapshot(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def train_cnn(model, train, validation, config, history, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["cnn_lr"])
    mixed = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    best = (float("inf"), 0, None)
    for epoch in range(1, config["cnn_epochs"] + 1):
        model.train()
        started_at = perf_counter()
        total = torch.zeros((), device=device)
        for steps, (base, target, scales) in enumerate(train_batches(train, config, epoch, device), start=1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=mixed):
                loss = F.l1_loss(model(base, scales), target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach()
        error = validation_l1(model, validation, config, device)
        if error < best[0]:
            best = (error, epoch, snapshot(model))
        log_epoch(history, "cnn", epoch, started_at, {"loss": (total / steps).item()}, error)
    model.load_state_dict(best[2])
    return best[1]


def gradient_loss(image, target):
    x = F.l1_loss(image[..., 1:] - image[..., :-1], target[..., 1:] - target[..., :-1])
    y = F.l1_loss(image[:, :, 1:] - image[:, :, :-1], target[:, :, 1:] - target[:, :, :-1])
    return (x + y) / 2


def train_gan(generator, train, validation, config, history, device):
    discriminator = PatchDiscriminator(config["cnn_width"]).to(device, memory_format=torch.channels_last)
    optimize_g = torch.optim.Adam(generator.parameters(), lr=config["gan_lr"], betas=(0.5, 0.99))
    optimize_d = torch.optim.Adam(discriminator.parameters(), lr=config["discriminator_lr"], betas=(0.5, 0.99))
    mixed = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    best = (float("inf"), 0, None)
    for epoch in range(1, config["gan_epochs"] + 1):
        generator.train()
        started_at = perf_counter()
        totals = torch.zeros(3, device=device)
        for steps, (base, target, scales) in enumerate(train_batches(train, config, epoch, device), start=1):
            discriminator.requires_grad_(True)
            optimize_d.zero_grad(set_to_none=True)
            optimize_g.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=mixed):
                prediction = generator(base, scales)
                real_scores = discriminator(target, base, scales)
                fake_scores = discriminator(prediction.detach().clamp(0, 1), base, scales)
                loss_d = F.softplus(-real_scores).mean() + F.softplus(fake_scores).mean()
            scaler.scale(loss_d).backward()
            scaler.step(optimize_d)
            discriminator.requires_grad_(False)
            with torch.autocast(device.type, enabled=mixed):
                score = discriminator(prediction.clamp(0, 1), base, scales)
                reconstruction = F.l1_loss(prediction, target)
                loss_g = reconstruction + config["adversarial_weight"] * F.softplus(-score).mean()
                loss_g = loss_g + config["gradient_weight"] * gradient_loss(prediction, target)
            scaler.scale(loss_g).backward()
            scaler.step(optimize_g)
            scaler.update()
            totals += torch.stack((loss_g.detach(), loss_d.detach(), reconstruction.detach()))
        error = validation_l1(generator, validation, config, device)
        if error < best[0]:
            best = (error, epoch, snapshot(generator))
        values = (totals / steps).tolist()
        log_epoch(history, "gan", epoch, started_at,
                  dict(zip(("generator_loss", "discriminator_loss", "l1"), values, strict=True)), error)
    generator.load_state_dict(best[2])
    return best[1]


def diffusion_loss(model, base, target, scales, rng=None):
    times = torch.randint(model.timesteps, (len(base),), device=base.device, generator=rng)
    batch, channels, height, width = base.shape
    noise = torch.randn((batch, 4 * channels, height // 2, width // 2), device=base.device, generator=rng)
    noisy, velocity = model.training_pair(base, target, times, noise)
    return F.mse_loss(model(noisy, base, times, scales), velocity)


@torch.inference_mode()
def validation_diffusion(model, bank, config, device):
    model.eval()
    rng = torch.Generator(device=device).manual_seed(config["seed"] + 900)
    total = torch.zeros((), device=device)
    count = 0
    for base, target, scales in bank.batches(config["batch_size"], device):
        total += diffusion_loss(model, base, target, scales, rng) * len(base)
        count += len(base)
    return (total / count).item()


@torch.no_grad()
def update_ema(ema, model, update):
    weight = max(0.005, 1 / (update + 1))
    for averaged, current in zip(ema.parameters(), model.parameters(), strict=True):
        averaged.lerp_(current, weight)


def train_diffusion(model, train, validation, config, history, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["diffusion_lr"])
    ema = deepcopy(model).eval().requires_grad_(False)
    mixed = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    best = (float("inf"), 0, None)
    updates = 0
    for epoch in range(1, config["diffusion_epochs"] + 1):
        model.train()
        started_at = perf_counter()
        total = torch.zeros((), device=device)
        for steps, (base, target, scales) in enumerate(train_batches(train, config, epoch, device), start=1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=mixed):
                loss = diffusion_loss(model, base, target, scales)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            updates += 1
            update_ema(ema, model, updates)
            total += loss.detach()
        error = validation_diffusion(ema, validation, config, device)
        if error < best[0]:
            best = (error, epoch, snapshot(ema))
        log_epoch(history, "diffusion", epoch, started_at, {"velocity_mse": (total / steps).item()}, error)
    model.load_state_dict(best[2])
    return best[1]


def run(config, device):
    started_at = perf_counter()
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.benchmark_limit = 5
        torch.cuda.reset_peak_memory_stats(device)
    train = PatchBank(config, "train")
    validation = PatchBank(config, "validation")
    print(f"Prepared {len(train.target)} train / {len(validation.target)} validation HR patches.", flush=True)
    models = {key: model.to(device, memory_format=torch.channels_last)
              for key, model in build_models(config).items()}
    history = []
    selected = {"cnn": train_cnn(models["cnn"], train, validation, config, history, device)}
    models["gan"].load_state_dict(models["cnn"].state_dict())
    selected["gan"] = train_gan(models["gan"], train, validation, config, history, device)
    selected["diffusion"] = train_diffusion(models["diffusion"], train, validation, config, history, device)

    checkpoint = Path(config["checkpoint"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".tmp")
    torch.save({key: snapshot(model) for key, model in models.items()}, temporary)
    temporary.replace(checkpoint)
    metadata = {
        "config": config,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": str(torch.__version__),
        "train_source_images": train.sources,
        "validation_source_images": validation.sources,
        "train_hr_patches": len(train.target),
        "validation_hr_patches": len(validation.target),
        "validation_checks": {"cnn": "pixel L1", "gan": "pixel L1", "diffusion": "fixed-noise velocity MSE"},
        "selected_epochs": selected,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2) if device.type == "cuda" else None,
        "runtime_seconds": round(perf_counter() - started_at, 2),
        "history": history,
    }
    path = Path(config["training_log"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {checkpoint} and {path}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    run(json.loads(Path(args.config).read_text(encoding="utf-8")), choose_device(args.device))
