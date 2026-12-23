"""Train the TP2 CVAE and GAN and export class-balanced synthetic training data."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from textwrap import fill
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from src.dataset import CLASS_NAMES, load_split
from src.generative import ProjectionDiscriminator, choose_device, generate, model_pair


def balanced_batches(images, labels, class_counts, batch_size, rng):
    weights = class_counts.float().reciprocal()[labels.cpu()]
    steps = (len(images) + batch_size - 1) // batch_size
    order = torch.multinomial(weights, steps * batch_size, replacement=True, generator=rng)
    for ids in order.split(batch_size):
        ids = ids.to(images.device)
        batch = images[ids].permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
        yield flip(batch), labels[ids]


def flip(images):
    flags = torch.rand(len(images), 1, 1, 1, device=images.device) < 0.5
    return torch.where(flags, images.flip((3,)), images)


def log_epoch(history, method, epoch, started_at, **values):
    record = {
        "method": method, "epoch": epoch, "seconds": round(perf_counter() - started_at, 2),
        **{name: round(value.item(), 7) for name, value in values.items()},
    }
    if not all(np.isfinite(value) for value in record.values() if isinstance(value, float)):
        raise RuntimeError(f"Non-finite generative loss: {record}")
    history.append(record)
    print(json.dumps(record), flush=True)


def train_cvae(model, images, labels, class_counts, config, history):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["cvae_lr"])
    mixed = images.is_cuda
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    rng = torch.Generator().manual_seed(config["seed"] + 1)
    for epoch in range(1, config["cvae_epochs"] + 1):
        started_at = perf_counter()
        totals = torch.zeros(3, device=images.device)
        beta = config["cvae_beta"] * min(epoch / 5, 1)
        for steps, (batch, targets) in enumerate(
            balanced_batches(images, labels, class_counts, config["batch_size"], rng), start=1
        ):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(images.device.type, enabled=mixed):
                output, mean, log_variance = model(batch, targets)
                reconstruction = F.l1_loss(output, batch)
                mean, log_variance = mean.float(), log_variance.float()
                divergence = (-0.5 * (1 + log_variance - mean.square() - log_variance.exp())).mean()
                loss = reconstruction + beta * divergence
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            totals += torch.stack((loss.detach(), reconstruction.detach(), divergence.detach()))
        loss, reconstruction, divergence = totals / steps
        log_epoch(history, "cvae", epoch, started_at, loss=loss, reconstruction=reconstruction, kl=divergence)


@torch.no_grad()
def update_ema(ema, model, decay):
    for smoothed, current in zip(ema.parameters(), model.parameters()):
        smoothed.lerp_(current, 1 - decay)
    for smoothed, current in zip(ema.buffers(), model.buffers()):
        smoothed.copy_(current)


def train_gan(generator, images, labels, class_counts, config, history):
    device = images.device
    discriminator = ProjectionDiscriminator(width=config["gan_width"]).to(
        device, memory_format=torch.channels_last
    )
    ema = deepcopy(generator).eval().requires_grad_(False)
    optimize_g = torch.optim.Adam(generator.parameters(), lr=config["gan_lr"], betas=(0.0, 0.9))
    optimize_d = torch.optim.Adam(discriminator.parameters(), lr=config["discriminator_lr"], betas=(0.0, 0.9))
    mixed = images.is_cuda
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    rng = torch.Generator().manual_seed(config["seed"] + 2)
    for epoch in range(1, config["gan_epochs"] + 1):
        started_at = perf_counter()
        totals = torch.zeros(2, device=device)
        for steps, (batch, targets) in enumerate(
            balanced_batches(images, labels, class_counts, config["batch_size"], rng), start=1
        ):
            noise = torch.randn(len(batch), generator.latent_dim, device=device)
            optimize_d.zero_grad(set_to_none=True)
            optimize_g.zero_grad(set_to_none=True)
            discriminator.train().requires_grad_(True)
            with torch.autocast(device.type, enabled=mixed):
                fake = flip(generator(noise, targets))
                combined = discriminator(torch.cat((batch, fake.detach())), targets.repeat(2))
                real_score, fake_score = combined.chunk(2)
                wrong_targets = (targets + torch.randint(1, 7, targets.shape, device=device)) % 7
                wrong_score = discriminator(batch, wrong_targets)
                loss_d = F.relu(1 - real_score).mean() + 0.75 * F.relu(1 + fake_score).mean()
                loss_d = loss_d + 0.25 * F.relu(1 + wrong_score).mean()
            scaler.scale(loss_d).backward()
            scaler.step(optimize_d)
            discriminator.eval().requires_grad_(False)
            with torch.autocast(device.type, enabled=mixed):
                loss_g = -discriminator(fake, targets).mean()
            scaler.scale(loss_g).backward()
            scaler.step(optimize_g)
            scaler.update()
            update_ema(ema, generator, config["ema_decay"])
            totals += torch.stack((loss_g.detach(), loss_d.detach()))
        loss_g, loss_d = totals / steps
        log_epoch(history, "gan", epoch, started_at, generator_loss=loss_g, discriminator_loss=loss_d)
    return ema


def write_preview(path, samples, per_class):
    side, shown, pitch = 64, 5, 72
    left, margin, row_pitch = 135, 15, 73
    groups = {"cvae": left, "gan": left + shown * pitch + 15}
    board = Image.new("RGB", (groups["gan"] + shown * pitch + margin, 43 + 7 * row_pitch), "#faf9f7")
    draw = ImageDraw.Draw(board)
    draw.text((margin, 10), "Synthetic DermaMNIST samples", fill="#191b25")
    for method, start in groups.items():
        draw.text((start, 25), ("Conditional VAE" if method == "cvae" else "Conditional GAN"), fill="#191b25")
        for label in range(7):
            top = 43 + label * row_pitch
            if method == "cvae":
                draw.multiline_text((margin, top + 17), fill(CLASS_NAMES[label], 19), fill="#191b25")
            for offset, pixels in enumerate(samples[method][label * per_class:label * per_class + shown]):
                board.paste(Image.fromarray(pixels), (start + offset * pitch, top))
    board.save(path)


def export_samples(models, config):
    per_class = config["samples_per_class"]
    targets = np.repeat(np.arange(7, dtype=np.int64), per_class)
    samples = {}
    for method_index, (method, model) in enumerate(models.items()):
        batches = []
        model.eval()
        for number, start in enumerate(range(0, len(targets), 96)):
            block = targets[start:start + 96]
            seed = config["seed"] + 10_000 * (method_index + 1) + number
            batches.append(generate(model, block, seed).cpu().numpy())
        samples[method] = np.concatenate(batches)
    synthetic_path = Path(config["synthetic"])
    synthetic_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = synthetic_path.with_suffix(".tmp.npz")
    np.savez(temporary, cvae_images=samples["cvae"], cvae_labels=targets,
             gan_images=samples["gan"], gan_labels=targets)
    temporary.replace(synthetic_path)
    return samples


def run(config, device):
    started_at = perf_counter()
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.benchmark_limit = 5
        torch.cuda.reset_peak_memory_stats(device)
    images, labels = load_split("train", config["dataset"])
    class_counts = torch.from_numpy(np.bincount(labels, minlength=7))
    images, labels = torch.from_numpy(images).to(device), torch.from_numpy(labels).to(device)
    models = {method: model.to(device, memory_format=torch.channels_last)
              for method, model in model_pair(config).items()}
    history = []
    train_cvae(models["cvae"], images, labels, class_counts, config, history)
    models["gan"] = train_gan(models["gan"], images, labels, class_counts, config, history)

    checkpoint = Path(config["checkpoint"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".tmp")
    architecture = {key: config[key] for key in ("cvae_latent", "cvae_width", "gan_latent", "gan_width")}
    torch.save({"architecture": architecture, **{key: model.state_dict() for key, model in models.items()}}, temporary)
    temporary.replace(checkpoint)
    samples = export_samples(models, config)

    results = Path(config["results"])
    results.mkdir(parents=True, exist_ok=True)
    write_preview(results / "conditional_samples.png", samples, config["samples_per_class"])
    metadata = {
        "config": config,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": str(torch.__version__),
        "train_images": len(images),
        "train_class_counts": class_counts.tolist(),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2) if device.type == "cuda" else None,
        "runtime_seconds": round(perf_counter() - started_at, 2),
        "generated_per_method": {name: len(array) for name, array in samples.items()},
        "history": history,
    }
    (results / "generative_training.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {checkpoint} and {config['synthetic']} using {metadata['device']}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/generators.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    run(json.loads(Path(args.config).read_text(encoding="utf-8")), choose_device(args.device))
