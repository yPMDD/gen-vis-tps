"""Train the Fashion-MNIST class-conditioned diffusion model."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from src.dataset import CLASS_IDS, load_split
from src.diffusion import ConditionalUNet, NoiseSchedule, select_device


def load_data(split, config, device):
    pixels, labels = load_split(split, root=config["data_root"])
    if pixels.shape != (len(labels), 1, 28, 28) or len(labels) == 0:
        raise ValueError(f"Unexpected Fashion-MNIST {split} tensor shape: {tuple(pixels.shape)}")
    counts = torch.bincount(labels, minlength=len(config["class_labels"]))
    if len(counts) != len(config["class_labels"]) or (counts == 0).any():
        raise ValueError(f"Invalid class indices in the {split} split")
    return pixels.to(device), labels.to(device), counts.tolist()


def sample_target(images, schedule, rng=None):
    timesteps = torch.randint(schedule.timesteps, (len(images),), device=images.device, generator=rng)
    noise = torch.randn(images.shape, device=images.device, generator=rng)
    state, target = schedule.velocity_target(images, timesteps, noise)
    return state.contiguous(memory_format=torch.channels_last), timesteps, target


@torch.inference_mode()
def validate(model, images, labels, schedule, batch_size, seed):
    rng = torch.Generator(device=images.device).manual_seed(seed)
    total = torch.zeros((), device=images.device)
    for batch, conditions in zip(images.split(batch_size), labels.split(batch_size), strict=True):
        state, times, target = sample_target(batch, schedule, rng)
        with torch.autocast(images.device.type, enabled=images.device.type == "cuda"):
            prediction = model(state, times, conditions)
        total += F.mse_loss(prediction.float(), target, reduction="sum")
    return float(total / images.numel())


@torch.no_grad()
def update_average(average, model, decay):
    for target, current in zip(average.parameters(), model.parameters(), strict=True):
        target.lerp_(current, 1 - decay)


def run(config, device):
    if tuple(config["class_labels"]) != CLASS_IDS:
        raise ValueError(f"The Fashion-MNIST loader expects class IDs {CLASS_IDS}")
    start = perf_counter()
    torch.manual_seed(config["seed"])
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.benchmark_limit = 4
        torch.cuda.reset_peak_memory_stats(device)

    train_images, train_labels, train_counts = load_data("train", config, device)
    validation_images, validation_labels, validation_counts = load_data("validation", config, device)
    print(f"Loaded {len(train_labels)} training and {len(validation_labels)} validation images.", flush=True)

    schedule = NoiseSchedule(config["timesteps"], device)
    model = ConditionalUNet(config["channels"], len(config["class_labels"]))
    model = model.to(device, memory_format=torch.channels_last)
    average = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], fused=cuda)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"],
                                                      eta_min=config["minimum_learning_rate"])
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    config_batch_size = config["batch_size"]
    updates = 0
    selected_epoch = 0
    best_loss = math.inf
    best_weights = None
    history = []
    for epoch in range(1, config["epochs"] + 1):
        epoch_start = perf_counter()
        total = torch.zeros((), device=device)
        model.train()
        permutation = torch.randperm(len(train_labels), device=device)
        for indices in permutation.split(config_batch_size):
            batch, labels = train_images[indices], train_labels[indices]
            state, times, target = sample_target(batch, schedule)
            drop = torch.rand(len(labels), device=device) < config["condition_dropout"]
            labels = torch.where(drop, model.null_class, labels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=cuda):
                prediction = model(state, times, labels)
                loss = F.mse_loss(prediction.float(), target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            if not cuda and not gradient_norm.isfinite():
                raise RuntimeError("Training gradient became nonfinite")
            updates += 1
            update_average(average, model, min(config["ema_decay"], (1 + updates) / (10 + updates)))
            total += loss.detach() * len(batch)

        train_loss = float(total / len(train_labels))
        validation_loss = validate(average, validation_images, validation_labels, schedule, config_batch_size,
                                   config["seed"] + 10_000)
        if not math.isfinite(train_loss) or not math.isfinite(validation_loss):
            raise RuntimeError(f"Nonfinite diffusion loss at epoch {epoch}")
        if validation_loss < best_loss:
            best_loss = validation_loss
            selected_epoch = epoch
            best_weights = {name: tensor.detach().cpu().clone() for name, tensor in average.state_dict().items()}

        row = {"epoch": epoch, "train_velocity_mse": train_loss, "validation_velocity_mse": validation_loss,
               "learning_rate": optimizer.param_groups[0]["lr"], "seconds": round(perf_counter() - epoch_start, 2)}
        history.append(row)
        print(json.dumps(row), flush=True)
        decay.step()

    checkpoint = Path(config["checkpoint"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".tmp")
    torch.save({"ema": best_weights, "config": config, "selected_epoch": selected_epoch}, temporary)
    temporary.replace(checkpoint)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "config": config,
        "device": torch.cuda.get_device_name(device) if cuda else "CPU",
        "torch": str(torch.__version__),
        "train_images": len(train_labels),
        "validation_images": len(validation_labels),
        "train_class_counts": train_counts,
        "validation_class_counts": validation_counts,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "updates": updates,
        "selected_epoch": selected_epoch,
        "best_validation_velocity_mse": best_loss,
        "seconds": round(perf_counter() - start, 2),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2) if cuda else None,
        "peak_reserved_vram_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 2) if cuda else None,
        "history": history,
    }
    (output / "training.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved epoch {selected_epoch} checkpoint to {checkpoint}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    run(json.loads(Path(args.config).read_text(encoding="utf-8")), select_device(args.device))
