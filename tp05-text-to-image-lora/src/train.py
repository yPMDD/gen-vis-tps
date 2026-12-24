"""Train UNet LoRA adapters over a fixed pretrained Tiny-SD pipeline."""

import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import accelerate
import diffusers
from diffusers import DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.training_utils import cast_training_params
from diffusers.utils import convert_state_dict_to_diffusers
import numpy as np
import peft
from peft import LoraConfig, get_peft_model_state_dict
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
import transformers

from src.inference import load_pipeline, select_device


TRAINING_ADAPTER = "training_lora"


def training_rows(manifest):
    with Path(manifest).open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"].strip() == "train"]
    if not rows:
        raise ValueError("The manifest must contain training rows")
    if any(not row["caption"].strip() or not Path(row["relative_path"]).is_file() for row in rows):
        raise ValueError("Every training row must give an existing image and nonempty caption")
    return rows


def read_image(path, resolution):
    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        if rgb.size != (resolution, resolution):
            rgb = ImageOps.fit(rgb, (resolution, resolution), method=Image.Resampling.BICUBIC)
        return np.array(rgb, dtype=np.uint8)


@torch.no_grad()
def precompute(pipeline, rows, config, device, dtype):
    pipeline.vae.eval().requires_grad_(False)
    pipeline.text_encoder.eval().requires_grad_(False)
    resolution = config["resolution"]
    batch_size = config["precompute_batch_size"]
    latents, embeddings = [], []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        rgb = np.stack([read_image(row["relative_path"], resolution) for row in batch])
        pixels = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device=device, dtype=dtype)
        pixels = pixels.div(127.5).sub(1)
        encoded = pipeline.vae.encode(pixels).latent_dist.mode() * pipeline.vae.config.scaling_factor
        inputs = pipeline.tokenizer([row["caption"].strip() for row in batch], padding="max_length",
                                    max_length=pipeline.tokenizer.model_max_length, truncation=True,
                                    return_tensors="pt").to(device)
        mask = inputs.attention_mask if getattr(pipeline.text_encoder.config, "use_attention_mask", False) else None
        conditions = pipeline.text_encoder(inputs.input_ids, attention_mask=mask).last_hidden_state
        latents.append(encoded.detach())
        embeddings.append(conditions.detach())
    return torch.cat(latents), torch.cat(embeddings)


def sample_indices(size, seed):
    rng = torch.Generator().manual_seed(seed)
    while True:
        yield from torch.randperm(size, generator=rng).tolist()


def memory_stats(device):
    if device.type != "cuda":
        return {"peak_allocated_mib": None, "peak_reserved_mib": None}
    return {"peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 2)}


def save_adapter(model, path):
    state = get_peft_model_state_dict(model, adapter_name=TRAINING_ADAPTER)
    layers = convert_state_dict_to_diffusers({name: weight.detach().float().cpu() for name, weight in state.items()})
    StableDiffusionPipeline.save_lora_weights(path, unet_lora_layers=layers, safe_serialization=True)


def train_rank(model, rank, latents, embeddings, scheduler, config, device):
    cuda = device.type == "cuda"
    model.train().requires_grad_(False)
    torch.manual_seed(config["seed"])
    model.add_adapter(LoraConfig(r=rank, lora_alpha=rank, target_modules=config["target_modules"],
                                 init_lora_weights="gaussian"), adapter_name=TRAINING_ADAPTER)
    model.enable_gradient_checkpointing()
    cast_training_params(model, dtype=torch.float32)
    trainable = [weight for weight in model.parameters() if weight.requires_grad]
    if not trainable or any(p.dtype != torch.float32 for p in trainable):
        raise RuntimeError("Expected float32 LoRA parameters and a frozen base model")
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=2048.0)
    rng = torch.Generator(device=device).manual_seed(config["seed"] + 1)
    indices = sample_indices(len(latents), config["seed"] + 2)
    checkpoints = sorted(config["checkpoint_steps"])
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    history, saves = [], []
    skipped = 0
    while len(history) < checkpoints[-1]:
        index = next(indices)
        latent = latents[index:index + 1]
        embedding = embeddings[index:index + 1]
        noise = torch.randn(latent.shape, generator=rng, device=device, dtype=latent.dtype)
        t = torch.randint(scheduler.config.num_train_timesteps, (1,), generator=rng, device=device)
        noisy = scheduler.add_noise(latent, noise, t)
        if scheduler.config.prediction_type == "v_prediction":
            target = scheduler.get_velocity(latent, noise, t)
        elif scheduler.config.prediction_type == "epsilon":
            target = noise
        else:
            raise ValueError(f"Unsupported base prediction type: {scheduler.config.prediction_type}")

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=cuda):
            prediction = model(noisy, t, encoder_hidden_states=embedding).sample
            loss = F.mse_loss(prediction.float(), target.float())
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError(f"Nonfinite loss at rank {rank}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous_scale:
            skipped += 1
            if skipped > 20:
                raise RuntimeError("Too many skipped optimizer updates during mixed-precision training")
            continue

        history.append(value)
        step = len(history)
        if step % 20 == 0 or step in checkpoints:
            recent = history[-20:]
            print(f"rank {rank}, step {step}/{checkpoints[-1]}: loss={sum(recent) / len(recent):.5f}", flush=True)
        if step in checkpoints:
            variant = f"r{rank}-s{step}"
            save_adapter(model, config["variants"][variant])
            saves.append({"variant": variant, "step": step, "seconds": round(perf_counter() - start, 2),
                          **memory_stats(device)})
    return {"rank": rank, "lora_alpha": rank, "trainable_parameters": sum(p.numel() for p in trainable),
            "updates": len(history), "skipped_updates": skipped, "seconds": round(perf_counter() - start, 2),
            "checkpoints": saves, "loss": history, **memory_stats(device)}


def run(config, device):
    start = perf_counter()
    rows = training_rows(config["manifest"])
    cuda = device.type == "cuda"
    dtype = torch.float16 if cuda else torch.float32
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    pipeline = load_pipeline(config, device, dtype)
    scheduler = DDPMScheduler.from_config(pipeline.scheduler.config)
    unet = pipeline.unet
    latents, embeddings = precompute(pipeline, rows, config, device, dtype)
    precompute_info = {"images": len(rows), "seconds_including_model_load": round(perf_counter() - start, 2),
                       "latent_shape": list(latents.shape), "text_embedding_shape": list(embeddings.shape),
                       **memory_stats(device)}
    del pipeline
    if cuda:
        torch.cuda.empty_cache()
    print(f"Cached {len(rows)} training latents and text embeddings.", flush=True)

    runs = []
    for index, rank in enumerate(config["ranks"]):
        if index:
            unet = UNet2DConditionModel.from_pretrained(
                config["base_model"], subfolder="unet", revision=config["base_revision"],
                torch_dtype=dtype, use_safetensors=config["base_use_safetensors"], local_files_only=True,
            ).to(device)
        runs.append(train_rank(unet, rank, latents, embeddings, scheduler, config, device))
        del unet
        if cuda:
            torch.cuda.empty_cache()

    metadata = {"config": config, "device": torch.cuda.get_device_name(device) if cuda else "CPU",
                "torch": str(torch.__version__), "diffusers": diffusers.__version__,
                "transformers": transformers.__version__, "peft": peft.__version__,
                "accelerate": accelerate.__version__, "frozen_base_dtype": str(dtype),
                "trainable_dtype": "torch.float32", "prediction_type": scheduler.config.prediction_type,
                "precompute": precompute_info, "runs": runs, "seconds": round(perf_counter() - start, 2)}
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "training.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("Finished four LoRA checkpoints.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model.json")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = parser.parse_args()
    run(json.loads(Path(args.config).read_text(encoding="utf-8")), select_device(args.device))
