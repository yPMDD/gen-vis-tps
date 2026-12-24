"""Load the frozen text-to-image base and switch between saved LoRA adapters."""

import json
import math
from pathlib import Path
from threading import Lock

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline


def select_device(device):
    if str(device) == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 5))
    return device


def load_pipeline(config, device, dtype):
    pipeline = StableDiffusionPipeline.from_pretrained(
        config["base_model"], revision=config["base_revision"], torch_dtype=dtype,
        use_safetensors=config["base_use_safetensors"],
    )
    pipeline.set_progress_bar_config(disable=True)
    return pipeline.to(device)


class Generator:
    def __init__(self, pipeline, config, device):
        self.pipeline = pipeline
        self.config = config
        self.device = device
        self.adapters = set()
        self.lock = Lock()

    def select_variant(self, variant, strength):
        if variant == "base":
            if self.adapters:
                self.pipeline.disable_lora()
            return
        if variant not in self.config["variants"]:
            raise ValueError(f"Unknown LoRA variant: {variant}")
        if variant not in self.adapters:
            directory = self.config["variants"][variant]
            self.pipeline.load_lora_weights(
                directory, weight_name="pytorch_lora_weights.safetensors",
                adapter_name=variant, local_files_only=True,
            )
            self.adapters.add(variant)
        self.pipeline.set_adapters(variant, adapter_weights=float(strength))
        self.pipeline.enable_lora()

    @torch.inference_mode()
    def __call__(self, prompt, seed, variant="base", strength=1.0, steps=None):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Provide a non-empty text prompt")
        if not math.isfinite(strength) or strength < 0:
            raise ValueError("LoRA strength must be finite and nonnegative")
        steps = self.config["inference_steps"] if steps is None else int(steps)
        if steps < 1:
            raise ValueError("Inference needs at least one denoising step")
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        resolution = self.config["resolution"]
        with self.lock:
            self.select_variant(variant, strength)
            result = self.pipeline(
                prompt=prompt, generator=generator, num_inference_steps=steps,
                width=resolution, height=resolution, guidance_scale=self.config["guidance_scale"],
            )
        return result.images[0].convert("RGB")


def load_generator(config_path="configs/model.json", device="auto"):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    device = select_device(device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipeline = load_pipeline(config, device, dtype)
    pipeline.scheduler = DPMSolverMultistepScheduler.from_config(pipeline.scheduler.config)
    return Generator(pipeline, config, device)
