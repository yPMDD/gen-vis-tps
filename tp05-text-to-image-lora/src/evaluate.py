"""Compare the base pipeline and LoRA sweep under fixed prompts and seeds."""

import argparse
from collections import defaultdict
import csv
import gc
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import textwrap
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F
from transformers import CLIPModel, CLIPProcessor

from src.inference import load_generator


def generate_images(config, device, directory):
    generate = load_generator(config["model_config"], device.type)
    records = []
    for variant in config["variants"]:
        warmup = config["prompts"][0]["text"]
        generate(warmup, config["seeds"][0] - 1, variant=variant, strength=config["strength"], steps=config["steps"])
        directory_variant = directory / variant
        directory_variant.mkdir(parents=True, exist_ok=True)
        for prompt in config["prompts"]:
            for seed in config["seeds"]:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                start = perf_counter()
                image = generate(prompt["text"], seed, variant=variant, strength=config["strength"], steps=config["steps"])
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = (perf_counter() - start) * 1000
                if image.mode != "RGB" or image.size != (512, 512):
                    raise ValueError(f"Expected a 512×512 RGB output from {variant}, got {image.size} {image.mode}")
                sample_path = directory_variant / f"{prompt['id']}_{seed}.png"
                image.save(sample_path)
                records.append({"variant": variant, "prompt_id": prompt["id"], "seed": seed,
                                "image_path": sample_path.as_posix(), "generation_ms": elapsed,
                                "allocated_vram_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0,
                                "reserved_vram_mib": torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else 0.0})
        print(f"Generated {variant}: {len(config['prompts']) * len(config['seeds'])} images", flush=True)
    del generate
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    info = {"config": config, "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU", "records": records}
    temporary = directory / "generation.tmp"
    temporary.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    temporary.replace(directory / "generation.json")
    print("GPU generation complete; scoring on CPU", flush=True)
    return info


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def image_identity(image):
    pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = (pixels[:, :-1] > pixels[:, 1:]).flatten()
    shape_hash = int.from_bytes(np.packbits(bits).tobytes(), "big")
    return sha256(image.tobytes()).hexdigest(), shape_hash


@torch.inference_mode()
def image_features(paths, model, processor, batch_size=8):
    vectors = []
    identities = []
    for start in range(0, len(paths), batch_size):
        batch = [load_rgb(path) for path in paths[start:start + batch_size]]
        inputs = processor(images=batch, return_tensors="pt")
        vectors.append(F.normalize(model.get_image_features(pixel_values=inputs.pixel_values), dim=1))
        identities.extend(image_identity(image) for image in batch)
    return torch.cat(vectors), identities


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"]].append(row)
    return [
        {"variant": variant, "images": len(group), "mean_prompt_cosine": mean(row["prompt_cosine"] for row in group),
         "mean_prompt_rank": mean(row["prompt_rank"] for row in group),
         "top1_prompt_rate": mean(row["prompt_rank"] == 1 for row in group),
         "mean_prompt_margin": mean(row["prompt_margin"] for row in group),
         "mean_nearest_train_cosine": mean(row["nearest_train_cosine"] for row in group),
         "mean_nearest_test_cosine": mean(row["nearest_test_cosine"] for row in group),
         "most_similar_train_cosine": max(row["nearest_train_cosine"] for row in group),
         "min_train_hash_distance": min(row["min_train_hash_distance"] for row in group),
         "exact_train_matches": sum(row["exact_train_match"] for row in group),
         "median_generation_ms": median(row["generation_ms"] for row in group),
         "max_allocated_vram_mib": max(row["allocated_vram_mib"] for row in group),
         "max_reserved_vram_mib": max(row["reserved_vram_mib"] for row in group)}
        for variant, group in groups.items()
    ]


def grids(output, config, rows, train):
    lookup = {(row["variant"], row["prompt_id"], row["seed"]): row for row in rows}
    side, pitch, left = 145, 153, 154
    variants = config["variants"]
    board = Image.new("RGB", (left + pitch * len(variants) + 8, 39 + pitch * len(config["prompts"]) + 8), "#f6f1e8")
    draw = ImageDraw.Draw(board)
    draw.text((10, 10), "Fixed prompts", fill="#2b3033")
    for column, variant in enumerate(variants):
        draw.text((left + column * pitch, 10), variant, fill="#2b3033")
    for index, prompt in enumerate(config["prompts"]):
        y = 32 + index * pitch
        draw.multiline_text((10, y + 20), textwrap.fill(prompt["label"], 19), fill="#2b3033")
        for column, variant in enumerate(variants):
            record = lookup[variant, prompt["id"], config["seeds"][0]]
            board.paste(load_rgb(record["image_path"]).resize((side, side), Image.Resampling.LANCZOS), (left + column * pitch, y))
    board.save(output / "prompt_grid.png")

    best = [max((row for row in rows if row["variant"] == variant), key=lambda row: row["nearest_train_cosine"])
            for variant in variants]
    side, pitch, top = 152, 166, 32
    board = Image.new("RGB", (690, top + pitch * len(best) + 6), "#f6f1e8")
    draw = ImageDraw.Draw(board)
    for x, label in ((10, "Variant"), (112, "Generated"), (278, "Closest training image")):
        draw.text((x, 10), label, fill="#2b3033")
    for index, row in enumerate(best):
        y = top + index * pitch
        source = train[row["nearest_train_index"]]
        draw.multiline_text((10, y + 14), f'{row["variant"]}\n{row["nearest_train_cosine"]:.3f}', fill="#2b3033")
        board.paste(load_rgb(row["image_path"]).resize((side, side), Image.Resampling.LANCZOS), (112, y))
        board.paste(load_rgb(source["relative_path"]).resize((side, side), Image.Resampling.LANCZOS), (278, y))
        credit = f'{source["author"]}\n{source["license"]}\n{source["source_url"]}'
        draw.multiline_text((443, y + 14), "\n".join(textwrap.fill(line, 32) for line in credit.splitlines()), fill="#2b3033")
    board.save(output / "nearest_neighbors.png")


def score_images(config, generated):
    with Path(config["manifest"]).open(encoding="utf-8", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    train = [row for row in manifest if row["split"] == "train"]
    test = [row for row in manifest if row["split"] == "test"]
    if not train or not test:
        raise ValueError("Expected training and held-out manifest rows")
    processor = CLIPProcessor.from_pretrained(config["clip_model"], revision=config["clip_revision"], use_fast=False)
    model = CLIPModel.from_pretrained(config["clip_model"], revision=config["clip_revision"],
                                      use_safetensors=False, weights_only=True).cpu().eval()
    texts = [prompt["text"] for prompt in config["prompts"]] + config["distractors"]
    with torch.inference_mode():
        tokens = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        text_embeddings = F.normalize(model.get_text_features(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask), dim=1)
    records = generated["records"]
    outputs, output_ids = image_features([row["image_path"] for row in records], model, processor)
    training, train_ids = image_features([row["relative_path"] for row in train], model, processor)
    heldout, _ = image_features([row["relative_path"] for row in test], model, processor)
    prompt_scores, train_scores, test_scores = (outputs @ bank.T for bank in (text_embeddings, training, heldout))
    indices = {prompt["id"]: index for index, prompt in enumerate(config["prompts"])}
    train_pixels = {digest for digest, _ in train_ids}
    rows = []
    for row_index, record in enumerate(records):
        expected = indices[record["prompt_id"]]
        scores = prompt_scores[row_index]
        own = scores[expected].item()
        alternative = torch.cat((scores[:expected], scores[expected + 1:])).max().item()
        train_cosine, image_index = train_scores[row_index].max(dim=0)
        digest, perceptual_hash = output_ids[row_index]
        source = train[image_index.item()]
        rows.append({**record, "prompt_cosine": own, "prompt_rank": 1 + int((scores > own).sum()),
                     "prompt_margin": own - alternative, "nearest_train_cosine": train_cosine.item(),
                     "nearest_train_index": image_index.item(), "nearest_train_path": source["relative_path"],
                     "nearest_train_source_url": source["source_url"], "nearest_test_cosine": test_scores[row_index].max().item(),
                     "min_train_hash_distance": min((perceptual_hash ^ other).bit_count() for _, other in train_ids),
                     "exact_train_match": digest in train_pixels})
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cases.csv", rows)
    write_csv(output / "summary.csv", summarize(rows))
    grids(output, config, rows, train)
    calibration = (heldout @ training.T).max(dim=1).values.numpy()
    metadata = {"config": config, "generation_device": generated["device"], "scoring_device": "CPU",
                "cases": len(rows), "train_references": len(train), "heldout_references": len(test),
                "candidate_prompts": len(texts), "heldout_to_train_mean_cosine": float(np.mean(calibration)),
                "heldout_to_train_p95_cosine": float(np.quantile(calibration, 0.95)),
                "max_reserved_vram_mib": max(row["reserved_vram_mib"] for row in rows)}
    (output / "evaluation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Scored {len(rows)} paired generations across {len(config['variants'])} variants.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/evaluation.json")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    sample_dir = Path(config["sample_dir"])
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.score_only:
        generated = json.loads((sample_dir / "generation.json").read_text(encoding="utf-8"))
        if generated["config"] != config:
            raise ValueError("Saved generations use a different evaluation configuration")
    else:
        generated = generate_images(config, torch.device(device_name), sample_dir)
    score_images(config, generated)
