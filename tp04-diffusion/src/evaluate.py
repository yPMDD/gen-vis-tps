"""Compare Fashion-MNIST sampling schedules sharing initial seeds and weights."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch

from src.dataset import CLASS_NAMES, load_split
from src.diffusion import load_sampler
from src.feature_classifier import Features, features


def distribution(embedding):
    values = np.asarray(embedding, dtype=np.float64)
    return values.mean(0), np.cov(values, rowvar=False)


def frechet(first, second):
    mu_first, cov_first = first
    mu_second, cov_second = second
    values, vectors = np.linalg.eigh(cov_first)
    square_root = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T
    product = square_root @ cov_second @ square_root
    product = (product + product.T) / 2
    root_trace = np.sqrt(np.maximum(np.linalg.eigvalsh(product), 0)).sum()
    return float(max(0, np.square(mu_first - mu_second).sum() + np.trace(cov_first + cov_second) - 2 * root_trace))


def metrics(real, real_labels, generated, labels, prediction):
    scores = []
    for label, name in enumerate(CLASS_NAMES):
        actual = distribution(real[real_labels == label])
        proposed = distribution(generated[labels == label])
        diversity = np.sqrt(np.trace(proposed[1]) / np.trace(actual[1]))
        scores.append({"label": name, "class_accuracy": float((prediction[labels == label] == label).float().mean()),
                       "feature_frechet": frechet(actual, proposed), "diversity_ratio": float(diversity)})
    return scores


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def montage(path, samples):
    tile, gap, columns, left, header = 47, 3, 4, 128, 35
    stride = tile + gap
    canvas = Image.new("RGB", (left + len(CLASS_NAMES) * columns * stride + 12, header + len(samples) * stride + 10), "#f8f6ef")
    draw = ImageDraw.Draw(canvas)
    for label, name in enumerate(CLASS_NAMES):
        draw.text((left + label * columns * stride, 10), name, fill="#212439")
    for index, (title, batch) in enumerate(samples):
        y = header + index * stride
        draw.multiline_text((9, y + 8), title, fill="#212439", spacing=3)
        for label, photos in enumerate(batch):
            for column, pixels in enumerate(photos):
                x = left + (label * columns + column) * stride
                canvas.paste(Image.fromarray(pixels).resize((tile, tile), Image.Resampling.NEAREST), (x, y))
    canvas.save(path)


def plot_tradeoff(path, rows):
    figure, (quality, agreement) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for index, row in enumerate(rows):
        text = f"{row['sampler'].upper()} {row['steps']} / g={row['guidance']:g}"
        quality.scatter(row["ms_per_image"], row["feature_frechet"], label=text, color=f"C{index}", s=45)
        agreement.scatter(row["diversity_ratio"], row["class_accuracy"], color=f"C{index}", s=45)
    quality.set(xlabel="Milliseconds per image in batches", ylabel="Class-averaged feature Fréchet distance", xscale="log")
    agreement.set(xlabel="Within-class feature spread / real spread", ylabel="Feature-classifier class agreement", ylim=(0, 1.025))
    agreement.axvline(1, linestyle=":", color="#3a3b4d")
    for axis in (quality, agreement):
        axis.grid(alpha=0.25)
    quality.legend(fontsize=8)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def run(config, device):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    sample = load_sampler(config["model_config"], device.type)
    encoder = Features().to(device).eval()
    encoder.load_state_dict(torch.load(config["feature_checkpoint"], weights_only=True, map_location="cpu"))
    real_images, real_labels = load_split("test", config["data_root"])
    real_predicted, real_features = features(encoder, real_images, device)
    requested = torch.arange(len(CLASS_NAMES)).repeat(config["samples_per_class"])
    batch_size = config["batch_size"]
    cuda = device.type == "cuda"
    rows, per_class = [], []
    pictures = [("Real test", [real_images[real_labels == label][:4, 0].add(1).mul(127.5).round().byte().numpy()
                               for label in range(len(CLASS_NAMES))])]
    for setting in config["profiles"]:
        sampler, steps, guidance = (setting[key] for key in ("sampler", "steps", "guidance"))
        sample(requested[:batch_size], sampler, steps, guidance, config["seed"] - 1)
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        synthesized, batch_times = [], []
        for batch_index, labels in enumerate(requested.split(batch_size)):
            start = perf_counter()
            generated = sample(labels, sampler, steps, guidance, config["seed"] + batch_index)
            if cuda:
                torch.cuda.synchronize(device)
            batch_times.append((perf_counter() - start) * 1000)
            synthesized.append(torch.as_tensor(generated).cpu())
        single_times = []
        for label in range(3):
            start = perf_counter()
            sample([label], sampler, steps, guidance, config["seed"] + 100 + label)
            if cuda:
                torch.cuda.synchronize(device)
            single_times.append((perf_counter() - start) * 1000)
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else 0.0
        images = torch.cat(synthesized)
        if images.shape != (len(requested), 1, 28, 28) or not torch.isfinite(images).all():
            raise ValueError(f"Invalid output from {setting}")
        logits, embedding = features(encoder, images.mul(2).sub(1), device)
        class_scores = metrics(real_features, real_labels, embedding, requested, logits.argmax(1))
        per_class.extend({**setting, **row} for row in class_scores)
        row = {**setting, "samples": len(images), "ms_per_image": sum(batch_times) / len(images),
               "single_image_ms": median(single_times), "peak_vram_mib": peak,
               **{key: mean(score[key] for score in class_scores) for key in ("class_accuracy", "feature_frechet", "diversity_ratio")}}
        rows.append(row)
        pictures.append((f"{sampler.upper()} {steps}  g={guidance:g}",
                         [images[requested == label][:4, 0].clamp(0, 1).mul(255).round().byte().numpy()
                          for label in range(len(CLASS_NAMES))]))
        print(json.dumps(row), flush=True)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", rows)
    write_csv(output / "per_class.csv", per_class)
    montage(output / "samples.png", pictures)
    plot_tradeoff(output / "tradeoff.png", rows)
    metadata = {"config": config, "device": torch.cuda.get_device_name(device) if cuda else "CPU",
                "reference_images": len(real_images), "reference_class_accuracy": float((real_predicted.argmax(1) == real_labels).float().mean()),
                "feature_dimension": 64, "generated_images": sum(row["samples"] for row in rows),
                "timing": "Warm-up omitted. Batched throughput includes the full generation call and output transfer. Single-image timing is the median of three calls."}
    (output / "evaluation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/evaluation.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    run(json.loads(Path(args.config).read_text(encoding="utf-8")), torch.device(device))
