"""Benchmark learned super-resolution against bicubic on matched LR images."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import cv2
import lpips
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from src.dataset import list_images, make_pair
from src.inference import make_upscaler


METHODS = ("bicubic", "cnn", "gan", "diffusion")


def image_pair(path, scale):
    with Image.open(path) as raw:
        low, target = make_pair(ImageOps.exif_transpose(raw), scale)
    if min(target.size) < 16:
        raise ValueError(f"Image is too small: {path}")
    return np.asarray(target).copy(), np.asarray(low).copy()


def luma(pixels):
    return pixels.astype(np.float64) @ np.array([0.299, 0.587, 0.114])


def detail_mask(reference, estimate):
    def gradients(pixels):
        channel = luma(pixels) / 255
        x = cv2.Sobel(channel, cv2.CV_64F, 1, 0, ksize=3, scale=0.125)
        y = cv2.Sobel(channel, cv2.CV_64F, 0, 1, ksize=3, scale=0.125)
        return np.hypot(x, y)

    reference_edges = gradients(reference)
    estimate_edges = gradients(estimate)
    threshold = max(0.045, float(np.quantile(reference_edges, 0.85)))
    supported = cv2.dilate((reference_edges >= threshold).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return (estimate_edges >= threshold) & ~supported


def quality(reference, prediction, scale, perceptual):
    valid = np.s_[scale:-scale, scale:-scale]
    first_rgb, second_rgb = reference[valid], prediction[valid]
    first, second = luma(first_rgb), luma(second_rgb)
    difference = np.square(first - second).mean()
    psnr = 10 * np.log10(255 ** 2 / difference) if difference else float("inf")

    def blur(values):
        return cv2.GaussianBlur(values, (11, 11), 1.5)

    mu_first, mu_second = blur(first), blur(second)
    var_first = blur(first ** 2) - mu_first ** 2
    var_second = blur(second ** 2) - mu_second ** 2
    covariance = blur(first * second) - mu_first * mu_second
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = (2 * mu_first * mu_second + c1) * (2 * covariance + c2)
    ssim /= (mu_first ** 2 + mu_second ** 2 + c1) * (var_first + var_second + c2)
    first_tensor = torch.from_numpy(first_rgb.copy()).permute(2, 0, 1)[None].float().div_(255)
    second_tensor = torch.from_numpy(second_rgb.copy()).permute(2, 0, 1)[None].float().div_(255)
    with torch.inference_mode():
        lpips_score = float(perceptual(first_tensor, second_tensor, normalize=True))
    return float(psnr), float(ssim.mean()), lpips_score


def timed_upscale(upscale, method, low, scale, seed, device):
    cuda = device.type == "cuda" and method != "bicubic"
    if cuda:
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    result = upscale(method, low, scale, seed)
    if cuda:
        torch.cuda.synchronize(device)
    ms = (perf_counter() - started) * 1000
    extra_mib = (torch.cuda.max_memory_allocated(device) - baseline) / 2**20 if cuda else 0.0
    reserved_mib = torch.cuda.max_memory_reserved(device) / 2**20 if cuda else 0.0
    return result, ms, extra_mib, reserved_mib


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(cases):
    buckets = defaultdict(list)
    for row in cases:
        buckets[row["dataset"], row["scale"], row["method"]].append(row)
    return [
        {"dataset": dataset, "scale": scale, "method": method, "images": len(rows),
         "mean_psnr_db": round(mean(row["psnr_db"] for row in rows), 5),
         "mean_ssim": round(mean(row["ssim"] for row in rows), 6),
         "mean_lpips": round(mean(row["lpips"] for row in rows), 6),
         "median_ms": round(median(row["ms"] for row in rows), 3),
         "max_inference_vram_mib": round(max(row["inference_vram_mib"] for row in rows), 2),
         "max_reserved_vram_mib": round(max(row["reserved_vram_mib"] for row in rows), 2),
         "mean_unsupported_edges": round(mean(row["unsupported_edge_fraction"] for row in rows), 6)}
        for (dataset, scale, method), rows in sorted(buckets.items())
    ]


def crop_box(height, width, focus=None, size=80):
    size = min(size, height, width)
    if focus is None:
        y, x = height // 2, width // 2
    else:
        count = cv2.boxFilter(focus.astype(np.float32), -1, (size, size), normalize=False)
        half = size // 2
        count[:half] = count[height - half + 1:] = 0
        count[:, :half] = count[:, width - half + 1:] = 0
        y, x = np.unravel_index(np.argmax(count), count.shape)
    top = max(0, min(height - size, y - size // 2))
    left = max(0, min(width - size, x - size // 2))
    return np.s_[top:top + size, left:left + size], left, top, size


def grid(path, title, headers, rows):
    side, left, top, pitch = 116, 125, 51, 123
    board = Image.new("RGB", (left + len(headers) * pitch + 8, top + len(rows) * pitch + 12), "#f5f3ed")
    draw = ImageDraw.Draw(board)
    draw.text((12, 11), title, fill="#252631")
    for column, label in enumerate(headers):
        draw.text((left + column * pitch, 31), label, fill="#252631")
    for index, (label, pictures) in enumerate(rows):
        y = top + index * pitch
        draw.multiline_text((12, y + 20), label, fill="#252631", spacing=4)
        for column, pixels in enumerate(pictures):
            picture = Image.fromarray(pixels).resize((side, side), Image.Resampling.NEAREST)
            board.paste(picture, (left + column * pitch, y))
    board.save(path)


def run(config, device):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    upscale = make_upscaler(config["model_config"], device.type)
    perceptual = lpips.LPIPS(net=config["lpips_backbone"], verbose=False).cpu().eval()
    for scale in config["scales"]:
        for method in METHODS:
            upscale(method, np.full((32, 32, 3), 127, dtype=np.uint8), scale, config["seed"])
    rows, illustrations = [], []
    catalog = {}
    for split in config["test_splits"]:
        paths = list_images(split, root=config["data_root"])
        for index, path in enumerate(paths):
            for scale in config["scales"]:
                reference, low = image_pair(path, scale)
                results = {}
                for method in METHODS:
                    prediction, ms, allocated, reserved = timed_upscale(upscale, method, low, scale, config["seed"], device)
                    if prediction.shape != reference.shape or prediction.dtype != np.uint8:
                        raise ValueError(f"Invalid output {prediction.dtype} {prediction.shape} from {method} for {path}")
                    psnr, ssim, distance = quality(reference, prediction, scale, perceptual)
                    excess = detail_mask(reference, prediction)
                    unsupported = float(excess[scale:-scale, scale:-scale].mean())
                    row = {"dataset": split, "image": path.stem, "scale": scale, "method": method,
                           "width": reference.shape[1], "height": reference.shape[0], "psnr_db": psnr,
                           "ssim": ssim, "lpips": distance, "ms": ms, "inference_vram_mib": allocated,
                           "reserved_vram_mib": reserved, "unsupported_edge_fraction": unsupported}
                    rows.append(row)
                    results[method] = prediction
                    if method in ("gan", "diffusion"):
                        region, left, top, size = crop_box(*reference.shape[:2], focus=excess)
                        crop_density = float(excess[region].mean())
                        key = split, scale, method
                        if key not in catalog or catalog[key][0]["unsupported_edge_crop_fraction"] < crop_density:
                            marked = prediction[region].copy()
                            marked[excess[region]] = (255, 50, 86)
                            candidate = {**row, "crop_x": left, "crop_y": top, "crop_size": size,
                                         "unsupported_edge_crop_fraction": crop_density}
                            catalog[key] = candidate, [reference[region], results["bicubic"][region], prediction[region], marked]
                if index == 0:
                    region, *_ = crop_box(*reference.shape[:2])
                    illustrations.append((f"{split} / {path.stem}\nx{scale}", [reference[region], *(results[m][region] for m in METHODS)]))
            print(f"{split} {index + 1}/{len(paths)}", flush=True)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cases.csv", rows)
    write_csv(output / "summary.csv", summarize(rows))
    write_csv(output / "hallucinations.csv", [row for row, _ in catalog.values()])
    gallery = [(f"{row['dataset']} {row['image']}\nx{row['scale']} {row['method']}", figures) for row, figures in catalog.values()]
    grid(output / "qualitative.png", "Matched central crops", ("Reference", "Bicubic", "CNN", "GAN", "Diffusion"), illustrations)
    grid(output / "hallucinations.png", "Strong edges missing from the reference | heuristic candidates",
         ("Reference", "Bicubic", "Learned output", "Unsupported edges"), gallery)
    metadata = {"config": config, "methods": METHODS, "method_cases": len(rows),
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                "torch": str(torch.__version__), "peak_reserved_vram_mib": max(row["reserved_vram_mib"] for row in rows),
                "low_resolution": "Pillow bicubic resize after trimming to scale-divisible dimensions",
                "metrics": "Full-range BT.601 luma PSNR/SSIM, CPU SqueezeNet RGB LPIPS, scale-pixel border trim",
                "timing": "End-to-end single image; CPU bicubic; selected device for learned methods; warm-up excluded"}
    (output / "evaluation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/evaluation.json")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    run(json.loads(Path(args.config).read_text(encoding="utf-8")), torch.device(name))
