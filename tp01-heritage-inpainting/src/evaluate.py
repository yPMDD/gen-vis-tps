"""Compare Telea, GAN and VQ-VAE + PixelCNN on matching held-out masks."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, __version__ as pillow_version
import torch

from src.baseline import damage_image, score_hole, write_csv
from src.experiment import Zellige, arguments, choose_device, read_config
from src.inference import Restorer


def timed(restore, *args):
    start = perf_counter()
    output = restore(*args)
    return output, (perf_counter() - start) * 1000


def masked_ssim(reference, output, mask):
    first, second = reference.astype(np.float64), output.astype(np.float64)

    def blur(image):
        return cv2.GaussianBlur(image, (11, 11), 1.5)

    a, b = blur(first), blur(second)
    variance_a = blur(first ** 2) - a ** 2
    variance_b = blur(second ** 2) - b ** 2
    covariance = blur(first * second) - a * b
    c1, c2 = (255 * 0.01) ** 2, (255 * 0.03) ** 2
    similarity = ((2 * a * b + c1) * (2 * covariance + c2)) / (
        (a ** 2 + b ** 2 + c1) * (variance_a + variance_b + c2)
    )
    return float(similarity[mask].mean())


def summary(cases):
    groups = defaultdict(list)
    for row in cases:
        for shape in (row["mask_shape"], "all"):
            groups[row["method"], row["target_coverage"], shape].append(row)
    return [
        {"method": method, "target_coverage": coverage, "mask_shape": shape, "cases": len(rows),
         "mean_masked_mae": round(mean(row["masked_mae"] for row in rows), 4),
         "mean_masked_psnr_db": round(mean(row["masked_psnr_db"] for row in rows), 4),
         "mean_masked_ssim": round(mean(row["masked_ssim"] for row in rows), 5),
         "median_inpaint_ms": round(median(row["inpaint_ms"] for row in rows), 3)}
        for (method, coverage, shape), rows in sorted(groups.items())
    ]


def preview(path, title, cases):
    size = cases[0][1][0].shape[0]
    start, pitch = 56, size + 10
    row_height = pitch + 25
    canvas = Image.new("RGB", (start + 5 * pitch, 48 + len(cases) * row_height), "#f5f2ec")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), title, fill="#27222c")
    for column, label in enumerate(("Original", "Masked", "Telea", "GAN", "VQ-VAE + PixelCNN")):
        draw.text((start + column * pitch, 30), label, fill="#27222c")
    for index, (label, images, row) in enumerate(cases):
        top = 47 + index * row_height
        draw.text((12, top + size // 2), label, fill="#27222c")
        for column, pixels in enumerate(images):
            canvas.paste(Image.fromarray(pixels), (start + column * pitch, top))
        draw.text((start, top + size + 3), f'{row["author"]} · {row["license"]} · cropped and masked', fill="#27222c")
        draw.text((start, top + size + 17), row["source_url"], fill="#27222c")
    canvas.save(path)


def run(config, device, split):
    test = Zellige(config, split)
    restorer = Restorer(config, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    output_dir = Path(config["output_dir"])
    if split != "test":
        output_dir = output_dir / split
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_row = next((row for row in test.rows if row["sample_id"] == config["preview_sample"]), test.rows[0])
    cases = []
    single_image_times = []
    grids = defaultdict(list)
    examples = {}
    for row_index, row in enumerate(test.rows):
        reference = test.crop(row)
        count = len(test.conditions)
        first = row_index * count
        conditions = [test.case(index) for index in range(first, first + count)]
        masks = [case[-1] for case in conditions]
        inputs = [damage_image(reference, mask) for mask in masks]
        seed = config["seed"] + row_index
        discrete_batch, discrete_time = timed(restorer.discrete_batch, inputs, masks, seed)
        for index, ((_, coverage, shape, mask), damaged) in enumerate(zip(conditions, inputs, strict=True)):
            telea, telea_time = timed(restorer.telea, damaged, mask)
            gan, gan_time = timed(restorer.adversarial, damaged, mask)
            methods = (("Telea", telea, telea_time, 1), ("GAN", gan, gan_time, 1),
                       ("VQ-VAE + PixelCNN", discrete_batch[index], discrete_time / count, count))
            if row is preview_row:
                _, single_discrete_time = timed(restorer.discrete, damaged, mask, seed)
                for method, elapsed in (("Telea", telea_time), ("GAN", gan_time),
                                        ("VQ-VAE + PixelCNN", single_discrete_time)):
                    single_image_times.append({"method": method, "sample_id": row["sample_id"], "mask_shape": shape,
                                               "target_coverage": coverage, "inpaint_ms": elapsed})
            rendered = []
            for method, result, elapsed, batch_size in methods:
                if not np.array_equal(result[~mask], reference[~mask]):
                    raise RuntimeError(f"Visible pixels changed for {row['sample_id']} under {method}")
                mae, psnr = score_hole(reference, result, mask)
                rendered.append(result)
                cases.append({"method": method, "sample_id": row["sample_id"], "mask_shape": shape,
                              "target_coverage": coverage, "actual_coverage": float(mask.mean()),
                              "masked_mae": mae, "masked_psnr_db": psnr,
                              "masked_ssim": masked_ssim(reference, result, mask), "inpaint_ms": elapsed,
                              "timing_batch_size": batch_size})
            images = [reference, damaged, *rendered]
            if row is preview_row:
                grids[shape].append((f"{coverage:.0%}", images, row))
            gan_psnr = cases[-2]["masked_psnr_db"]
            example = (f"{coverage:.0%}", images, row)
            if "best" not in examples or gan_psnr > examples["best"][0]:
                examples["best"] = (gan_psnr, example)
            if "worst" not in examples or gan_psnr < examples["worst"][0]:
                examples["worst"] = (gan_psnr, example)
        print(f"{split}: {row_index + 1}/{len(test.rows)}", flush=True)
    write_csv(output_dir / "cases.csv", cases)
    write_csv(output_dir / "summary.csv", summary(cases))
    write_csv(output_dir / "single_image_latency.csv", single_image_times)
    for shape, rows in grids.items():
        preview(output_dir / f"preview_{shape}.png", f"Zellige restoration | {shape.title()} masks", rows)
    preview(output_dir / "gan_extremes.png", "Highest and lowest GAN masked PSNR", [examples[key][1] for key in ("best", "worst")])
    info = {"split": split, "crops": len(test.rows), "method_cases": len(cases), "config": config,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "torch": torch.__version__, "opencv": cv2.__version__, "numpy": np.__version__, "pillow": pillow_version,
            "peak_vram_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2) if device.type == "cuda" else None,
            "peak_reserved_vram_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 2) if device.type == "cuda" else None}
    (output_dir / "evaluation.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--split", default="test", choices=("test", "validation"))
    args = parser.parse_args()
    run(read_config(args.config), choose_device(args.device), args.split)
