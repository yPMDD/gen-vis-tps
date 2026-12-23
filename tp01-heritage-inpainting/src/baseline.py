"""Evaluate OpenCV Telea on the fixed zellige pilot masks."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import platform
from statistics import mean, median
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, __version__ as pillow_version

from src.dataset import load_crop, read_manifest
from src.masks import make_mask


def damage_image(reference, mask):
    damaged = reference.copy()
    damaged[mask] = 0
    return damaged


def inpaint_telea(damaged, mask, radius):
    output = cv2.inpaint(damaged, mask.astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA)
    output[~mask] = damaged[~mask]
    return output


def score_hole(reference, output, mask):
    differences = reference[mask].astype(np.float64) - output[mask]
    mae = np.abs(differences).mean()
    mse = np.square(differences).mean()
    psnr = 10 * np.log10(255**2 / mse) if mse else float("inf")
    return float(mae), float(psnr)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(cases):
    groups = defaultdict(list)
    for case in cases:
        groups[case["target_coverage"], "all"].append(case)
        groups[case["target_coverage"], case["mask_shape"]].append(case)

    return [
        {
            "target_coverage": coverage,
            "mask_shape": shape,
            "cases": len(rows),
            "mean_actual_coverage": round(mean(r["actual_coverage"] for r in rows), 6),
            "mean_masked_mae": round(mean(r["masked_mae"] for r in rows), 4),
            "mean_masked_psnr_db": round(mean(r["masked_psnr_db"] for r in rows), 4),
            "median_inpaint_ms": round(median(r["inpaint_ms"] for r in rows), 4),
        }
        for (coverage, shape), rows in sorted(groups.items())
    ]


def write_preview(path, size, reference_row, shape, cases):
    margin, gutter, row_label = 14, 10, 54
    heading, footer = 52, 46
    panel_width = 3 * size + 2 * gutter
    width = 2 * margin + row_label + panel_width
    height = heading + len(cases) * (size + gutter) + footer
    board = Image.new("RGB", (width, height), "#f5f2ec")
    draw = ImageDraw.Draw(board)
    ink = "#292621"
    draw.text((margin, 12), f"OpenCV Telea | {shape.title()} masks", fill=ink)
    left = margin + row_label
    for column, label in enumerate(("Original crop", "Simulated damage", "Telea completion")):
        draw.text((left + column * (size + gutter), 33), label, fill=ink)
    for index, (coverage, *images) in enumerate(cases):
        top = heading + index * (size + gutter)
        draw.text((margin, top + size // 2 - 5), f"{coverage:.0%}", fill=ink)
        for column, pixels in enumerate(images):
            board.paste(Image.fromarray(pixels), (left + column * (size + gutter), top))

    credit_top = height - footer + 3
    credit = f'Photo by {reference_row["author"]} | {reference_row["license"]} | Wikimedia Commons'
    draw.text((margin, credit_top), credit, fill=ink)
    draw.text((margin, credit_top + 16), reference_row["source_url"], fill=ink)
    board.save(path)


def run(config, split):
    rows = [row for row in read_manifest(config["manifest"]) if row["split"] == split]
    if not rows:
        raise ValueError(f"No dataset samples in split: {split}")
    size = config["image_size"]
    output_dir = Path(config["output_dir"])
    if split != "test":
        output_dir = output_dir / split
    output_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    previews = defaultdict(list)
    preview_row = next(
        (row for row in rows if row["sample_id"] == config["preview_sample"]), rows[0]
    )
    for row in rows:
        reference = load_crop(row, config["source_dir"], size)
        for coverage in config["coverages"]:
            for shape in config["mask_shapes"]:
                mask = make_mask(size, shape, coverage, config["seed"], row["sample_id"])
                damaged = damage_image(reference, mask)
                start = perf_counter()
                output = inpaint_telea(damaged, mask, config["radius"])
                elapsed_ms = (perf_counter() - start) * 1000
                if not np.array_equal(output[~mask], reference[~mask]):
                    raise RuntimeError(f'Visible pixels changed for {row["sample_id"]}')
                mae, psnr = score_hole(reference, output, mask)
                cases.append({
                    "sample_id": row["sample_id"],
                    "split": split,
                    "mask_shape": shape,
                    "target_coverage": coverage,
                    "actual_coverage": round(float(mask.mean()), 6),
                    "masked_mae": mae,
                    "masked_psnr_db": psnr,
                    "inpaint_ms": round(elapsed_ms, 6),
                })
                if row is preview_row:
                    previews[shape].append((coverage, reference, damaged, output))

    write_csv(output_dir / "cases.csv", cases)
    summary = summarize(cases)
    write_csv(output_dir / "summary.csv", summary)
    run_info = {
        "config": config,
        "split": split,
        "platform": platform.system(),
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pillow": pillow_version,
    }
    (output_dir / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    for shape, images in previews.items():
        write_preview(output_dir / f"preview_{shape}.png", size, preview_row, shape, images)

    print(f"{len(rows)} {split} images, {len(cases)} cases, OpenCV {cv2.__version__}")
    print("Coverage | Masked MAE | Masked PSNR (dB) | Median inpaint (ms)")
    for row in summary:
        if row["mask_shape"] == "all":
            print(
                f'{row["target_coverage"]:8.0%} | {row["mean_masked_mae"]:10.2f} | '
                f'{row["mean_masked_psnr_db"]:16.2f} | {row["median_inpaint_ms"]:19.2f}'
            )
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/telea_pilot.json")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    args = parser.parse_args()
    with Path(args.config).open(encoding="utf-8") as handle:
        run(json.load(handle), args.split)
