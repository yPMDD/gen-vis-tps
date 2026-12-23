"""Build the TP1 report from the completed benchmark artifacts."""

import argparse
from collections import Counter, defaultdict
import csv
from html import escape
import json
from pathlib import Path
from statistics import mean, median

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image as ReportImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
INK = colors.HexColor("#172b26")
ACCENT = colors.HexColor("#17614c")
MUTED = colors.HexColor("#47645b")
RULE = colors.HexColor("#c9d9d2")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def styles():
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle("Kicker", parent=base["Normal"], textColor=ACCENT, fontName="Helvetica-Bold", fontSize=10, leading=14, spaceAfter=9),
        "title": ParagraphStyle("TitleLeft", parent=base["Title"], textColor=INK, fontName="Times-Roman", fontSize=39, leading=42, spaceAfter=16, alignment=TA_LEFT),
        "heading": ParagraphStyle("Heading", parent=base["Heading1"], textColor=INK, fontName="Times-Roman", fontSize=29, leading=33, spaceAfter=15),
        "sub": ParagraphStyle("Subhead", parent=base["Heading2"], textColor=ACCENT, fontSize=13, leading=17, spaceBefore=10, spaceAfter=5),
        "body": ParagraphStyle("Body", parent=base["BodyText"], textColor=INK, fontSize=10.5, leading=15, spaceAfter=10),
        "small": ParagraphStyle("Small", parent=base["BodyText"], textColor=MUTED, fontSize=8.6, leading=12, spaceAfter=8),
    }


def footer(canvas, doc):
    width, _ = A4
    canvas.setStrokeColor(RULE)
    canvas.line(45, 43, width - 45, 43)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(45, 30, "GENVIS  /  TP1  /  MOROCCAN ZELLIGE")
    canvas.drawRightString(width - 45, 30, str(doc.page))


def table(rows, widths):
    result = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef5f1")]),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
    ]))
    return result


def method_label(name):
    name = name.replace("_", " ").replace("-", " ").lower()
    if "telea" in name:
        return "OpenCV Telea"
    if "pixelcnn" in name or "vq" in name:
        return "VQ-VAE + PixelCNN"
    if "gan" in name:
        return "Inpainting GAN"
    return name.title()


def aggregate(cases):
    groups = defaultdict(list)
    for row in cases:
        groups[method_label(row["method"])].append(row)
    if len(groups) != 3:
        raise ValueError("The report requires completed results for all three methods.")
    keys = [{(row["sample_id"], row["mask_shape"], row["target_coverage"]) for row in rows} for rows in groups.values()]
    if any(key != keys[0] for key in keys[1:]) or any(len(rows) != len(keys[0]) for rows in groups.values()):
        raise ValueError("The report requires exactly one matched row per method and case.")
    return groups, keys[0]


def score(rows, key):
    return mean(float(row[key]) for row in rows)


def memory_label(value):
    return f"{value:.2f} MiB" if value is not None else "CPU run"


def build(config_path, destination):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    benchmark = ROOT / config["output_dir"]
    dataset = read_csv(ROOT / config["manifest"])
    cases = read_csv(benchmark / "cases.csv")
    training = json.loads((benchmark / "training.json").read_text(encoding="utf-8"))
    evaluation = json.loads((benchmark / "evaluation.json").read_text(encoding="utf-8"))
    latency_path = benchmark / "single_image_latency.csv"
    single_image_latencies = defaultdict(list)
    if latency_path.is_file():
        for row in read_csv(latency_path):
            single_image_latencies[method_label(row["method"])].append(float(row["inpaint_ms"]))
    methods, keys = aggregate(cases)
    method_order = list(methods)
    preview_source = next((row for row in dataset if row["sample_id"] == config["preview_sample"]), None)
    split_counts = Counter(row["split"] for row in dataset)
    photo_counts = {split: len({row["source_id"] for row in dataset if row["split"] == split}) for split in split_counts}
    site_counts = {split: len({row["group"] for row in dataset if row["split"] == split}) for split in split_counts}
    shape_count = len({shape for _, shape, _ in keys})
    heldout_samples = {sample for sample, _, _ in keys}
    heldout_count = len(heldout_samples)
    heldout_groups = Counter(row["group"] for row in dataset if row["sample_id"] in heldout_samples)
    largest_group_count = heldout_groups.most_common(1)[0][1]
    levels = sorted({float(target) for _, _, target in keys})
    if levels != sorted(config["coverages"]) or shape_count != len(config["mask_shapes"]):
        raise ValueError("Benchmark does not cover the configured masks and coverages.")
    winner = max(methods, key=lambda method: score(methods[method], "masked_psnr_db"))
    fidelity_summary = (f"On the measured test set, {winner} had the highest mean masked PSNR "
                        f"at {score(methods[winner], 'masked_psnr_db'):.2f} dB.")

    style = styles()
    story = []

    def paragraph(text, kind="body"):
        story.append(Paragraph(text, style[kind]))

    def section(number, heading):
        story.append(PageBreak())
        paragraph(f"TP1  /  {number:02d}", "kicker")
        paragraph(heading, "heading")

    def figure(path, max_width, max_height):
        with Image.open(path) as image:
            width, height = image.size
        scale = min(max_width / width, max_height / height)
        story.append(ReportImage(str(path), width * scale, height * scale, hAlign="LEFT"))
        story.append(Spacer(1, 8))

    paragraph("VISUAL GENERATIVE AI  /  PRACTICAL PROJECT 01", "kicker")
    paragraph("Restoring Moroccan<br/>zellige by inpainting", "title")
    paragraph("A matched comparison of a local interpolation baseline, an adversarial image model, and a sampling model over discrete visual codes.")
    paragraph("Abstract", "sub")
    paragraph(f"This project simulates missing portions of licensed zellige photographs at {config['image_size']} pixels square. The three inpainting methods were evaluated on the same {len(keys)} masks across {heldout_count} held-out crops. The visible pixels were copied back into each output before evaluation. {fidelity_summary} The report also compares structural similarity and runtime and illustrates visible changes in quality as the missing area grows.")
    story.append(Spacer(1, 8))
    story.append(table([
        ["Benchmark unit", "Recorded value"],
        ["Independent source photographs", sum(photo_counts.values())],
        ["Manifest crop rows", len(dataset)],
        ["Held-out crops represented", heldout_count],
        ["Methods × matched test cases", f"{len(methods)} × {len(keys)}"],
        ["Mask regimes", f"{shape_count} shapes × {len(levels)} target coverages"],
    ], [240, 230]))
    paragraph("Questions", "sub")
    paragraph("How well does each method reproduce the unavailable tile structure? How do mask coverage and geometry affect quality? Can a model produce several visually plausible proposals for the same damaged region?")

    section(2, "Data and simulated damage")
    paragraph("Collection and provenance", "sub")
    paragraph("The task uses square crops of zellige photographs. Source identifiers, site groups, crop coordinates, author names, and file-level reuse terms are stored in the manifest. The source image is orientation-corrected before cropping and resampled to the configured square size. The attribution for published previews accompanies the generated materials.")
    split_table = [["Split", "Crops", "Source photos", "Site groups"]]
    for split in ("train", "validation", "test"):
        split_table.append([split.title(), split_counts[split], photo_counts.get(split, 0), site_counts.get(split, 0)])
    story.append(table(split_table, [150, 90, 110, 120]))
    paragraph("Leakage controls", "sub")
    paragraph("Crops from one source stay in one site group, and a group stays in one split. Model weights are fit on training samples. Evaluation uses only the held-out split selected in the benchmark configuration. Several crops can describe the same physical site or source photograph, so source and site counts characterize independence more directly than crop counts.")
    if len(dataset) < 1000:
        paragraph(f"The finished manifest contains {len(dataset)} screened crops, below the course brief's suggested starting range of 1,000-1,500. The file-level licenses and independent group counts are reported alongside that crop total.")
    paragraph("Mask generation", "sub")
    paragraph("The square family uses a seeded random position, the centered family places the missing square around the image center, and the irregular family creates a distorted closed region. Each mask is regenerated with the same case key and seed for all methods. The coverage recorded per sample is the fraction of pixels inside the Boolean mask. Rounding to a pixel grid can shift actual coverage slightly from its target.")
    paragraph("Targets: " + ", ".join(f"{level:.0%}" for level in levels) + ". Test case identifiers and exact coverages are in results/benchmark/cases.csv.", "small")

    section(3, "Methods and experiment design")
    paragraph("OpenCV Telea", "sub")
    paragraph(f"The deterministic baseline fills a hole from its boundary using nearby visible colors and gradients. It uses a radius of {config['radius']:g} pixels. It has no fitted weights, which makes it convenient as an inexpensive reference at all three mask sizes.")
    paragraph("Inpainting GAN", "sub")
    paragraph("The generator conditions on the damaged image and its mask. A reconstruction objective guides pixel recovery and an adversarial objective probes the plausibility of the predicted texture. Copying the original pixel values outside the mask isolates the learned restoration to the portion intentionally removed.")
    paragraph("VQ-VAE and conditional PixelCNN", "sub")
    paragraph("The autoencoder learns to map images onto a grid of discrete codebook entries. The prior predicts code tokens in raster order with conditioning derived from visible input and its mask. Sampling the prior can produce several different image completions from the same visible context. The decoder maps the sampled codes back to RGB and the demo composites the predicted region with the visible input.")
    training_rows = [["Stage", "Epochs", "First loss", "Last loss"]]
    for stage, label in (("gan", "GAN generator"), ("vqvae", "VQ-VAE"), ("pixelcnn", "PixelCNN")):
        history = [row for row in training["history"] if row["stage"] == stage]
        training_rows.append([label, len(history), f"{history[0]['loss']:.4f}", f"{history[-1]['loss']:.4f}"])
    story.append(table(training_rows, [165, 80, 110, 115]))
    story.append(Spacer(1, 7))
    paragraph("The objectives differ by stage, so these loss values describe training progress within each stage.", "small")
    paragraph("Matched evaluation", "sub")
    paragraph("All methods receive the same blacked-out RGB inputs and Boolean masks. The test compares one reproducible completion per method and case. A separate interactive view renders two PixelCNN draws for exploring uncertainty. Error measures use the pixels inside the mask. Timing covers inpainting with all saved model weights already loaded.")
    if "training_masks_per_crop" in config:
        paragraph(f"Each GAN and prior epoch uses {config['training_masks_per_crop']} sampled conditions per crop. The held-out benchmark tests all shape and coverage combinations for each crop.")
    paragraph(f"The experiment configuration records seed {config['seed']} and input size {config['image_size']}. Training steps and model dimensions are versioned with the project.", "small")

    section(4, "Measured quality and runtime")
    paragraph("Matched test cases", "sub")
    paragraph("MAE is the mean absolute RGB error on a 0-255 scale. PSNR is expressed in decibels. SSIM summarizes local structure, averaged over windows centered on masked pixels. Windows near a mask boundary can include visible context. The table averages per-case quality scores.")
    quality = [["Method", "MAE", "PSNR (dB)", "SSIM", "Single-image ms"]]
    for label, rows in methods.items():
        latency = single_image_latencies[label]
        quality.append([label, f"{score(rows, 'masked_mae'):.2f}", f"{score(rows, 'masked_psnr_db'):.2f}",
                        f"{score(rows, 'masked_ssim'):.3f}", f"{median(latency):.2f}" if latency else "Unavailable"])
    story.append(table(quality, [152, 62, 86, 70, 100]))
    if latency_path.is_file():
        story.append(Spacer(1, 7))
        paragraph(f"Latency is the median of {len(next(iter(single_image_latencies.values())))} masks on one held-out crop. Telea runs on CPU and the neural methods run on {escape(training['device'])}. The bulk benchmark CSV also records batch-normalized timing where applicable.", "small")
    paragraph("Effect of hole size", "sub")
    results_by_size = [["Target coverage", *method_order]]
    for level in levels:
        results_by_size.append([f"{level:.0%}", *[f"{score([row for row in methods[label] if float(row['target_coverage']) == level], 'masked_psnr_db'):.2f}" for label in method_order]])
    story.append(table(results_by_size, [105, 119, 119, 127]))
    story.append(Spacer(1, 7))
    paragraph("Coverage table shows mean masked PSNR in dB. Exact metrics separated by mask shape and coverage are in results/benchmark/summary.csv.", "small")
    drift = []
    for label, rows in methods.items():
        small = score([row for row in rows if float(row["target_coverage"]) == levels[0]], "masked_psnr_db")
        large = score([row for row in rows if float(row["target_coverage"]) == levels[-1]], "masked_psnr_db")
        drift.append(f"{label} {large - small:+.2f} dB")
    paragraph(f"From {levels[0]:.0%} to {levels[-1]:.0%} masks, the change in mean masked PSNR was " + ", ".join(drift) + ". These figures describe average correspondence to the photo. Different continuations can score poorly despite being visually plausible.")

    section(5, "Visual comparison")
    paragraph("The result grid places the known crop next to the masked input and the three predicted completions. The different coverage rows expose where nearest-boundary propagation loses fine geometrical structure and where the learned models break local repetition.")
    preview = benchmark / "preview_center.png"
    figure(preview, 490, 440)
    paragraph("Figure 1. Matched center-mask comparisons. The source credit in the original grid also applies to this reproduction. Square and irregular grids appear in results/benchmark/.", "small")
    if preview_source:
        name = preview_source["attribution"] or preview_source["author"]
        credit = f'{preview_source["title"]} by {name}, {preview_source["license"]}'
        paragraph(f'<link href="{escape(preview_source["source_url"], quote=True)}" color="#17614c">{escape(credit)}</link>. Square crop and simulated edits.', "small")
    paragraph("Read the original and damaged crop first, then follow motif edges into the reconstructed area. Look for gaps or changes in line direction across the mask edge, smeared grout and shifts in repeated spacing. A proposed fill can join the boundary while changing the original pattern inside the hole.")

    section(6, "Reproduction and interactive demo")
    paragraph("Local workflow", "sub")
    paragraph("Use the dependency setup and download instructions in the TP1 README. Run <font face='Courier'>python -m src.train</font> to rebuild the checkpoints and <font face='Courier'>python -m src.evaluate</font> to recreate benchmark artifacts. Both commands read the versioned experiment configuration. The recorded test run metadata identifies the local device and measured memory, and the numbered notebooks mirror the script entry points.")
    story.append(table([
        ["Run environment", "Measured value"],
        ["Training device", training["device"]],
        ["Training elapsed", f"{training['seconds']:.1f} s"],
        ["Training peak allocated VRAM", memory_label(training["peak_vram_mib"])],
        ["Training peak reserved VRAM", memory_label(training.get("peak_reserved_vram_mib"))],
        ["Evaluation peak allocated VRAM", memory_label(evaluation["peak_vram_mib"])],
        ["Evaluation peak reserved VRAM", memory_label(evaluation.get("peak_reserved_vram_mib"))],
    ], [245, 225]))
    paragraph("Artifacts", "sub")
    story.append(table([
        ["Location", "Evidence"],
        ["data/", "Grouped split manifest and download instructions"],
        ["configs/experiment.json", "Run seed, masks, model sizes, and training schedule"],
        ["results/benchmark/cases.csv", "Matched per-case quality and latency"],
        ["results/benchmark/summary.csv", "Per-method and per-regime summaries"],
        ["results/benchmark/single_image_latency.csv", "Comparable single-image timings"],
        ["demo/", "Interactive application and recorded walkthrough"],
        ["docs/", "Dataset provenance, model usage, and limitations"],
    ], [205, 265]))
    paragraph("Demo protocol", "sub")
    paragraph("Start the application with <font face='Courier'>python -m demo.app</font>. Upload a tile crop, paint an area, and request four completions. The interface returns Telea, the GAN, and two conditional PixelCNN draws. Change the seed to explore additional stochastic fills. The endpoint checks output dimensions and exact preservation of visible pixels for every candidate.")
    paragraph("The notebook paths and runtime checks support local reruns. Hosted execution on Colab or Kaggle is unverified.", "small")

    section(7, "Interpretation and limitations")
    paragraph("What the measurements show", "sub")
    paragraph(f"{fidelity_summary} The per-coverage comparison indicates how quickly fidelity changes with the amount of missing context. The benchmark makes the method and mask effects directly comparable on these photographs, while the visual grid shows why a single score cannot capture all plausible repetitions of a geometric motif.")
    extremes = benchmark / "gan_extremes.png"
    if extremes.is_file():
        figure(extremes, 420, 153)
        paragraph("Figure 2. Highest and lowest GAN masked PSNR in the benchmark. The result selects extremes using known test references, an analysis unavailable for a genuinely damaged image.", "small")
        gan_cases = methods["Inpainting GAN"]
        highest = max(gan_cases, key=lambda row: float(row["masked_psnr_db"]))
        lowest = min(gan_cases, key=lambda row: float(row["masked_psnr_db"]))
        sample_sources = {row["sample_id"]: row for row in dataset}
        sources = []
        for rank, row in (("Top", highest), ("Bottom", lowest)):
            source = sample_sources[row["sample_id"]]
            name = escape(source["attribution"] or source["author"])
            url = escape(source["source_url"], quote=True)
            sources.append(f'{rank} row by <link href="{url}" color="#17614c">{name}, {escape(source["license"])}</link>')
        paragraph(". ".join(sources) + ". Square crops and simulated edits.", "small")
    paragraph("What the setup leaves open", "sub")
    paragraph(f"The masks simulate holes over clean crops. Real wear, fractures, and scanner artifacts can pose different restoration problems. The largest held-out site group accounts for {largest_group_count} of {heldout_count} test crops, so the aggregate reflects its motifs more heavily. Latency depends on the benchmark machine and settings, and it measures single-case inference.")
    paragraph("Use in heritage settings", "sub")
    paragraph("Generated regions are visual hypotheses. Preserve the original photo, the edit mask, and the source attribution when sharing a completion. A conservator can review whether a proposal respects the local period, material, and motif. Record generated edits clearly if the image enters a research or archival workflow.")
    paragraph("References and records", "sub")
    paragraph("Visual Generative AI course brief, Project 1 and common deliverables. The TP1 data provenance records and manifest document the reused Wikimedia Commons files and their terms. Benchmark evidence comes from the machine-readable files and preview grids in results/benchmark/. The repository contains the full model implementation and experiment configuration.")
    paragraph("The data audit documents the original pilot. See data/dataset_card.md for the frozen benchmark's provenance, split totals, and licensing breakdown, and the versioned manifest for per-file details.", "small")

    destination.parent.mkdir(parents=True, exist_ok=True)
    pdf = SimpleDocTemplate(str(destination), pagesize=A4, leftMargin=45, rightMargin=45, topMargin=52, bottomMargin=54,
                            title="Restoring Moroccan zellige by inpainting", author="GenVis TP1")
    pdf.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    arguments.add_argument("--output", type=Path, default=ROOT / "report/rapport_tp01.pdf")
    args = arguments.parse_args()
    build(args.config, args.output)
