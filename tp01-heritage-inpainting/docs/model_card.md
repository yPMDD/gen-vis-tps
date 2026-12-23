# Model card · zellige inpainting

## Overview

This project compares an OpenCV Telea baseline, a masked GAN, and a VQ-VAE with a conditional PixelCNN. Given a square RGB crop and Boolean mask, each method proposes RGB values for the marked region. An output composites the input exactly outside the mask. For PixelCNN the seed controls which latent tokens are sampled.

## Intended use

The models are intended for a visual generative AI course study of simulated damage in Moroccan zellige photographs. The local demo lets a viewer compare several proposals around one mask. A generated motif is a hypothesis whose cultural context and source attribution should travel with the image in an archival or heritage setting.

## Data and evaluation

The versioned experiment configuration names the manifest, source directory, image size, mask families, coverage targets, and seed. Manifest rows record source, author, license, split, group, and crop coordinates. Source and site grouping constrain overlap between train and test. Report the exact split sizes from the manifest and the held-out cases in the benchmark.

Evaluation compares methods on the same masks. Read [`cases.csv`](../results/benchmark/cases.csv) for masked MAE, PSNR, SSIM, and latency per input and [`summary.csv`](../results/benchmark/summary.csv) for aggregates. The output preserves visible pixels by design and the benchmark and interactive endpoint check the property on actual outputs.

## Limitations

- The source domain is a curated selection of zellige photos. Results depend on site coverage and can change on unfamiliar patterns, manuscript images, and real surface damage.
- The training and test masks represent synthetic holes. Lighting and camera perspective in a reference photo are also part of its appearance.
- Structural fidelity to a known reference and plausibility of an alternate motif measure different properties. Inspect example grids and report both.
- Inference time depends on the local environment. PixelCNN generation involves sequential token prediction.

## Reproducibility and attribution

Follow the [project README](../README.md) to retrieve the data and rebuild the weights. The [dataset card](../data/dataset_card.md) covers the frozen benchmark, while the [pilot audit](dataset_audit.md) records the initial source decision. Preserve source credits and describe crop and inpainting edits when redistributing visual results.
