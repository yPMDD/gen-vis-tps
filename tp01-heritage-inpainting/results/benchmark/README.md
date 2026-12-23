# TP1 final benchmark

The test split contained 147 crops from nine photographs in five site groups. Three shapes and three target coverages produced 1,323 distinct damaged inputs. Each method restored the same inputs, yielding 3,969 scored completions. Validation used 162 crops and 4,374 method outputs. The loader keeps known sites together, and every output was checked for exact preservation of visible pixels.

## Held-out quality and latency

| Method | Masked PSNR | Masked SSIM | Masked MAE | Median single-image latency |
| --- | ---: | ---: | ---: | ---: |
| OpenCV Telea | 13.23 dB | 0.3083 | 42.49 | 4.40 ms |
| Inpainting GAN | 11.76 dB | 0.2133 | 53.68 | 3.42 ms |
| VQ-VAE + PixelCNN | 10.52 dB | 0.1667 | 63.56 | 334.26 ms |

MAE is measured in 8-bit RGB values. SSIM averages the values centered on masked pixels, so windows at the boundary include some visible context. Single-image latency was measured over the nine conditions on the designated preview crop. Telea ran on CPU and the learned models on the RTX 2060 SUPER. The full case CSV records per-image amortized PixelCNN throughput for batches of nine masks and single-image latency for the other methods. Use the separate latency CSV for comparison at batch size one.

From 10% to 40% mask coverage, mean masked PSNR fell by 1.79 dB for Telea, 0.98 dB for the GAN and 1.04 dB for VQ-VAE + PixelCNN. Telea retained its lead across all three coverage levels. The preview panels show that even the strongest aggregate method can blur or break repeated lines inside holes. The Fez Royal Palace contributes 79 of 147 test crops, so the aggregate gives this site a large weight.

- [Test cases](cases.csv), [test summary](summary.csv), [single-image latency](single_image_latency.csv), and [test run metadata](evaluation.json)
- [Validation cases](validation/cases.csv), [validation summary](validation/summary.csv), and [validation run metadata](validation/evaluation.json)
- [Centered masks](preview_center.png), [square masks](preview_square.png), [irregular masks](preview_irregular.png), and [highest and lowest GAN PSNR examples](gan_extremes.png)
- [Training configuration and losses](training.json) and [source attribution manifest](../../data/zellige_final.csv)

The visual panels show crops, simulated damage and generated completions. The three test preview grids use a photograph by Dimitry B. under CC BY 2.0. [Source photograph](https://commons.wikimedia.org/?curid=49717188) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)

The test extremes grid uses a photograph by Werner100359 and is shared under CC BY-SA 4.0. The validation preview grids use a photograph by Orlysi and are shared under CC BY-SA 4.0. [Test source](https://commons.wikimedia.org/?curid=85811095) · [Validation source](https://commons.wikimedia.org/?curid=78238496) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

In the validation extremes grid, the highest-scoring row uses a photograph by Yastay under CC BY-SA 4.0. The lowest-scoring row uses a photograph by Matt Kieffer from London, United Kingdom, under CC BY-SA 2.0. Each row retains its source license. [Highest-scoring source](https://commons.wikimedia.org/?curid=46082760) · [Lowest-scoring source](https://commons.wikimedia.org/?curid=90955273) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)
