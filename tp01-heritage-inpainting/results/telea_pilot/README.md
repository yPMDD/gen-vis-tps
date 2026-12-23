# OpenCV Telea pilot results

Four held-out photos, three mask types, and three target coverages gave 36 inpainting cases. Every case used a 128 × 128 crop and an OpenCV Telea radius of 3 pixels on CPU. The square mask was randomly positioned, the center mask was a centered square, and the irregular mask used a seeded contour. The image and mask configuration are fixed in [telea_pilot.json](../../configs/telea_pilot.json).

[Summary CSV](summary.csv) · [Per-case CSV](cases.csv) · [Run configuration and versions](run_info.json) · [Centered masks](preview_center.png) · [Random squares](preview_square.png) · [Irregular masks](preview_irregular.png)

MAE is the mean absolute difference per RGB channel on a 0–255 scale. PSNR uses the mean squared error inside the hole. Both metrics exclude visible pixels. Summary rows average per-case scores and report median inpainting time, including the copy-back of visible pixels. Runtime varies by machine and run.

In the centered example, the output picks up color from the edge of the hole and blurs the tile lines inward. Even at 10% it misses the small orange center of the rosette. The mean masked error rises slightly as the holes grow. PSNR stays near 10.5 dB across sizes in this pilot. This is a four-photo benchmark for checking the pipeline and observing failure modes.

Preview photo by Dimitry B., licensed under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The panels show a square crop, a simulated mask, and the OpenCV completion. [Original photo and attribution](https://commons.wikimedia.org/?curid=49717188)
