# TP1 · Moroccan zellige inpainting

Restore simulated holes in Moroccan zellige images and compare OpenCV Telea, a compact inpainting GAN, and a VQ-VAE with a conditional PixelCNN prior. Methods receive the same RGB crops and masks. Scoring uses the masked region and inference restores the original values outside the hole.

## Run locally

Run the commands below from this TP folder with Python 3.11. Install CUDA PyTorch before the other packages to use an NVIDIA GPU. The training and evaluation commands also accept `--device cpu`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Using that interpreter or the activated environment, run the commands below. The source downloader checks the manifest's checksums, and training writes the weights to `checkpoints/inpainting.pt`. Source images and checkpoints are kept local and can be reproduced from the manifest and configuration.

```powershell
python -m data.download_pilot --manifest data/zellige_final.csv
python -m src.train --config configs/experiment.json
python -m src.evaluate --config configs/experiment.json --split validation
python -m src.evaluate --config configs/experiment.json --split test
python -m demo.app
```

The [numbered notebooks](notebooks/) cover data, baseline, models, evaluation and inference. Set `GENVIS_PROJECT_ROOT` to this folder when launching one from elsewhere. The [final dataset card](data/dataset_card.md) describes the 1,001 licensed crops and site-grouped splits. Use the same configuration to reproduce model settings, mask seeds and the evaluation protocol.

## Verified local results

Telea had the best held-out masked PSNR and SSIM at all three tested hole sizes. The GAN reached 11.76 dB overall and the VQ-VAE + PixelCNN reached 10.52 dB, compared with Telea's 13.23 dB. All three preserved visible pixels on every test case. Training on the RTX 2060 SUPER took 93.44 s and peaked at 340 MiB of PyTorch-reserved VRAM.

- [Benchmark tables and figures](results/benchmark/README.md)
- [Demo video](demo/demo_tp01.mp4)
- [Final report](report/rapport_tp01.pdf) and [10-minute defense outline](report/soutenance_tp01.md)
- [Model card](docs/model_card.md) and [verification record](docs/deliverables.md)

The notebooks were checked locally. A hosted Colab or Kaggle run remains unverified.

## Original Telea pilot

```powershell
python -m data.download_pilot
python -m src.baseline
```

The [pilot data audit](docs/dataset_audit.md) describes the 24 source images and split decisions. See the [pilot results](results/telea_pilot/README.md) for the 36 original held-out cases and examples.
