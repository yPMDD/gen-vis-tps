# TP3 · Low-cost super-resolution

Compare bicubic resizing, a compact reconstruction CNN, a GAN, and a lightweight conditional diffusion model on the same ×2 and ×4 inputs. Train on a reduced DIV2K set and measure held-out image quality, runtime, memory and unsupported structures on Set5 and Set14.

## Run locally

Use Python 3.11 and run these commands from the TP3 directory. The first command installs CUDA builds for the local NVIDIA GPU. CPU PyTorch also works with `--device cpu`.

```powershell
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m data.download
python -m src.train --device auto
python -m src.evaluate --device auto
python -m demo.app
```

The [dataset card](data/dataset_card.md) records source selection and the held-out splits. Training reads bounded, bicubic-paired patches and stores trained weights locally in `checkpoints/`. Evaluation runs on complete benchmark images and writes the matched case table and visual comparisons to `results/`.

The benchmark trims each reference to a size divisible by the scale and creates its low-resolution input by Pillow bicubic downsampling. Metrics use the same scale-pixel border trim for every output. PSNR and SSIM use full-range BT.601 luma, and LPIPS uses the RGB SqueezeNet backbone. Single-image timings include the upscale call and transfer to the returned image. The memory table reports the incremental allocations and allocator reservations for the neural methods on CUDA.

## Verified local results

GAN led PSNR on both datasets and both scales. CNN had the lowest LPIPS in all four comparisons. Diffusion added visible grain to some smooth areas. Training took 79.74 seconds on the RTX 2060 SUPER and peaked at 518.54 MiB allocated by PyTorch. Neural inference peaked at 78 MiB reserved.

- [All 152 cases](results/cases.csv), [quality, timing and memory](results/summary.csv), and [training log](results/training.json)
- [Matched crops](results/qualitative.png) and [unsupported-edge catalogue](results/hallucinations.png)
- [Report](report/rapport_tp03.pdf), [defense](report/soutenance_tp03.md), and [demo recording](demo/demo_tp03.mp4)
- [Model card](docs/model_card.md) and [verification record](docs/deliverables.md)
