# TP4 · Faster diffusion sampling

Train one class-conditioned U-Net on four Fashion-MNIST classes. Compare an ancestral 100-step DDPM with DDIM at 10, 25, 50 and 100 steps from matched initial noise. Compare guidance strengths 1 and 2 while holding DDIM at 25 steps.

## Run locally

Run from this directory using Python 3.11. The first command installs CUDA PyTorch and Torchvision. Training and evaluation also accept `--device cpu`.

```powershell
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m data.download
python -m src.train --device auto
python -m src.feature_classifier --device cpu
python -m src.evaluate --device auto
python -m demo.app
```

The [dataset card](data/dataset_card.md) documents the 16,000/2,000/4,000 train, validation and test split. The [numbered notebooks](notebooks/) cover data, feature-classifier baseline, diffusion training, sampler evaluation and inference. The U-Net and feature checkpoints are reproducible from the configuration and kept in `checkpoints/` locally.

Each evaluation profile uses 100 generated images per class. An independent classifier fitted on real training images measures agreement with the requested class. Its embeddings also give a macro-averaged per-class Fréchet distance to real test images and a within-class spread ratio relative to the real test split. Timing is recorded separately for throughput in batches and latency for an individual image.

## Verified local results

| Sampler | Guidance | Batched ms/image | Single-image ms | Class agreement | Feature Fréchet | Spread ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DDPM 100 | 1 | 18.24 | 1,031.33 | 99.75% | 1.857 | 0.868 |
| DDIM 10 | 1 | 1.61 | 79.29 | 99.50% | 4.020 | 0.768 |
| DDIM 25 | 1 | 3.33 | 189.72 | 99.25% | 1.863 | 0.860 |
| DDIM 50 | 1 | 6.88 | 456.80 | 98.75% | 1.423 | 0.894 |
| DDIM 100 | 1 | 13.98 | 755.81 | 98.50% | 1.264 | 0.910 |
| DDIM 25 | 2 | 5.80 | 319.82 | 100.00% | 8.227 | 0.691 |

At guidance 1, DDIM 25 achieved 5.48× the batched speed of DDPM 100 with a similar feature distance. DDIM 100 yielded the lowest feature distance. Raising guidance in the 25-step profile increased classifier agreement and reduced within-class spread. The feature classifier reached 98.87% on the real test split. The Fréchet scores are specific to its features and the fixed sample count.

- [Summary](results/summary.csv), [per-class metrics](results/per_class.csv), and [training log](results/training.json)
- [Generated examples](results/samples.png) and [quality, speed and diversity plot](results/tradeoff.png)
- [Report](report/rapport_tp04.pdf), [defense](report/soutenance_tp04.md), and [demo recording](demo/demo_tp04.mp4)
- [Model card](docs/model_card.md) and [verification record](docs/deliverables.md)
