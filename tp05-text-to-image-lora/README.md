# TP5 · LoRA for Moroccan carved doors

Adapt a pretrained text-to-image model with a small licensed set of Moroccan carved wooden doors. Train two LoRA ranks, save two checkpoints per rank, and compare all four settings with the same unadapted base.

## Run locally

Use Python 3.11 from this project directory. The first command installs CUDA PyTorch. The first run downloads the pretrained model and the independent CLIP scorer.

```powershell
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m data.download
python -m src.train --device cuda
python -m src.evaluate --device cuda
python -m demo.app
```

The trained adapters and generated evaluation images are kept locally. The documented commands reproduce them from the frozen manifest and configurations. [Dataset card](data/dataset_card.md) · [Segmind Tiny-SD base model](https://huggingface.co/segmind/tiny-sd)

## Evaluation protocol

Each variant generates two images per fixed prompt at 512 × 512, with the same seeds and inference settings. Prompt alignment uses the cosine of the matching CLIP text and image embeddings and the matching prompt's rank among eight door prompts and four distractors. CLIP similarity measures nearest training and held-out images. Exact pixel hashes and a 64-bit difference hash provide additional duplicate checks. The nearest-neighbor panel pairs generated outputs with credited training photographs for visual inspection. [CLIP model card](https://huggingface.co/openai/clip-vit-base-patch32)

## Results

The two 120-step adapters ranked the intended prompt first for 75% of their 16 images each. The base reached 62.5% and had the highest mean matching-prompt cosine at 0.3693. Across 80 images, the pixel check found zero exact matches with the 24 training crops. The local RTX 2060 SUPER run peaked at 2,868 MiB of PyTorch-reserved memory during training preparation and 2,136 MiB during the generation benchmark. [Full benchmark](results/summary.csv)

- [Fixed-seed comparison grid](results/prompt_grid.png) and [nearest-neighbor audit](results/nearest_neighbors.png)
- [Interactive demo instructions and video](demo/README.md)
- [Seven-page report](report/rapport_tp05.pdf) and [ten-minute defense outline](report/soutenance_tp05.md)
