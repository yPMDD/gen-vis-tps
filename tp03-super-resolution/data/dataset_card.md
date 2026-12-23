# TP3 dataset card

The super-resolution benchmark uses high-resolution photographs from fixed source partitions. It generates ×2 and ×4 low-resolution inputs locally with the same bicubic operator for all four methods.

| Split | Images | Source and selection |
| --- | ---: | --- |
| Training | 200 | Official DIV2K training archive, image IDs `0001`–`0200`. [DIV2K project page](https://data.vision.ee.ethz.ch/cvl/DIV2K/) |
| Validation | 50 | Official DIV2K validation archive, image IDs `0801`–`0850`. [DIV2K project page](https://data.vision.ee.ethz.ch/cvl/DIV2K/) |
| Test | 5 | All high-resolution Set5 PNGs, from the mirror pinned in the downloader. [Set5 source and citation](https://huggingface.co/datasets/eugenesiow/Set5) |
| Test | 14 | All high-resolution Set14 PNGs, from the mirror pinned in the downloader. [Set14 source and citation](https://huggingface.co/datasets/eugenesiow/Set14) |

The trainer fits weights on DIV2K training patches and uses DIV2K validation patches for model selection. Set5 and Set14 are used for the final comparison only. The published DIV2K subset covers the first 200 training IDs and first 50 validation IDs. It is a deterministic subset of the official partitions and its aggregate scores need not match a full-DIV2K run.

## Reproduce the inputs

Run `python -m data.download` from the TP3 directory. The downloader writes the source images under `data/raw/` and records each member's relative path, dimensions, mode, file size, SHA-256 digest and source URL in [manifest.csv](manifest.csv). If you already have the official DIV2K ZIPs, pass `--zip-dir PATH`. The remote path fetches only selected archive members with four range workers per split by default. Set `--range-workers 1` to use one per split. The downloader checks each remote member's header, decoded size and CRC against the ZIP directory, verifies cached DIV2K PNGs against the same size and CRC, checks both pinned test archives against SHA-256 digests, and validates each newly extracted PNG before replacing its destination.

During preparation, the model trainer reads one source at a time per worker and retains a bounded bank of seeded 128 × 128 HR crops and corresponding upsampled inputs. The full-image benchmark crops the right and bottom edges to dimensions divisible by the selected scale, then downsamples the RGB crop with Pillow bicubic resampling. It uses the HR target and the locally generated LR pair rather than the supplied low-resolution archives. Pillow's resampling, the border trim and this subset are relevant when comparing results to published benchmarks.

The local audit checked all 269 assets against manifest sizes, dimensions, color modes and SHA-256 digests. All encoded files and decoded RGB images were distinct. The loader returned exactly the manifest entries for each split, and RGB pairing passed at both scales.

## Source terms

The three source pages specify academic use. DIV2K states that the original rights holders retain copyright in their photographs. The raw source archives and extracted datasets are stored locally and excluded from Git. [DIV2K terms](https://data.vision.ee.ethz.ch/cvl/DIV2K/#license) · [Set5 terms](https://huggingface.co/datasets/eugenesiow/Set5#licensing-information) · [Set14 terms](https://huggingface.co/datasets/eugenesiow/Set14#licensing-information)
