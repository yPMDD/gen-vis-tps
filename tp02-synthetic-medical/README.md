# TP2 · Controlled synthetic dermoscopy

Generate label-conditioned DermaMNIST images with a conditional VAE and a conditional GAN. Compare whether 300 extra examples of dermatofibroma help a small image classifier on the real official test split.

## Run locally

Use Python 3.11 from the TP2 directory. Install CUDA PyTorch first for NVIDIA acceleration, or use the CPU build and pass `--device cpu` to training and demo entry points.

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m data.download
python -m src.train_generators --device auto
python -m src.classifier --device auto
python -m src.audit_copies
python -m demo.app
```

Training creates local files under `checkpoints/` and `data/raw/`. The [dataset card](data/dataset_card.md) documents the verified archive, official splits, use terms and the known same-lesion overlap in the official benchmark. The [numbered notebooks](notebooks/) provide the data, baseline, generator, evaluation and demo workflow.

## Evaluation

All six arms use the same classifier architecture and matched optimizer updates. Real-only is compared with adding 300 resampled real rare-class images, 300 CVAE images, and 300 GAN images. The two TSTR arms train on balanced synthetic images and score on real data. Each arm selects its checkpoint on real validation macro F1 and evaluates it on the real official test split. Results cover accuracy, macro F1, rare-class precision, recall, F1, and step-integrated precision-recall area reported as average precision (AP).

The nearest-neighbor audit compares generated images with training images. The educational demo labels its generated output as synthetic.

## Verified local results

Each generator produced 2,100 images, with 300 per class. The copy audit found zero exact matches to training images, including horizontal reflections. It flagged 51 visually similar pairs for review using a validation-calibrated color and edge distance.

| Classifier training | Macro F1 | Rare-class F1 | Rare-class AP |
| --- | ---: | ---: | ---: |
| Real only | 0.430 | 0.000 | 0.164 |
| Real plus resampled rare images | 0.475 | 0.216 | 0.181 |
| Real plus CVAE rare images | 0.448 | 0.053 | 0.061 |
| Real plus GAN rare images | 0.433 | 0.267 | 0.144 |
| CVAE synthetic only, tested on real | 0.313 | 0.047 | 0.027 |
| GAN synthetic only, tested on real | 0.363 | 0.106 | 0.082 |

Results are means over two matched seeds on 2,005 real test images, including 23 dermatofibromas. GAN augmentation had the strongest rare-class F1 under argmax. Real resampling gave the highest rare-class AP and macro F1. The official split's documented lesion overlap and the small rare test count limit generalization.

- [Classifier summary](results/classifier_summary.csv), [per-seed metrics](results/classifier_metrics.csv), and [precision-recall plot](results/rare_class_pr.png)
- [Synthetic samples](results/conditional_samples.png) and [copy audit](results/copy_audit/README.md)
- [Report](report/rapport_tp02.pdf), [10-minute defense](report/soutenance_tp02.md), and [demo recording](demo/demo_tp02.mp4)
- [Model card](docs/model_card.md) and [verification record](docs/deliverables.md)
