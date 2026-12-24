# TP6 verification record

| Deliverable | Local check |
| --- | --- |
| Data | Prepared 850 ModelNet10 meshes across two categories. The LLFF archive supplies 55 photographs and compatible COLMAP cameras. |
| Models | Trained a conditional point-cloud VAE and fitted 3,600 Gaussian splats on the local RTX 2060 SUPER. |
| Evaluation | Generated 32 shapes per category and measured nearest held-out Chamfer, coverage, and diversity. Benchmarked both scene variants on the seven matched camera poses. |
| Notebooks | Executed all five notebooks against the recorded datasets and results. |
| Viewer | Verified shape selection and rotation and browser playback metadata. Decoded all 55 frames of the 11-second flythrough. |
| Report | Rendered and checked seven PDF pages. The defense outline allocates ten minutes. |
| VRAM | PyTorch reserved up to 538 MiB for shape training and 196 MiB for scene fitting. Hosted Colab or Kaggle execution remains unverified. |

The supplied LLFF pose calibration may include information from reserved photographs. Every rendered test pixel was held out of the Gaussian fitting loss. [Data card](../data/dataset_card.md)
