# TP5 verification record

| Deliverable | Local check |
| --- | --- |
| Data and provenance | Decoded 31 licensed photographs and verified that training and held-out site groups are disjoint. |
| Rank and training sweep | Verified the four readable adapter files and the recorded 120 updates for each rank. |
| Matched benchmark | Scored 80 outputs across the same eight prompts and two seeds for the base and four adapters. |
| Local reproducibility | Ran all five notebooks with the recorded checkpoints and benchmark outputs. |
| Interactive demo | Generated pairs at two adapter strengths, verified the PNG export, and decoded the 15-second MP4. |
| Report and defense | Rendered and inspected seven PDF pages. The defense outline allocates ten minutes. |
| GPU footprint | Peak PyTorch-reserved GPU memory was 2,868 MiB during training preparation and 2,136 MiB during benchmark inference. Hosted Colab and Kaggle execution is pending. |

The [benchmark](../results/summary.csv) reports CLIP alignment, training and held-out neighbors, exact-match checks, latency, and memory. The [data card](../data/dataset_card.md) describes the 24 training images and seven held-out images. The [run instructions](../README.md) reproduce the adapters from the pinned base and training configuration.
