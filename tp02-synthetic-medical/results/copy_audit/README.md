# DermaMNIST training-copy audit

Run `python -m src.audit_copies` from the TP2 folder after generating `data/raw/synthetic.npz`. The audit searches the entire real training split for each generated image, including images with different labels. It also finds the nearest real validation image for each generated query. The audit uses no test images.

- Exact copies are detected by SHA-256 of the decoded 64 × 64 RGB pixels. Exact horizontal reflections are flagged separately because the generators train with horizontal flips. Deliberate-copy controls flagged every inserted original and reflected copy.
- Similarity uses a Euclidean distance on RGB resized to 8 × 8 and 16 × 16 and luminance gradient magnitudes at 16 × 16. Normalizing each block by its dimension gives these blocks equal weight. The real validation-to-train nearest distances supply a bottom-5% reference threshold for flagging generated examples for inspection.
- The [per-image CSV](nearest_neighbors.csv) records the query split or method, archive index, class, digest, neighbors and flags. The [summary](summary.csv) reports the same comparison by model and class, including the rare class. The [review grid](nearest_neighbors.png) includes closest matches and dermatofibroma examples from each method and from the validation reference.

An exact match is evidence of copied pixels. A distance flag supports visual review and can occur between independently captured images with similar color and shape. This screen has limited ability to detect a rearranged, scaled or rotated training image. The official MedMNIST split also contains documented same-lesion overlap between real splits, which can make validation references closer to training photos. [DermaMNIST dataset-quality study](https://www.nature.com/articles/s41597-025-04382-5)

## Results

The real validation reference set 0.033224 as the cutoff. No generated image matched any of the 7,007 training images exactly, including after a horizontal reflection.

| Query set | Below threshold | Dermatofibroma below threshold | Median training distance |
| --- | ---: | ---: | ---: |
| CVAE | 16/2,100 (0.76%) | 5/300 (1.67%) | 0.04984 |
| Conditional GAN | 35/2,100 (1.67%) | 4/300 (1.33%) | 0.05245 |
| Real validation | 51/1,003 (5.08%) | 1/12 (8.33%) | 0.05237 |

Visual review of the 51 flagged generated-to-training pairs found shared color and lesion placement with visible differences in texture and contours. CVAE sample 1188 smooths out fine details visible in its nearest training image 33. GAN sample 683 and training image 4984 have similarly placed central marks with different contours and background detail. The GAN shows repeated textures on some outputs. These observations and the exact-pixel checks describe the inspected samples at 64 × 64.

The real reference images in the panel come from the MedMNIST+ 64 × 64 release of DermaMNIST, based on HAM10000, under CC BY-NC 4.0. The displayed archive indices are zero-based. [MedMNIST+](https://zenodo.org/records/10519652) · [HAM10000](https://doi.org/10.1038/sdata.2018.161) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
