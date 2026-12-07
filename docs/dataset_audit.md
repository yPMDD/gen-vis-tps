# Moroccan zellige dataset audit

Audited on 2026-12-07.

## Source decision

| Source | Evidence | Pilot use |
|---|---|---|
| Moroccan Zellige / Sketch2Tile (Kaggle) | The course brief estimates about 1,560 files. The companion paper describes tile images paired with sketches, so file counts and unique usable tile images are different quantities. The linked listing and public metadata endpoint returned HTTP 404 during this audit. The downloadable file inventory, photo provenance, and reuse terms could not be checked. | Pending source verification. [Course-referenced listing](https://www.kaggle.com/datasets/zelligproject/moroccan-zellige) · [Companion paper](https://doi.org/10.1016/j.asoc.2025.114509) |
| Wikimedia Commons | The main category returned 342 file records, including wider architecture shots, heavily damaged fragments, and non-tile subjects. We retrieved 37 candidate photos for visual review and checked attribution and license metadata for the 24 selected files. | 24 verified JPEG sources, with one manually chosen crop per source for the pilot. [Category](https://commons.wikimedia.org/wiki/Category:Zellij_in_Morocco) · [Reuse guidance](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia) |

## What we kept

Each crop is dominated by recognizable zellige geometry and has enough intact surface to serve as a reference for simulated damage. We selected a square region after applying the image's EXIF orientation and resize it to 128 × 128 using Lanczos. The [manifest](../data/zellige_pilot.csv) records its source file page, author and provided attribution, license and license link, download URL and SHA-256, split, site group, and oriented crop coordinates in source pixels. The downloaded source files occupy about 8.9 MB.

| License | Photos |
|---|---:|
| CC BY 2.0 | 2 |
| CC BY 3.0 | 1 |
| CC BY-SA 3.0 | 10 |
| CC BY-SA 4.0 | 10 |
| CC0 | 1 |

Keep the file-level attribution with any reused crop. Document crop and inpainting edits and carry through the applicable ShareAlike terms when distributing adaptations of BY-SA photos. The baseline preview uses a CC BY 2.0 photo. [Wikimedia reuse guidance](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia)

## Pilot split

| Split | Photos | Site groups |
|---|---:|---:|
| Train | 16 | 4 |
| Validation | 4 | 4 |
| Test | 4 | 4 |

Keeping sites together gives the pilot split of approximately 67/17/17. Photos from the same known site are grouped. Photos with only Marrakesh given as their location share a group. One photo titled “Moroccan mosaic” has an unspecified site and stays in train. The four test groups are the Mosque of Moulay Idriss, Dar Khalifa, a hotel in Saidia, and the Royal Palace in Fez.

The 24 sources have distinct checksums. Some sites contribute several similar views and two sites account for most of the training images. Before training the GAN, expand the pool of verified sites, group probable near-duplicates with their originals, and target the project's 70/15/15 split by group. The assignment's 1,000–1,500 image target remains a collection goal. Report the number of independent sources as well as crops when scaling up.
