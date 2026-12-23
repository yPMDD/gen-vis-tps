# Moroccan zellige inpainting dataset

The frozen benchmark contains **1,001 image patches from 64 source photos**. It is intended for testing how inpainting methods continue tile patterns under simulated damage. The [manifest](zellige_final.csv) records the title, author, requested attribution, license, source page, image download URL, checksum, split, site group, and crop coordinates for every patch.

## Reproduce the data

From the TP1 folder, run the following command. The 64 files require about 50 MB and are cached under `data/raw/wikimedia/`. The downloader verifies file bytes against the frozen manifest and reuses matching downloads.

```powershell
python -m data.download_pilot --manifest data/zellige_final.csv --source-dir data/raw/wikimedia
```

The `src.dataset` loader applies EXIF orientation, crops the recorded rectangle, and resizes it to 128 × 128 RGB with Lanczos resampling. The original 24-source pilot remains reproducible with `data/zellige_pilot.csv` and its [audit](../docs/dataset_audit.md).

## Selection and grouping

On 2026-12-23, the course-referenced Kaggle dataset's public metadata endpoint returned HTTP 403, so we could not verify its inventory or reuse terms. We screened JPEGs with a compatible Creative Commons license from the Commons categories for Moroccan zellij and Kasbah Telouet. We kept regions dominated by recognizable tile patterns and screened out people, text-heavy areas, substantial existing damage, and apparent duplicate uploads. Standard Wikimedia thumbnails supplied the downloaded image bytes. [Course-referenced Kaggle listing](https://www.kaggle.com/datasets/zelligproject/moroccan-zellige) · [Zellij in Morocco](https://commons.wikimedia.org/wiki/Category:Zellij_in_Morocco) · [Zellij in Kasbah Telouet](https://commons.wikimedia.org/wiki/Category:Zellij_in_Kasbah_Telouet) · [Wikimedia thumbnail sizes](https://www.mediawiki.org/wiki/Common_thumbnail_sizes)

Each source contributes a manually selected square region, or multiple square regions when suitable. A larger region also yields up to a 5 × 5 regular grid of smaller patches. Each subpatch is at least 160 pixels before resizing. Source photos and their derived patches stay together, and known locations and probable repeated views share a site group. Where the source is imprecise, we group conservatively by the available location or collection information. We preserved the pilot groups' splits, placed Kasbah Telouet in test, and retained all validation overview crops while thinning 36 validation subpatches using a deterministic ordering of their sample IDs.

| Split | Patches | Source photos | Site groups |
| --- | ---: | ---: | ---: |
| Train | 692 | 45 | 22 |
| Validation | 162 | 10 | 4 |
| Test | 147 | 9 | 5 |
| Total | 1,001 | 64 | 31 |

The patch split is approximately 69/16/15. Each test patch receives seeded square, centered and irregular masks at approximately 10%, 20% and 40% coverage, yielding 1,323 test cases. A patch is a view of a pattern that may also appear elsewhere in its group. The Royal Palace of Fez contributes 79 of the 147 test patches, so aggregate results weight that site heavily. The grouped split limits leakage among known locations. Unidentified sites and similar motifs across sites remain possible.

## Licenses and reuse

| License | Source photos |
| --- | ---: |
| CC BY-SA 4.0 | 35 |
| CC BY-SA 3.0 | 13 |
| CC BY-SA 2.0 | 3 |
| CC BY 4.0 | 1 |
| CC BY 3.0 | 2 |
| CC BY 2.0 | 9 |
| CC0 | 1 |

Retain the source title, creator, source link, license and requested attribution when redistributing a crop or visual result. Identify crop, masking and completion edits and carry through the applicable terms for any ShareAlike adaptations. The linked Commons file page provides the source-specific attribution details. [Wikimedia Commons reuse guidance](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia)
