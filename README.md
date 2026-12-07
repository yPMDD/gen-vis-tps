# Moroccan zellige inpainting

Project 1 of the visual generative AI assignment. We simulate damage to Moroccan zellige photos and compare how well three methods continue the tile patterns. This first milestone includes a curated dataset pilot and the OpenCV Telea baseline.

## Run the pilot

Run these commands from the project root with Python 3.11 or later.

```powershell
python -m pip install -r requirements.txt
python -m data.download_pilot
python -m src.baseline
```

The downloader verifies the checksum for each source and reuses verified downloads in `data/raw/wikimedia/`. The baseline evaluates the held-out test split by default. Use `python -m src.baseline --split validation` to run the validation split. Settings are in [configs/telea_pilot.json](configs/telea_pilot.json).

The same workflow is available in [01 · Dataset audit](notebooks/01_data_pilot.ipynb) and [02 · OpenCV baseline](notebooks/02_telea_baseline.ipynb). For Colab or Kaggle, make the project files available locally, install the requirements, and point the notebook at the project root. The baseline runs on CPU. Downloading the data for the first time requires internet access.

## Data and results

- [Dataset audit](docs/dataset_audit.md) documents the source decision, screening, grouped splits, and limitations.
- [Pilot manifest](data/zellige_pilot.csv) records crop coordinates, attribution, licenses, and checksums.
- [Baseline results](results/telea_pilot/README.md) documents the metrics and shows what happens as the hole gets larger.
