# DermaMNIST 64 dataset card

This project uses the 64 × 64 RGB DermaMNIST release from MedMNIST+, based on the HAM10000 dermoscopy collection. The official split contains 7,007 training, 1,003 validation, and 2,005 test images across seven categories. Dermatofibroma is the rarest training class, with 80 samples. Detailed class counts are in [split_summary.csv](split_summary.csv). [MedMNIST+ release](https://zenodo.org/records/10519652) · [HAM10000 dataset paper](https://doi.org/10.1038/sdata.2018.161)

## Local setup

From the TP2 folder, run `python -m data.download`. The script saves the 100,130,190-byte file under `data/raw/dermamnist_64.npz` and verifies the MD5 `b70a2f5635c6199aeaa28c31d7202e1f` published with the release. The repository keeps the download script and class counts. Keep the archive in the ignored local cache.

The `src.dataset.load_split` reader preserves the official image order and labels and returns 64 × 64 RGB arrays with flat integer labels. The two generators use the official training split only. Augmentation uses synthetic images only in classifier training. Evaluation uses the real validation and test splits. The synthetic-only TSTR classifiers are evaluated on real images as well.

## Split verification and limitations

All 10,015 images were decoded and validated against the official split sizes. A byte-level check found 10,013 distinct RGB arrays, two duplicate pairs within splits, and no exact RGB duplicates across splits. Published analysis documents that different views of the same lesion can still cross the official DermaMNIST partitions. We preserve the official partitions for the assigned benchmark and interpret model scores and copy-audit reference distances within that benchmark. [DermaMNIST dataset-quality study](https://www.nature.com/articles/s41597-025-04382-5)

## License and attribution

DermaMNIST is licensed under CC BY-NC 4.0. Educational result panels containing source crops identify them as real references from DermaMNIST and credit MedMNIST+ and HAM10000. Synthetic outputs in the demo are labeled as synthetic. Models and examples are for coursework in generative imaging. Cite the MedMNIST paper and original HAM10000 paper when reusing the dataset. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) · [MedMNIST v2 paper](https://doi.org/10.1038/s41597-022-01721-8) · [HAM10000 paper](https://doi.org/10.1038/sdata.2018.161)
