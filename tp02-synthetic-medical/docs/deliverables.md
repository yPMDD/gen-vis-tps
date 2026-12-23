# TP2 verification record

| Deliverable | Local acceptance check |
| --- | --- |
| Dataset | Verified the official 64-pixel archive checksum and the 7,007/1,003/2,005 official split counts. Recorded class frequencies, licensing and the established same-lesion limitation. |
| Conditional generators | Trained the CVAE for 16 epochs and the GAN for 20 on the real training split. Reloaded both checkpoints, verified seed repeatability, and checked outputs for all seven labels. |
| Classifier comparison | Executed six arms at two seeds with matched optimizer updates and exposure. Recomputed all test metrics from saved probabilities, checked each validation-selected epoch, and confirmed the test data was real in every arm. |
| Copy audit | Compared 4,200 generated images against training images and used 1,003 real validation queries as a reference. Checked exact and horizontally reflected pixels, reviewed the 51 flagged pairs, and reopened the review grid. |
| Figures, notebooks and demo | Verified the conditional sample, precision-recall and near-neighbor figures. Ran the five numbered notebooks locally, exercised the class and model controls and decoded the recorded MP4. |
| Report and defense | Rendered and reviewed the final report and checked the 10-minute defense outline. |
| Environment | Generator training peaked at 718.61 MiB allocated. The classifier runs peaked at 422 MiB reserved. Hosted notebook execution remains unverified. |

The checkpoint and synthetic training archive remain local. Regenerate them with the documented commands and fixed configurations.
