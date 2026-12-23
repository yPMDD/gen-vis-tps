# TP4 verification record

- Verified 22,000 source-indexed examples across independent train, validation and test subsets, balanced across four classes.
- Trained the class-conditioned U-Net for 16 epochs. Recorded 72.29 seconds training time, 651.85 MiB allocated peak and 712 MiB reserved peak. Reloaded the checkpoint and validated the declared DDPM/DDIM and guidance settings.
- Trained the independent feature classifier on real training images and checked it against 4,000 test references. Verified 2,400 generated images, six matched-seed profiles and 24 class-level metric rows. Checked the sample grid and trade-off plot.
- Executed the five notebooks, verified the local app's class, steps, guidance and timing controls, and decoded the demo recording.
- Rendered the report and checked the 10-minute defense. Hosted notebook execution remains unverified.
