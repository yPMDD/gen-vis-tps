# TP1 verification record

| Deliverable | Local acceptance check |
| --- | --- |
| Data and attribution | Verified 64 downloaded file checksums and decoded 1,001 distinct crops. Source IDs, hashes and site groups were exclusive to their assigned splits. |
| Baseline | Reproduced all 36 original Telea pilot PSNR values. Scored Telea again on the expanded held-out benchmark. |
| Learned models | Trained the GAN, VQ-VAE and conditional PixelCNN on the RTX 2060 SUPER. Saved a local checkpoint and verified it loads for both CPU and GPU inference. |
| Matched evaluation | Verified all nine mask conditions for each crop, yielding 4,374 validation and 3,969 test method outputs. Confirmed score rows match across methods and visible pixels are preserved. |
| Figures and result tables | Reopened all eight PNG panels, checked the case and summary CSV counts, and confirmed separate single-image latency records. |
| Notebooks | Ran all five numbered notebooks locally with the recorded training checkpoint and benchmark artifacts. |
| Interactive demo | Loaded an input image, drew a mask and verified four completions. Recorded the actual session and decoded the 16.25-second MP4. |
| Report and defense | Rendered and inspected all seven report pages and checked the accompanying 10-minute defense outline. |
| Portable execution | The runnable configuration used 340 MiB of PyTorch-reserved GPU memory at peak during training. Colab or Kaggle execution has not been verified. |

The dataset, model, submission and integration work received independent checks within the TP1 team. The local checkpoint can be regenerated from the pinned environment, frozen manifest and run configuration. The report records site concentration and other benchmark limitations.
