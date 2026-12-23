# TP3 verification record

- Verified 269 source assets against the manifest and found no identical decoded images across the four splits.
- Trained the CNN, GAN and conditional diffusion model at both scales. Selected epochs 16, 3 and 22 on validation patches and reloaded the checkpoint for inference.
- Verified 152 test rows covering 19 images, two scales and four methods. Checked dimensions, PSNR, SSIM, LPIPS, latency and memory.
- Inspected matched crops and all eight examples in the edge catalogue. Rows record image, scale, method and crop coordinates.
- Executed five notebooks locally. Exercised both scales, all four methods, synchronized zoom and PNG export. Recorded and decoded the final-weight MP4.
- Rendered the seven-page report and reviewed the 10-minute defense outline. Hosted notebook execution remains unverified.
