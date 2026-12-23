# Local demo

From the TP1 folder, set up the environment and train or retrieve the checkpoints as described in the [project README](../README.md). Run:

```powershell
python -m demo.app --device auto
```

Open `http://127.0.0.1:7860`. Upload a tile image, paint a mask, and select **Generate 4 completions**. The result cards show Telea, the inpainting GAN, and two VQ-VAE + PixelCNN samples. Choose a result label to save its PNG. The seed controls stochastic sampling. The app uses the center square of the uploaded photo and preserves visible pixels in that square.

The [walkthrough video](demo_tp01.mp4) records the local app executing the three methods with the held-out sample credited in the video. To rebuild it, install `imageio-ffmpeg` and `playwright` and either supply the installed Chrome executable or install Playwright Chromium.

```powershell
python -m pip install imageio-ffmpeg playwright
python -m playwright install chromium
python -m demo.record_demo --device auto
```
