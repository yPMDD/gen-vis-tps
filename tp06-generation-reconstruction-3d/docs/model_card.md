# TP6 model card

The point-cloud model is a class-conditioned VAE with a pooled point encoder and a fully connected decoder. A 32-dimensional latent and class label produce 1,024 points. The objective combines squared symmetric Chamfer distance and a KL penalty. Results cover two categories and 32 draws per category. The Chamfer and coverage measures describe geometric proximity within this sample size. A point cloud can contain gaps or merged supports.

The reconstruction uses fixed-count Gaussian primitives with learned position, world-axis scales, opacity and view-independent RGB, pinhole projection with radial center correction, and front-to-back alpha compositing. It uses a compact PyTorch implementation at 160 × 120. Compression retains the highest-weighted 65% of splats and stores FP16 parameters in a compressed archive. Rendering converts the loaded values to FP32. Latency and memory describe this renderer on the measured machine. The scene has limited forward-facing coverage and uses supplied calibration.

The T-Rex outputs depict the benchmark scene and should be credited to the LLFF dataset. Transformed renderings carry attribution in the viewer and data card. [Data provenance](../data/dataset_card.md) · [Gaussian Splatting paper](https://arxiv.org/abs/2308.04079)
