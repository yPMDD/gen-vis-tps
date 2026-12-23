# Visual generative AI execution plan

Approved for local execution. Verify and push each TP to [gen-vis-tps](https://github.com/yPMDD/gen-vis-tps) before moving to the next.

## Scope and order

The locally supplied `Projet_etudiant_IA_generative_visuelle.pdf` contains seven projects. Pages 2–3 define the shared submission requirements and pages 4–10 define TP1 through TP7. The order below follows the PDF. Complete the work and acceptance checks for each TP before starting the next. Each TP has its own folder and submission bundle in this repository.

| Order | TP | Folder after approval | Brief |
| --- | --- | --- | --- |
| 1 | Heritage inpainting | `tp01-heritage-inpainting/` | p. 4 |
| 2 | Controlled synthetic medical images | `tp02-synthetic-medical/` | p. 5 |
| 3 | Low-cost super-resolution | `tp03-super-resolution/` | p. 6 |
| 4 | Faster diffusion sampling | `tp04-diffusion/` | p. 7 |
| 5 | Text-to-image LoRA | `tp05-text-to-image-lora/` | p. 8 |
| 6 | 3D generation and reconstruction | `tp06-generation-reconstruction-3d/` | p. 9 |
| 7 | Lightweight vision-language models | `tp07-lightweight-vlm/` | p. 10 |

The `genVis` folder has one PDF and no ZIP. The PDF contains no embedded files. The nearby `../spark/tps.zip` lists seven Spark assignments in a separate project. The approved scope covers the seven visual generative AI projects.

## Local setup and delivery checks

1. Use a pinned Python environment per TP. The Windows machine has Python 3.11, an RTX 2060 SUPER with 8 GiB of VRAM, and about 50 GiB of free disk space at inventory. PyTorch was absent from the inspected Python environment. Verify a compatible local PyTorch build with a CUDA smoke run. Use Windows for supported stacks and check local WSL availability if TP6 or TP7 needs a Linux build.
2. Use CPU for preparation and lightweight baselines. Run one GPU job at a time. Measure peak VRAM during a short representative run before launching each experiment, including the heaviest inference setting. Reduce resolution, batch size, tile size, or model size where needed and track changes in the run configuration. Log seed, split, versions, hardware, elapsed time, and metrics. Keep enough disk free to complete each active run, and reuse download caches where licenses and split policies permit.
3. Train, evaluate, and demo locally. The brief also requires a model that works on Colab or Kaggle with at most 12 GB VRAM. Each TP will include a notebook with portable paths, installation steps, and a quick inference cell, validated locally against the 8 GiB card with a recorded peak. Record Colab or Kaggle execution as unverified unless a separate hosted check is approved and run.
4. Keep one organized GitHub repository with seven self-contained TP folders. Track task ownership and weekly progress through issues and precise commits. Follow the brief's weekly GitHub update cadence once publication is authorized. Keep heavy data and model weights out of Git. Document download instructions, provenance, licenses, and checkpoint retrieval or reproduction for each project.
5. After confirmation, assign owners and reviewers for data and baselines, models and experiments, and evaluation and submission. One owner coordinates each TP's folder and an independent reviewer signs off against the PDF. Run a small pilot before committing to a full experiment schedule.

### Required in every TP folder

| Location | Deliverable and check |
| --- | --- |
| `README.md` | Goal, installation, local run commands, dataset and checkpoint access, hardware use, and main measured results. Follow the commands from a clean environment or checkout. |
| `notebooks/` | Numbered notebooks for data, baseline, model, evaluation, and demo. Smoke-run the notebook workflow locally. |
| `src/`, `configs/` | Reusable code and versioned experiment configurations. Reproduce a small run and regenerate result tables from logged outputs. |
| `data/` | Download or preparation script, dataset card, provenance and license information, and split manifest. Verify split integrity and obtain the assets from documented sources. |
| `results/` | Machine-readable metrics, tables, plots, visual examples, failure cases, and run metadata. Confirm results cover the methods and comparisons required by the brief. |
| `demo/` | Local interactive app and short demo video. Open the app, exercise the advertised controls, and verify the saved video plays. |
| `report/` | Final 6–8 page report and material for a 10-minute defense. Check page count, figures, and references, then time the walkthrough. |
| `docs/` | License and attribution records, model card, ethics and limitations, and a completed deliverable checklist. Trace claims in the report and demo to the underlying results. |

## TP1 · Restore heritage images with inpainting

- **Start from the current pilot.** Rehome the existing notebooks, scripts, configuration, licensed manifest, and Telea results under TP1. Reproduce the 24-source pilot and 36 held-out test cases. The [dataset audit](tp01-heritage-inpainting/docs/dataset_audit.md) records a previous unsuccessful Kaggle access check. Recheck access and reuse terms during execution. Expand the verified Wikimedia collection if needed and document source and patch counts separately. Aim for the brief's 1,000–1,500 usable images where feasible.
- **Prepare the final benchmark.** Begin at 128 × 128. Keep sites, sources and near-duplicates together when approaching 70/15/15 train, validation and test. Generate square, irregular and centered masks at approximately 10%, 20% and 40%. Freeze the final split and matching seeded mask cases before the full comparison. Record author, source URL and license in the manifest.
- **Run all three methods.** Rerun Telea on the final set. Train a compact inpainting GAN and a VQ-VAE with conditional PixelCNN completion of missing latent codes. Restore original visible pixels in outputs and sample multiple completions for the same hole.
- **Check TP1 deliverables.** Provide comparable masked PSNR, SSIM and MAE by method, mask type and coverage, plus timing and visual panels with successes and failures. Explain the effect of hole size. The demo accepts an uploaded image and drawn mask and displays four candidates. Check the visible region is preserved and the evaluated cases match across all methods.

## TP2 · Generate controlled synthetic medical images

- **Use one modality.** Proposed choice is DermaMNIST dermoscopy, beginning at 64 × 64 from MedMNIST+. Keep the official train, validation and test splits. Record class frequencies and select the rare class using training data. Aim for the brief's 5,000–10,000-image pilot range where the official train split permits it.
- **Train and compare.** Run a label-conditioned CVAE and GAN. Train the same classifier family under real-only, size-matched real resampling, real plus CVAE, real plus GAN, and synthetic-only TSTR settings. Keep validation and test real. Use matched seeds and augmentation budgets and report rare-class precision, recall, F1 and PR-AUC alongside macro results.
- **Check TP2 deliverables.** Audit exact duplicates and nearest training neighbors for generated samples, with visual examples and documented similarity limits. Produce class-conditioned sample grids, classifier comparison tables and a copy audit. The demo lets users choose a class and clearly marks each image as synthetic. Accept the measured outcome even if augmentation brings no improvement.

## TP3 · Compare super-resolution methods

- **Create matched low- and high-resolution pairs.** Select 200–400 DIV2K training images and 50 validation images, sample 128 × 128 or 192 × 192 high-resolution patches on demand, and downsample bicubically at ×2 and ×4. Use Set5 and Set14 as held-out tests.
- **Run four methods.** Compare bicubic, a small supervised CNN, a compact GAN, and a lightweight conditional diffusion model at both scales. Use fixed alignment, color and crop conventions, and document which portions of each output enter the metrics. Profile inference with the same input sizes and timing protocol. Log peak VRAM and any tiling settings.
- **Check TP3 deliverables.** Report PSNR, SSIM, LPIPS, latency and memory by dataset and scale. Build a catalog of invented or altered details with low-resolution input, ground truth and zoomed outputs. The interactive demo allows image upload, scale and method selection, and zoomed comparison.

## TP4 · Train a compact diffusion model and accelerate sampling

- **Train a class-conditioned U-Net.** Start with 10,000–20,000 Fashion-MNIST training images, 3–5 classes and native 28 × 28 resolution. Keep held-out images for evaluation. Expand Fashion-MNIST training after the runtime check. Treat CIFAR-10 as the brief's optional extension.
- **Compare sampling methods.** Train a DDPM noise predictor. Reuse the same checkpoint for DDPM and DDIM inference. Run matched class conditions and initial noise at several step counts, and measure the effect of guidance separately so sampler and guidance comparisons stay interpretable.
- **Check TP4 deliverables.** Produce sample grids and a speed, quality and diversity comparison with latency, peak memory, class consistency, and feature-based fidelity and coverage. State which tested step counts offer a useful trade-off. The demo accepts class and step count and displays a sample and its generation time.

## TP5 · Adapt a text-to-image model with LoRA

- **Curate one domain.** Proposed choice is Moroccan carved wooden doors. Collect 20–50 authorized images, caption each with concrete content, store attribution, remove watermarks and near-duplicates, standardize to 512 × 512, and reserve 5–10 images for generalization checks. Verify the base model's terms during setup.
- **Run a controlled sweep.** Start with a LoRA on a compact 512-pixel text-to-image base. Test at least two ranks and two training-step counts, reusing intermediate checkpoints where practical. Keep training data, prompts, inference settings and seeds fixed for base-versus-adapter comparisons. Use mixed precision, gradient checkpointing and batch size one as appropriate to the measured memory budget.
- **Check TP5 deliverables.** Include the licensed image and caption manifest, sweep configs, adapter retrieval or training instructions, before/after grids, and results for prompt adherence, training time, peak VRAM and overfitting. Test novel prompts and inspect nearest training examples. The demo exposes a prompt field and adapter strength and displays paired base and adapted generations.

## TP6 · Generate 3D shapes and reconstruct a photographed scene

- **Generate shapes.** Use ModelNet10 or a small ShapeNetCore subset with 2–4 categories and 500–2,000 objects. Begin with 1,024 points per object and a compact point-cloud generative model. Sample shapes, export them in a viewable format, and evaluate plausibility, diversity and agreement with held-out shapes.
- **Source and reconstruct.** The workspace has no smartphone capture, so use 50–100 overlapping views of one static subject from a documented public single scene, such as the brief's single-sequence CO3Dv2 example. Record the source and the substitution in the report. Validate the end-to-end camera pose and Gaussian Splatting stack on a small local subset. Hold out views before fitting Gaussians, estimate poses or use documented supplied poses, and train an uncompressed scene.
- **Check TP6 deliverables.** Prune or reduce precision and compare to the original at fixed camera poses and rendering settings. Report size on disk, splat count, FPS or latency, peak memory and held-out rendering quality. Include generated point clouds, scene outputs or retrieval steps, pose and split manifests, rendering comparisons, and an interactive local viewer with a recorded flythrough.

## TP7 · Compare lightweight vision-language models

- **Choose Option A from the brief.** Evaluate automatic captions with LoRA-ready formatting. Start with a fixed 500-image Flickr8k evaluation subset and its reference captions, increasing within the recommended 500–2,000 range if runtime permits. If it is unavailable under usable terms, use the brief's Wikimedia alternative with manually verified references.
- **Benchmark two eligible models.** Select two small inference checkpoints that can both load at normal, 8-bit and 4-bit precision on the local stack. Prove all six model and precision combinations on a small sample before fixing the pair. Run the same images, prompt, decoding policy and timing protocol across all six configurations.
- **Check TP7 deliverables.** Save per-image captions and LoRA-ready JSONL with provenance. Report caption metrics against references, human spot checks of object and attribute errors, and latency and peak VRAM for all six settings. The demo accepts an uploaded image, model, and quantization choice. Verify that the caption export can be read by the documented training-data loader and retain a small independent caption review set.

## Handoff between TPs

At each TP handoff, record the completed checklist, measured hardware use, remaining limitations, and artifact paths. Push the checked TP folder as a separate commit, then verify that the commit is present on the remote before starting the next project. The approved choices are one repository with one folder per TP, DermaMNIST for TP2, Moroccan carved wooden doors for TP5, and captioning Option A for TP7.
