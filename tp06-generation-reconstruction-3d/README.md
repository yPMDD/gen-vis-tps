# TP6 · Generating objects and reconstructing a photographed scene

Train a conditional point-cloud VAE on ModelNet10 chairs and tables. Fit a separate 3D Gaussian scene to 48 calibrated T-Rex photographs and evaluate the full and compressed models on seven held-out views.

## Reproduce locally

Use Python 3.11. Install CUDA PyTorch on an NVIDIA workstation, or use the PyTorch build in a hosted GPU notebook. Run the commands from this TP folder.

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m data.prepare
python -m src.shapes
python -m src.scene
python -m demo.build
python report/build.py
python -m http.server 7860 --bind 127.0.0.1 --directory demo
```

Open [the local viewer](http://127.0.0.1:7860) to rotate generated samples and inspect the reconstructed camera path. The approximately 810 MB of archive inputs and the learned checkpoint files are kept local. The preparation and training commands regenerate them. See the [data card](data/dataset_card.md) for sources and split design.

- [Shape metrics](results/shapes.json), [generated point clouds](results/generated_shapes.npz), and [sample gallery](results/shape_gallery.png)
- [Reconstruction comparison](results/scene_comparison.png), [compression and runtime metrics](results/scene.json), and [flythrough](demo/flythrough.mp4)
- [Final report](report/rapport_tp06.pdf) and [10-minute defense](report/soutenance_tp06.md)
