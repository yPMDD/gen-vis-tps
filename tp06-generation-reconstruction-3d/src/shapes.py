"""Train a conditional point-cloud VAE and evaluate its held-out samples."""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class PointVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU())
        self.stats = nn.Linear(130, 64)
        self.decoder = nn.Sequential(nn.Linear(34, 256), nn.ReLU(), nn.Linear(256, 512),
                                     nn.ReLU(), nn.Linear(512, 3072), nn.Tanh())

    def decode(self, latent, labels):
        return self.decoder(torch.cat((latent, F.one_hot(labels, 2)), dim=1)).reshape(-1, 1024, 3)

    def forward(self, points, labels):
        features = self.encoder(points).amax(dim=1)
        mean, logvar = self.stats(torch.cat((features, F.one_hot(labels, 2)), dim=1)).chunk(2, dim=1)
        latent = mean + torch.randn_like(mean) * (logvar / 2).exp()
        kl = (mean.square() + logvar.exp() - 1 - logvar).mean() / 2
        return self.decode(latent, labels), kl


def chamfer(first, second):
    distances = torch.cdist(first, second).square()
    return distances.amin(dim=-1).mean(dim=-1) + distances.amin(dim=-2).mean(dim=-1)


def main():
    config = json.loads(Path("configs/experiment.json").read_text())
    torch.manual_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.from_numpy(np.load("data/raw/clouds.npy")).to(device)
    with open("data/shapes.csv", newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    labels = torch.tensor([int(row["label"]) for row in records], device=device)
    indexes = torch.tensor([i for i, r in enumerate(records) if r["split"] == "train"], device=device)
    model = PointVAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    start = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(config["shape_epochs"]):
        for batch in indexes[torch.randperm(len(indexes), device=device)].split(16):
            output, kl = model(data[batch], labels[batch])
            loss = chamfer(output, data[batch]).mean() + 0.001 * kl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 6 == 0:
            print(f"Epoch {epoch + 1} / {config['shape_epochs']}  loss {loss.item():.5f}", flush=True)

    peak = torch.cuda.max_memory_reserved() / 2**20 if device.type == "cuda" else 0
    seconds = perf_counter() - start
    result = Path("results")
    result.mkdir(exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/point_vae.pt")
    scores = {}
    samples = {}
    with torch.inference_mode():
        for label, category in enumerate(("chair", "table")):
            heldout = data[[i for i, r in enumerate(records) if r["split"] == "test" and int(r["label"]) == label]]
            generated = model.decode(torch.randn(32, 32, device=device),
                                     torch.full((32,), label, device=device))
            # Compare every generated shape against the exact same held-out set.
            pairwise = torch.stack([
                torch.cat([chamfer(cloud.expand(len(chunk), -1, -1), chunk)
                           for chunk in heldout.split(8)])
                for cloud in generated
            ])
            diversity = chamfer(generated, generated.roll(1, dims=0)).mean().item()
            scores[category] = {
                "nearest_heldout_chamfer": pairwise.amin(dim=1).mean().item(),
                "heldout_coverage": pairwise.argmin(dim=1).unique().numel() / len(heldout),
                "generated_pair_chamfer": diversity,
            }
            samples[category] = generated.cpu().numpy()
    np.savez_compressed(result / "generated_shapes.npz", **samples)
    (result / "shapes.json").write_text(json.dumps({
        "categories": scores, "seconds": seconds, "peak_reserved_mib": peak,
        "device": str(device), "torch": torch.__version__,
        "epochs": config["shape_epochs"], "seed": config["seed"], "samples_per_category": 32,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
