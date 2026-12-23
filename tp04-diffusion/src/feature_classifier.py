"""Fit an independent four-class feature extractor on real images only."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from src.dataset import CLASS_NAMES, load_split


class Features(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.SiLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.SiLU(),
        )
        self.head = nn.Linear(64, len(CLASS_NAMES))

    def forward(self, images):
        embedding = self.encoder(images)
        return self.head(embedding), embedding


@torch.inference_mode()
def features(model, images, device, batch_size=128):
    outputs = [tuple(result.cpu() for result in model(batch.to(device)))
               for batch in images.split(batch_size)]
    logits, embeddings = zip(*outputs, strict=True)
    return torch.cat(logits), torch.cat(embeddings)


def run(root, checkpoint, output, device, epochs=5, seed=923):
    start = perf_counter()
    torch.manual_seed(seed)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    train, labels = load_split("train", root)
    train, labels = train.to(device), labels.to(device)
    val, val_labels = load_split("validation", root)
    model = Features().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = (-1., None)
    history = []
    rng = torch.Generator(device=device).manual_seed(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for subset in torch.randperm(len(train), generator=rng, device=device).split(128):
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(train[subset])
            loss = F.cross_entropy(logits, labels[subset])
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(subset)
        model.eval()
        logits, _ = features(model, val, device)
        accuracy = float((logits.argmax(1) == val_labels).float().mean())
        loss = float(total / len(train))
        history.append({"epoch": epoch, "loss": loss, "validation_accuracy": accuracy})
        print(history[-1], flush=True)
        if accuracy > best[0]:
            best = accuracy, {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best[1])
    model.eval()
    test, test_labels = load_split("test", root)
    logits, _ = features(model, test, device)
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best[1], checkpoint)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"device": str(device), "train_samples": len(train), "validation_samples": len(val),
                "test_samples": len(test), "history": history, "validation_accuracy": best[0],
                "test_accuracy": float((logits.argmax(1) == test_labels).float().mean()),
                "seconds": round(perf_counter() - start, 2), "seed": seed}
    output.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--checkpoint", default="checkpoints/feature_classifier.pt")
    parser.add_argument("--output", default="results/feature_classifier.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run(args.root, args.checkpoint, args.output, torch.device(args.device))
