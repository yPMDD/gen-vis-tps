"""Evaluate synthetic augmentation and TSTR on the official real splits."""

import argparse
import csv
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, precision_recall_fscore_support)
import torch
from torch import nn
from torch.nn import functional as F

from src.dataset import load_split


NAMES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
ARMS = ("real_only", "real_resampled", "real_plus_cvae", "real_plus_gan", "tstr_cvae", "tstr_gan")


class Classifier(nn.Module):
    def __init__(self, classes):
        super().__init__()
        blocks = []
        for incoming, outgoing in zip((3, 24, 48, 72), (24, 48, 72, 96), strict=True):
            blocks.extend((nn.Conv2d(incoming, outgoing, 3, stride=2, padding=1, bias=False),
                           nn.BatchNorm2d(outgoing), nn.SiLU()))
        self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(96, classes))

    def forward(self, pictures):
        return self.head(self.features(pictures.permute(0, 3, 1, 2).float().div(127.5).sub(1)))


def as_tensors(split, device):
    images, labels = split
    return torch.as_tensor(images, dtype=torch.uint8, device=device), torch.as_tensor(labels, dtype=torch.long, device=device)


def combine(left, right):
    return tuple(torch.cat((a, b)) for a, b in zip(left, right, strict=True))


def choose_arms(real, synthetic, rare_class, additions, seed, device):
    source_rng = torch.Generator(device=device).manual_seed(seed)
    rare_indices = torch.where(real[1] == rare_class)[0]
    chosen = rare_indices[torch.randint(len(rare_indices), (additions,), generator=source_rng, device=device)]
    yield "real_only", real
    yield "real_resampled", combine(real, (real[0][chosen], real[1][chosen]))
    for family in ("cvae", "gan"):
        synthetic_data = synthetic[family]
        pool = torch.where(synthetic_data[1] == rare_class)[0]
        if len(pool) < additions:
            raise ValueError(f"{family} supplies only {len(pool)} rare-class samples for {additions} additions")
        chosen = pool[torch.randperm(len(pool), generator=source_rng, device=device)[:additions]]
        yield f"real_plus_{family}", combine(real, (synthetic_data[0][chosen], synthetic_data[1][chosen]))
    for family in ("cvae", "gan"):
        yield f"tstr_{family}", synthetic[family]


def batches(count, batch_size, rng, device):
    carry = torch.empty(0, dtype=torch.long, device=device)
    while True:
        indices = torch.cat((carry, torch.randperm(count, generator=rng, device=device)))
        boundary = len(indices) // batch_size * batch_size
        if boundary:
            yield from indices[:boundary].split(batch_size)
        carry = indices[boundary:]


def augment(images, rng, device):
    count = images.shape[0]
    horizontal = torch.rand((count, 1, 1, 1), generator=rng, device=device) < 0.5
    vertical = torch.rand((count, 1, 1, 1), generator=rng, device=device) < 0.5
    images = torch.where(horizontal, images.flip(2), images)
    return torch.where(vertical, images.flip(1), images)


@torch.inference_mode()
def predict(model, images, batch_size):
    model.eval()
    return torch.cat([model(chunk).softmax(1).cpu() for chunk in images.split(batch_size)]).numpy()


def score(labels, probabilities, rare_class):
    predictions = probabilities.argmax(1)
    rare = labels == rare_class
    precision, recall, f1, _ = precision_recall_fscore_support(
        rare, predictions == rare_class, average="binary", zero_division=0)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=list(range(len(NAMES))), average="macro", zero_division=0)),
        "rare_precision": float(precision),
        "rare_recall": float(recall),
        "rare_f1": float(f1),
        "rare_pr_auc_ap": float(average_precision_score(rare, probabilities[:, rare_class])),
    }


def train_one(data, validation, config, seed, steps, rare_class, device):
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    batch_size = config["batch_size"]
    batches_to_run = batches(len(data[1]), batch_size, rng, device)
    model = Classifier(len(NAMES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0.001)
    mixed_precision = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision)
    validation_labels = validation[1].cpu().numpy()
    best = None
    history = []
    if mixed_precision:
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total = torch.zeros((), device=device)
        seen = 0
        for _ in range(steps):
            indices = next(batches_to_run)
            inputs = augment(data[0][indices], rng, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=mixed_precision):
                loss = F.cross_entropy(model(inputs), data[1][indices])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach() * len(indices)
            seen += len(indices)
        validation_scores = score(validation_labels, predict(model, validation[0], batch_size), rare_class)
        record = {"epoch": epoch, "train_loss": float(total / seen), "examples_seen": seen, **validation_scores}
        history.append(record)
        key = validation_scores["macro_f1"], validation_scores["rare_pr_auc_ap"]
        if best is None or key > best[0]:
            best = key, epoch, {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best[2])
    peak = torch.cuda.max_memory_reserved(device) / 2**20 if mixed_precision else None
    return model, best[1], history, round(time.perf_counter() - start, 3), peak


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_precision_recall(output, curves, prior, rare_name):
    figure, axis = plt.subplots(figsize=(8, 4.7), layout="constrained")
    axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
             title=f"Rare class {rare_name} · real DermaMNIST test split")
    for (arm, seed), (labels, probabilities) in curves.items():
        if seed != min(s for _, s in curves):
            continue
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        axis.step(recall, precision, where="post", label=arm.replace("_", " "), linewidth=1.4)
    axis.axhline(prior, linestyle=":", color="#3a3a3a", label=f"Test prevalence {prior:.1%}")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def run(config, device):
    real = as_tensors(load_split("train", config["real_data"]), device)
    validation = as_tensors(load_split("validation", config["real_data"]), device)
    test = as_tensors(load_split("test", config["real_data"]), device)
    test_labels = test[1].cpu().numpy()
    train_counts = torch.bincount(real[1], minlength=len(NAMES)).cpu().tolist()
    rare_class = int(np.argmin(train_counts))
    if min(train_counts) == 0:
        raise ValueError("Every benchmark class must be represented in real training data")
    with np.load(config["synthetic_data"], allow_pickle=False) as generated:
        synthetic = {family: as_tensors((generated[f"{family}_images"], generated[f"{family}_labels"].reshape(-1)), device)
                     for family in ("cvae", "gan")}
    steps = math.ceil(len(real[1]) / config["batch_size"])
    metrics, predictions = [], []
    curves, histories, checkpoints = {}, {}, {}
    for seed in config["seeds"]:
        for arm, training in choose_arms(real, synthetic, rare_class, config["rare_additions"], seed, device):
            model, epoch, history, seconds, peak = train_one(training, validation, config, seed, steps, rare_class, device)
            probabilities = predict(model, test[0], config["batch_size"])
            counts = torch.bincount(training[1], minlength=len(NAMES)).cpu().tolist()
            row = {"arm": arm, "seed": seed, "selected_epoch": epoch, "training_count": len(training[1]),
                   "training_rare_count": counts[rare_class], "test_count": len(test_labels),
                   "test_rare_count": int((test_labels == rare_class).sum()), "seconds": seconds,
                   "peak_reserved_vram_mib": peak, **score(test_labels, probabilities, rare_class)}
            metrics.append(row)
            histories[f"{arm}:{seed}"] = history
            checkpoints[f"{arm}:{seed}"] = {name: value.detach().cpu() for name, value in model.state_dict().items()}
            curves[arm, seed] = test_labels == rare_class, probabilities[:, rare_class]
            for index, (label, values) in enumerate(zip(test_labels, probabilities, strict=True)):
                predictions.append({"arm": arm, "seed": seed, "test_index": index, "label": int(label),
                                    "predicted": int(values.argmax()),
                                    **{f"p_{name}": float(value) for name, value in zip(NAMES, values, strict=True)}})
            print(json.dumps(row), flush=True)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "classifier_metrics.csv", metrics)
    write_csv(output / "classifier_predictions.csv", predictions)
    averages = []
    fields = ("accuracy", "macro_f1", "rare_precision", "rare_recall", "rare_f1", "rare_pr_auc_ap")
    for arm in ARMS:
        arm_metrics = [row for row in metrics if row["arm"] == arm]
        averages.append({"arm": arm, "runs": len(arm_metrics),
                         **{key: float(np.mean([row[key] for row in arm_metrics])) for key in fields}})
    write_csv(output / "classifier_summary.csv", averages)
    metadata = {"config": config, "class_names": NAMES, "rare_class": rare_class, "rare_name": NAMES[rare_class],
                "train_class_counts": train_counts,
                "validation_class_counts": torch.bincount(validation[1], minlength=len(NAMES)).cpu().tolist(),
                "test_class_counts": np.bincount(test_labels, minlength=len(NAMES)).tolist(),
                "steps_per_epoch": steps, "selection_metric": "validation macro F1, then rare-class AP for ties",
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                "torch": torch.__version__, "history": histories}
    (output / "classifier_run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    checkpoint = Path(config["checkpoint"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoints, checkpoint)
    plot_precision_recall(output / "rare_class_pr.png", curves, float((test_labels == rare_class).mean()), NAMES[rare_class])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/classifier.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    run(json.loads(Path(args.config).read_text(encoding="utf-8")), device)
