"""Train the inpainting GAN, VQ-VAE and conditional PixelCNN."""

import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler, TensorDataset

from src.experiment import Zellige, arguments, choose_device, models, read_config, rgb_tensor
from src.models import PatchDiscriminator
from src.pixelcnn import latent_hole_mask


class TrainingMasks(Sampler):
    def __init__(self, crops, conditions, per_crop, rng):
        self.crops = crops
        self.conditions = conditions
        self.per_crop = min(per_crop, conditions)
        self.rng = rng

    def __len__(self):
        return self.crops * self.per_crop

    def __iter__(self):
        orders = torch.rand((self.crops, self.conditions), generator=self.rng).argsort(dim=1)
        indices = (torch.arange(self.crops)[:, None] * self.conditions + orders[:, :self.per_crop]).flatten()
        return iter(indices[torch.randperm(len(self), generator=self.rng)].tolist())


def train_gan(generator, discriminator, batches, config, device):
    rate = config["learning_rate"]
    optimize_g = torch.optim.Adam(generator.parameters(), lr=rate, betas=(0.5, 0.999))
    optimize_d = torch.optim.Adam(discriminator.parameters(), lr=rate / 2, betas=(0.5, 0.999))
    mixed = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    for epoch in range(config["gan_epochs"]):
        total = 0.0
        for clean, hole in batches:
            clean, hole = clean.to(device), hole.to(device)
            damaged = clean.masked_fill(hole, 0)
            optimize_d.zero_grad(set_to_none=True)
            optimize_g.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=mixed):
                fake = generator(damaged, hole.float())
                real_score = discriminator(clean, damaged, hole.float())
                fake_score = discriminator(fake.detach(), damaged, hole.float())
                loss_d = F.softplus(-real_score).mean() + F.softplus(fake_score).mean()
            scaler.scale(loss_d).backward()
            scaler.step(optimize_d)
            discriminator.requires_grad_(False)
            with torch.autocast(device.type, enabled=mixed):
                score = discriminator(fake, damaged, hole.float())
                l1 = (fake - clean).abs().sum() / (3 * hole.sum())
                loss_g = 30 * l1 + F.softplus(-score).mean()
            scaler.scale(loss_g).backward()
            scaler.step(optimize_g)
            scaler.update()
            discriminator.requires_grad_(True)
            total += loss_g.item()
        yield {"stage": "gan", "epoch": epoch + 1, "loss": total / len(batches)}


def train_vq(vq, batches, config, device):
    optimizer = torch.optim.Adam(vq.parameters(), lr=config["learning_rate"])
    for epoch in range(config["vq_epochs"]):
        total = 0.0
        seen = torch.zeros(config["codes"], dtype=torch.bool, device=device)
        for (clean,) in batches:
            clean = clean.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstructed, quantization, indices = vq(clean)
            loss = F.l1_loss(reconstructed, clean) + quantization
            loss.backward()
            optimizer.step()
            total += loss.item()
            seen[indices.unique()] = True
        yield {"stage": "vqvae", "epoch": epoch + 1, "loss": total / len(batches), "active_codes": int(seen.sum())}


def train_prior(vq, prior, batches, config, device):
    optimizer = torch.optim.Adam(prior.parameters(), lr=config["learning_rate"])
    vq.eval()
    for epoch in range(config["prior_epochs"]):
        total = 0.0
        for clean, hole in batches:
            clean, hole = clean.to(device), hole.to(device)
            damaged = clean.masked_fill(hole, 0)
            with torch.no_grad():
                targets = vq.encode_indices(clean)
                known = vq.encode_indices(damaged)
                latent_hole = latent_hole_mask(hole, targets.shape[-2:])
                teacher = torch.where(latent_hole, targets, known)
            optimizer.zero_grad(set_to_none=True)
            logits = prior(teacher, damaged, hole.float()).permute(0, 2, 3, 1)
            loss = F.cross_entropy(logits[latent_hole], targets[latent_hole])
            loss.backward()
            optimizer.step()
            total += loss.item()
        yield {"stage": "pixelcnn", "epoch": epoch + 1, "loss": total / len(batches)}


def run(config, device):
    start = perf_counter()
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    training = Zellige(config, "train")
    # Decode every source crop once. Each training condition retains its fixed mask.
    crops = torch.stack([rgb_tensor(training.crop(row)) for row in training.rows])
    masks = torch.stack([torch.from_numpy(training.case(index)[-1]) for index in range(len(training))])
    rng = torch.Generator().manual_seed(config["seed"])

    def collate(indices):
        indices = torch.tensor(indices)
        return crops[indices // len(training.conditions)], masks[indices, None]

    sampler = TrainingMasks(len(crops), len(training.conditions),
                            config.get("training_masks_per_crop", len(training.conditions)), rng)
    batches = DataLoader(range(len(training)), batch_size=config["batch_size"], sampler=sampler, collate_fn=collate)
    clean_batches = DataLoader(TensorDataset(crops), batch_size=config["batch_size"], shuffle=True, generator=rng)
    generator, vq, prior = (model.to(device) for model in models(config))
    discriminator = PatchDiscriminator(base_channels=config["gan_channels"]).to(device)
    initial = torch.randperm(len(crops), generator=rng)[:32]
    vq.initialize_codebook(crops[initial].to(device))
    history = []
    for stage in (train_gan(generator, discriminator, batches, config, device),
                  train_vq(vq, clean_batches, config, device), train_prior(vq, prior, batches, config, device)):
        for row in stage:
            if not torch.isfinite(torch.tensor(row["loss"])):
                raise RuntimeError(f"Non-finite training loss: {row}")
            print(row, flush=True)
            history.append(row)
    checkpoint = Path(config["checkpoint"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temp = checkpoint.with_suffix(".tmp")
    torch.save({"gan": generator.state_dict(), "vq": vq.state_dict(), "prior": prior.state_dict()}, temp)
    temp.replace(checkpoint)
    details = {
        "config": config,
        "train_crops": len(training.rows),
        "train_cases_per_mask_epoch": len(sampler),
        "history": history,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2) if device.type == "cuda" else None,
        "peak_reserved_vram_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 2) if device.type == "cuda" else None,
        "seconds": round(perf_counter() - start, 2),
    }
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "training.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(read_config(args.config), choose_device(args.device))
