"""Fit and benchmark a compact Gaussian scene on the posed T-Rex photos."""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import pycolmap
import torch
from torch import nn


WIDTH, HEIGHT = 160, 120
ROOT = Path("data/raw/trex")
OUT = Path("results")
WEIGHTS = Path("checkpoints")


def load_scene(device):
    reconstruction = pycolmap.Reconstruction(str(ROOT / "sparse/0"))
    image_ids = sorted(reconstruction.images, key=lambda i: reconstruction.images[i].name)
    input_pixels, views, intrinsics, names = [], [], [], []
    for image_id in image_ids:
        photo = reconstruction.images[image_id]
        name = Path(photo.name).with_suffix(".png").name
        names.append(name)
        with Image.open(ROOT / "images_8" / name) as image:
            input_pixels.append(np.asarray(image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)))
        views.append(photo.cam_from_world().matrix())
        f, cx, cy, k = photo.camera.params
        sx, sy = WIDTH / photo.camera.width, HEIGHT / photo.camera.height
        intrinsics.append((f * sx, f * sy, cx * sx, cy * sy, k))
    return (
        reconstruction, image_ids, names,
        torch.tensor(np.asarray(input_pixels), dtype=torch.float32, device=device).div_(255),
        torch.tensor(np.asarray(views), dtype=torch.float32, device=device),
        torch.tensor(intrinsics, dtype=torch.float32, device=device),
    )


def initialize(reconstruction, image_ids, images, train, device, config):
    training = {image_ids[index]: index for index in train}
    candidates = []
    # Read initial colors from training photos. Use COLMAP's supplied calibrated geometry.
    for point in reconstruction.points3D.values():
        observations = [element for element in point.track.elements if element.image_id in training]
        if len(observations) >= 3 and point.error < 2.5:
            candidates.append((point, observations[0]))
    rng = np.random.default_rng(config["seed"])
    points, colors = [], []
    for index in rng.choice(len(candidates), size=min(config["scene_splats"], len(candidates)), replace=False):
        point, observation = candidates[index]
        photo = reconstruction.images[observation.image_id]
        x, y = photo.points2D[observation.point2D_idx].xy
        x = np.clip(round(x * WIDTH / photo.camera.width), 0, WIDTH - 1)
        y = np.clip(round(y * HEIGHT / photo.camera.height), 0, HEIGHT - 1)
        points.append(point.xyz)
        colors.append((training[observation.image_id], y, x))
    indexes = torch.tensor(colors, device=device).T
    return torch.tensor(np.asarray(points), dtype=torch.float32, device=device), images[tuple(indexes)]


class GaussianScene(nn.Module):
    def __init__(self, points, colors):
        super().__init__()
        self.xyz = nn.Parameter(points)
        self.log_scale = nn.Parameter(torch.full_like(points, -2.7))
        self.color_logit = nn.Parameter(torch.logit(colors.clamp(.01, .99)))
        self.opacity_logit = nn.Parameter(torch.zeros_like(points[:, 0]))

    def project(self, view, camera):
        rotation = view[:, :3]
        location = self.xyz @ rotation.T + view[:, 3]
        order = location[:, 2].argsort()
        x, y, z = location[order].unbind(1)
        depth = z.clamp_min(.10)
        fx, fy, cx, cy, distortion = camera
        u, v = x / depth, y / depth
        radial = 1 + distortion * (u.square() + v.square())
        center = torch.stack((u * radial * fx + cx, v * radial * fy + cy), dim=1)
        zero = torch.zeros_like(depth)
        jacobian = torch.stack((fx/depth, zero, -fx*u/depth, zero, fy/depth, -fy*v/depth),
                               dim=-1).reshape(-1, 2, 3)
        scales = self.log_scale[order].clamp(-6, 1).exp()
        projection = (jacobian @ rotation) * scales[:, None, :]
        covariance = projection @ projection.transpose(1, 2)
        cxx, cyy = covariance[:, 0, 0] + .25, covariance[:, 1, 1] + .25
        cxy = covariance[:, 0, 1]
        det = (cxx * cyy - cxy.square()).clamp_min(.01)
        inverse = (cyy / det, -2 * cxy / det, cxx / det)
        opacity = self.opacity_logit[order].sigmoid() * (z > .10)
        return center, inverse, opacity, self.color_logit[order].sigmoid()

    @staticmethod
    def blend(pixels, projected):
        center, (a, b, c), opacity, rgb = projected
        dx = pixels[:, :1] - center[:, 0]
        dy = pixels[:, 1:] - center[:, 1]
        exponent = (a * dx.square() + b * dx * dy + c * dy.square()).clamp_min(0)
        alpha = (opacity * (-.5 * exponent).exp()).clamp_max(.995)
        survival = torch.cumprod(1 - alpha, dim=1)
        transmittance = torch.cat((torch.ones_like(survival[:, :1]), survival[:, :-1]), dim=1)
        return (alpha * transmittance) @ rgb

    def render(self, pixels, view, camera):
        projected = self.project(view, camera)
        return torch.cat([self.blend(chunk, projected) for chunk in pixels.split(512)])


def screen_pixels(device):
    yy, xx = torch.meshgrid(torch.arange(HEIGHT, device=device), torch.arange(WIDTH, device=device), indexing="ij")
    return torch.stack((xx.flatten(), yy.flatten()), dim=1).float() + .5


def save_scene(model, destination, compressed, keep_fraction):
    arrays = {name: parameter.detach().cpu().numpy() for name, parameter in model.named_parameters()}
    if compressed:
        importance = model.opacity_logit.sigmoid() * model.log_scale.clamp(-6, 1).exp().square().mean(dim=1)
        keep = importance.topk(round(keep_fraction * len(importance))).indices.cpu().numpy()
        arrays = {name: array[keep].astype(np.float16) for name, array in arrays.items()}
        np.savez_compressed(destination, **arrays)
    else:
        np.savez(destination, **arrays)


def read_scene(path, device):
    with np.load(path) as arrays:
        tensors = {name: torch.tensor(arrays[name], dtype=torch.float32, device=device) for name in arrays.files}
    model = GaussianScene(tensors["xyz"], tensors["color_logit"].sigmoid())
    model.load_state_dict(tensors)
    return model.eval()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def benchmark(variants, views, intrinsics, images, test, pixels, device):
    rows = []
    example = []
    for variant, path in variants.items():
        scene = read_scene(path, device)
        scene.render(pixels[:512], views[test[0]], intrinsics[test[0]])
        synchronize(device)
        for index in test:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            synchronize(device)
            start = perf_counter()
            rendered = scene.render(pixels, views[index], intrinsics[index]).reshape(HEIGHT, WIDTH, 3)
            synchronize(device)
            elapsed = perf_counter() - start
            mse = (rendered - images[index]).square().mean().item()
            rows.append({"variant": variant, "view": index, "seconds": elapsed,
                         "psnr_db": -10 * np.log10(mse), "splats": len(scene.xyz), "bytes": path.stat().st_size,
                         "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0})
            if index == test[len(test) // 2]:
                example.append(rendered)
    panels = [images[test[len(test) // 2]], *example]
    board = Image.new("RGB", (WIDTH * 3, HEIGHT + 23), "#ece9e1")
    draw = ImageDraw.Draw(board)
    for i, (label, panel) in enumerate(zip(("Held-out view", "Full scene", "Compressed scene"), panels)):
        draw.text((i * WIDTH + 5, 4), label, fill="#332d29")
        board.paste(Image.fromarray((panel.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)), (i * WIDTH, 23))
    board.save(OUT / "scene_comparison.png")
    return rows


def main():
    config = json.loads(Path("configs/experiment.json").read_text())
    torch.manual_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reconstruction, image_ids, names, images, views, intrinsics = load_scene(device)
    test = list(range(0, len(names), config["scene_test_stride"]))
    train = sorted(set(range(len(names))) - set(test))
    points, colors = initialize(reconstruction, image_ids, images, train, device, config)
    model = GaussianScene(points, colors)
    optimizer = torch.optim.Adam([
        {"params": [model.xyz], "lr": .004},
        {"params": [model.log_scale, model.opacity_logit, model.color_logit], "lr": .018},
    ])
    pixels = screen_pixels(device)
    targets = images.reshape(len(images), -1, 3)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    rng = np.random.default_rng(config["seed"])
    for step in range(config["scene_steps"]):
        index = int(rng.choice(train))
        sampled = torch.randint(len(pixels), (512,), device=device)
        output = model.render(pixels[sampled], views[index], intrinsics[index])
        loss = (output - targets[index, sampled]).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 600 == 0:
            print(f"Step {step + 1} / {config['scene_steps']}  MAE {loss.item():.4f}", flush=True)
    synchronize(device)
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_reserved() / 2**20 if device.type == "cuda" else 0
    OUT.mkdir(exist_ok=True)
    WEIGHTS.mkdir(exist_ok=True)
    variants = {name: WEIGHTS / f"scene_{name}.npz" for name in ("full", "compressed")}
    for variant, path in variants.items():
        save_scene(model, path, variant == "compressed", config["scene_keep_fraction"])
    del optimizer, model
    rows = benchmark(variants, views, intrinsics, images, test, pixels, device)
    with (OUT / "scene_cases.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {"device": str(device), "torch": torch.__version__, "train_views": len(train),
                "test_views": len(test), "steps": config["scene_steps"], "seed": config["seed"], "seconds": elapsed,
                "peak_reserved_mib": peak, "width": WIDTH, "height": HEIGHT}
    summary = {}
    for variant in variants:
        subset = [row for row in rows if row["variant"] == variant]
        summary[variant] = {key: float(np.mean([row[key] for row in subset]))
                            for key in ("psnr_db", "seconds", "splats", "bytes")}
        summary[variant]["fps"] = 1 / summary[variant]["seconds"]
        summary[variant]["peak_allocated_mib"] = max(row["peak_allocated_mib"] for row in subset)
    (OUT / "scene.json").write_text(json.dumps({"run": metadata, "summary": summary}, indent=2) + "\n")
    with Path("data/views.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("index", "file", "split", "world_to_camera", "fx_fy_cx_cy_radial"))
        for index, name in enumerate(names):
            writer.writerow((index, name, "test" if index in test else "train",
                             json.dumps(views[index].tolist()), json.dumps(intrinsics[index].tolist())))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
