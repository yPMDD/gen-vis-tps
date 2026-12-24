"""Export generated shapes and render a video along the calibrated camera path."""

import csv
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw
import torch

from src.scene import HEIGHT, WIDTH, read_scene, screen_pixels


@torch.inference_mode()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    points = screen_pixels(device)
    model = read_scene("checkpoints/scene_compressed.npz", device)
    with Path("data/views.csv").open(newline="", encoding="utf-8") as file:
        cameras = list(csv.DictReader(file))
    shapes = np.load("results/generated_shapes.npz")
    library = {key: value[:8].round(5).tolist() for key, value in shapes.items()}
    Path("demo/shapes.json").write_text(json.dumps(library, separators=(",", ":")), encoding="utf-8")
    gallery = Image.new("RGB", (640, 320), "#141e2a")
    draw = ImageDraw.Draw(gallery)
    colors = ("#80c8ad", "#ffd28b")
    for row, (category, samples) in enumerate(shapes.items()):
        draw.text((14, row * 160 + 10), category.title(), fill=colors[row])
        for col, cloud in enumerate(samples[:4]):
            xx = (cloud[:, 0] - .6 * cloud[:, 1]) * 57 + col * 160 + 80
            yy = (-cloud[:, 2] + .35 * cloud[:, 1]) * 57 + row * 160 + 90
            draw.point(list(zip(xx, yy)), fill=colors[row])
    gallery.save("results/shape_gallery.png")

    writer = imageio_ffmpeg.write_frames("demo/flythrough.mp4", (640, 480), fps=5, codec="libx264",
                                       pix_fmt_out="yuv420p", output_params=["-movflags", "+faststart"])
    writer.send(None)
    try:
        for row in cameras:
            pose = torch.tensor(json.loads(row["world_to_camera"]), device=device)
            camera = torch.tensor(json.loads(row["fx_fy_cx_cy_radial"]), device=device)
            frame = model.render(points, pose, camera).reshape(HEIGHT, WIDTH, 3)
            rgb = (frame.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            image = Image.fromarray(rgb).resize((640, 480), Image.Resampling.BICUBIC)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 444, 640, 480), fill="#141e2a")
            draw.text((12, 454), f"LLFF T-Rex | compressed Gaussian scene | view {int(row['index']) + 1}/55",
                      fill="#f4f0e8")
            writer.send(image.tobytes())
    finally:
        writer.close()
    assert imageio_ffmpeg.count_frames_and_secs("demo/flythrough.mp4")[0] == len(cameras)


if __name__ == "__main__":
    main()
