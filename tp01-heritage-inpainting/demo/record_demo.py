"""Record a walkthrough of the real TP1 app using headless Chrome."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from threading import Thread

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

from demo.app import make_server
from src.dataset import load_crop, read_manifest
from src.inference import make_completer


def credit_frame(screenshot, message, attribution):
    with Image.open(BytesIO(screenshot)) as screen:
        frame = Image.new("RGB", (screen.width, screen.height + 64), "#174d40")
        frame.paste(screen, (0, 0))
    draw = ImageDraw.Draw(frame)
    draw.text((20, screen.height + 9), message, fill="white", font=ImageFont.load_default(size=21))
    draw.text((20, screen.height + 40), attribution, fill="#dfefe6", font=ImageFont.load_default(size=13))
    return frame


def record(config_path, device, chrome, output):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    image_size = config["image_size"]
    rows = [row for row in read_manifest(config["manifest"]) if row["split"] == "test"]
    source = next((row for row in rows if row["sample_id"] == config["preview_sample"]), rows[0])
    original = load_crop(source, config["source_dir"], image_size)
    encoded = BytesIO()
    Image.fromarray(original).save(encoded, format="PNG")
    photo = {"name": "zellige.png", "mimeType": "image/png", "buffer": encoded.getvalue()}
    author = source["attribution"] or source["author"]
    credit = f'{source["title"]} / {author} / {source["license"]} / {source["source_url"]} / crop and simulated damage'

    output.parent.mkdir(parents=True, exist_ok=True)
    with make_server(0, make_completer(config_path, device), image_size) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            screenshots = take_screenshots(server.server_port, chrome, photo)
        finally:
            server.shutdown()
            thread.join()

    fps = 8
    frame_size = (1280, 1088)
    video = imageio_ffmpeg.write_frames(str(output), frame_size, fps=fps, codec="libx264", pix_fmt_out="yuv420p", quality=8,
                                        output_params=["-movflags", "+faststart"], ffmpeg_log_level="warning")
    video.send(None)
    try:
        for shot, message, seconds in screenshots:
            pixels = credit_frame(shot, message, credit).tobytes()
            for _ in range(round(seconds * fps)):
                video.send(pixels)
    finally:
        video.close()
    print(f"Recorded {output}")


def take_screenshots(port, chrome, photo):
    screenshots = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chrome, headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 1024}, device_scale_factor=1)
        page.goto(f"http://127.0.0.1:{port}/", wait_until="load")
        screenshots.append((page.screenshot(), "TP1 / Upload a photograph of Moroccan zellige", 2.5))
        page.get_by_label("Upload tile photo").set_input_files(photo)
        page.get_by_text("Photo center-cropped", exact=False).wait_for()
        screenshots.append((page.screenshot(), "The app center-crops the photo to the model input size", 3))

        overlay = page.locator("#marked").bounding_box()
        if overlay is None:
            raise RuntimeError("The drawing canvas is unavailable.")
        page.mouse.move(overlay["x"] + overlay["width"] * .42, overlay["y"] + overlay["height"] * .44)
        page.mouse.down()
        for x, y in ((.54, .43), (.58, .52), (.58, .61), (.45, .59), (.45, .50), (.53, .50), (.52, .56)):
            page.mouse.move(overlay["x"] + overlay["width"] * x, overlay["y"] + overlay["height"] * y, steps=4)
            screenshots.append((page.screenshot(), "Draw over the missing region", .24))
        page.mouse.up()
        screenshots.append((page.screenshot(), "Generate four completions for the painted mask", 2))

        with page.expect_response(lambda response: response.url.endswith("/complete"), timeout=180_000) as requested:
            page.get_by_role("button", name="Generate 4 completions").click()
        response = requested.value
        if not response.ok or len(response.json()["candidates"]) != 4:
            raise RuntimeError(f"Demo inference failed: {response.text()}")
        page.get_by_text("Four completions.", exact=False).wait_for()
        page.locator("#results img").last.wait_for(state="visible")
        page.evaluate("Promise.all([...document.querySelectorAll('#results img')].map(image => image.decode()))")
        screenshots.append((page.screenshot(), "Compare Telea, GAN, and two VQ-VAE + PixelCNN draws", 7))
        browser.close()
    return screenshots


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--chrome", default=None, help="Chrome executable, or install Playwright Chromium")
    parser.add_argument("--output", type=Path, default=Path("demo/demo_tp01.mp4"))
    options = parser.parse_args()
    record(options.config, options.device, options.chrome, options.output)
