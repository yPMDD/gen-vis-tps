"""Enregistrer la démonstration locale avec une mire créée pour le TP."""

import argparse
from io import BytesIO
from pathlib import Path
from threading import Thread

import imageio_ffmpeg
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

from demo.app import make_server
from src.inference import make_upscaler


VIEW = (1280, 752)


def sample_chart():
    image = Image.new("RGB", (512, 352), "#eee8d8")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((24, 24, 488, 328), radius=22, fill="#e1d5bf", outline="#342f3e", width=8)
    for index in range(19):
        x = 44 + index * 13
        draw.line((x, 76, x + 151, 197), fill="#51384c" if index % 2 else "#9a5247", width=4)
    for y in range(220, 313, 12):
        for x in range(50, 226, 12):
            if (x // 12 + y // 12) % 2:
                draw.rectangle((x, y, x + 11, y + 11), fill="#49394d")
    for radius, color in ((105, "#36605e"), (85, "#d58468"), (61, "#e9c393"), (47, "#9f5350"), (28, "#533c50")):
        draw.ellipse((372 - radius, 200 - radius, 372 + radius, 200 + radius), fill=color)
    low = image.resize((128, 88), Image.Resampling.BICUBIC)
    file = BytesIO()
    low.save(file, format="PNG")
    return {"name": "mire-tp03.png", "mimeType": "image/png", "buffer": file.getvalue()}


def take_screenshots(port, chrome):
    screens = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chrome, headless=True)
        page = browser.new_page(viewport={"width": VIEW[0], "height": VIEW[1]}, device_scale_factor=1)
        page.goto(f"http://127.0.0.1:{port}/", wait_until="load")
        page.locator("#upload").set_input_files(sample_chart())
        page.get_by_text("Entrée : 128 × 88 px.").wait_for()
        screens.append((page.screenshot(), 3))
        for scale in (2, 4):
            page.select_option("#scale", str(scale))
            with page.expect_response(lambda response: response.url.endswith("/upscale"), timeout=180_000) as call:
                page.get_by_role("button", name="Agrandir").click()
            response = call.value
            data = response.json()
            if (not response.ok or (data["width"], data["height"]) != (128 * scale, 88 * scale)
                    or [item["name"] for item in data["outputs"]] != ["bicubic", "cnn", "gan", "diffusion"]):
                raise RuntimeError(response.text())
            page.locator("#outputs img").last.wait_for(state="visible")
            page.evaluate("Promise.all([...document.querySelectorAll('#outputs img')].map(image => image.decode()))")
            screens.append((page.screenshot(), 5))
        page.locator("#zoom").evaluate("el => { el.value = 2.5; el.dispatchEvent(new Event('input')); }")
        page.locator(".image-scroll").first.evaluate("el => { el.scrollLeft = 60; el.scrollTop = 72; }")
        page.wait_for_function("[...document.querySelectorAll('.image-scroll')].every(el => el.scrollLeft === 60)")
        screens.append((page.screenshot(), 5))
        page.select_option("#method", "cnn")
        with page.expect_response(lambda response: response.url.endswith("/upscale"), timeout=180_000) as call:
            page.get_by_role("button", name="Agrandir").click()
        response = call.value
        if not response.ok or [item["name"] for item in response.json()["outputs"]] != ["cnn"]:
            raise RuntimeError(response.text())
        download_link = page.get_by_role("link", name="Télécharger le PNG CNN")
        with page.expect_download() as exported:
            download_link.click()
        if exported.value.suggested_filename != "cnn-x4.png":
            raise RuntimeError("L’export CNN n’a pas le nom attendu.")
        browser.close()
    return screens


def record(config, device, chrome, output):
    with make_server(0, make_upscaler(config, device)) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            screenshots = take_screenshots(server.server_port, chrome)
        finally:
            server.shutdown()
            thread.join()

    output.parent.mkdir(parents=True, exist_ok=True)
    fps = 8
    video = imageio_ffmpeg.write_frames(str(output), VIEW, fps=fps, codec="libx264", pix_fmt_out="yuv420p", quality=8,
                                        output_params=["-movflags", "+faststart"], ffmpeg_log_level="warning")
    video.send(None)
    try:
        for screenshot, seconds in screenshots:
            with Image.open(BytesIO(screenshot)) as screen:
                pixels = screen.convert("RGB").tobytes()
            for _ in range(seconds * fps):
                video.send(pixels)
    finally:
        video.close()
    print(f"Vidéo enregistrée dans {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/models.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--chrome", default=None)
    parser.add_argument("--output", type=Path, default=Path("demo/demo_tp03.mp4"))
    args = parser.parse_args()
    record(args.config, args.device, args.chrome, args.output)
