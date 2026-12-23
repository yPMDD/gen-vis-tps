"""Capturer la démonstration TP4 avec les poids entraînés."""

import argparse
from io import BytesIO
from pathlib import Path
from threading import Thread

import imageio_ffmpeg
from PIL import Image
from playwright.sync_api import sync_playwright

from demo.app import make_server


VIEW = (1200, 720)


def take_screenshots(port, chrome):
    screens = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chrome, headless=True)
        page = browser.new_page(viewport={"width": VIEW[0], "height": VIEW[1]}, device_scale_factor=1)
        page.goto(f"http://127.0.0.1:{port}/", wait_until="load")
        screens.append((page.screenshot(), 3))
        for label, sampler, steps, guidance in ((3, "ddpm", 100, 1), (3, "ddim", 25, 1),
                                                (3, "ddim", 25, 2), (2, "ddim", 10, 2)):
            page.select_option("#label", str(label))
            page.select_option("#sampler", sampler)
            page.select_option("#steps", str(steps))
            page.select_option("#guidance", str(guidance))
            with page.expect_response(lambda reply: reply.url.endswith("/sample"), timeout=120_000) as call:
                page.get_by_role("button", name="Générer").click()
            if not call.value.ok or call.value.json()["elapsed_ms"] <= 0:
                raise RuntimeError(call.value.text())
            page.get_by_text(f"{sampler.upper()} · {steps} pas", exact=False).wait_for()
            page.locator("#duration").wait_for(state="visible")
            if page.locator("#output").evaluate("image => image.naturalWidth") != 28:
                raise RuntimeError("La sortie attendue a un côté de 28 pixels.")
            screens.append((page.screenshot(), 4))
        with page.expect_download() as exported:
            page.get_by_role("link", name="Enregistrer le PNG").click()
        if exported.value.suggested_filename != "fashion-ddim-10-42.png":
            raise RuntimeError("Nom d’export inattendu.")
        browser.close()
    return screens


def record(sample, chrome, output):
    with make_server(0, sample) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            screenshots = take_screenshots(server.server_port, chrome)
        finally:
            server.shutdown()
            thread.join()

    output.parent.mkdir(parents=True, exist_ok=True)
    fps = 8
    writer = imageio_ffmpeg.write_frames(str(output), VIEW, fps=fps, codec="libx264", pix_fmt_out="yuv420p",
                                        quality=8, output_params=["-movflags", "+faststart"], ffmpeg_log_level="warning")
    writer.send(None)
    try:
        for screenshot, seconds in screenshots:
            with Image.open(BytesIO(screenshot)) as screen:
                pixels = screen.convert("RGB").tobytes()
            for _ in range(seconds * fps):
                writer.send(pixels)
    finally:
        writer.close()
    print(f"Vidéo enregistrée dans {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/model.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--chrome", default=None)
    parser.add_argument("--output", type=Path, default=Path("demo/demo_tp04.mp4"))
    args = parser.parse_args()

    from src.diffusion import load_sampler

    record(load_sampler(args.config, args.device), args.chrome, args.output)
