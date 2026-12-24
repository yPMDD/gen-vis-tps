"""Capturer la comparaison de la base et de l’adaptation LoRA entraînée."""

import argparse
from io import BytesIO
from pathlib import Path
from threading import Thread

import imageio_ffmpeg
from PIL import Image
from playwright.sync_api import sync_playwright

from demo.app import CONFIG, available_variants, make_server


VIEW = (1200, 768)


def take_screenshots(port, chrome, variant):
    screens = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chrome, headless=True)
        page = browser.new_page(viewport={"width": VIEW[0], "height": VIEW[1]}, device_scale_factor=1)
        page.goto(f"http://127.0.0.1:{port}/", wait_until="load")
        page.select_option("#variant", variant)
        screens.append((page.screenshot(), 3))
        for strength in (1, .55):
            page.locator("#strength").evaluate("(slider, strength) => { slider.value = strength; slider.dispatchEvent(new Event('input')); }", strength)
            with page.expect_response(lambda reply: reply.url.endswith("/compare"), timeout=300_000) as call:
                page.get_by_role("button", name="Générer la comparaison").click()
            response = call.value
            if not response.ok or response.json()["adapter_seconds"] <= 0:
                raise RuntimeError(response.text())
            if response.json()["base"] == response.json()["adapted"]:
                raise RuntimeError("La paire est identique malgré une intensité LoRA positive.")
            page.get_by_text("graine 42", exact=False).last.wait_for()
            page.locator("#adapted-download").wait_for(state="visible")
            if page.locator("#adapted").evaluate("image => image.naturalWidth") != response.json()["width"]:
                raise RuntimeError("La taille de l’image chargée ne correspond pas à la réponse.")
            screens.append((page.screenshot(), 6))
        with page.expect_download() as exported:
            page.locator("#adapted-download").click()
        if exported.value.suggested_filename != "adapted-42.png":
            raise RuntimeError("Nom d’export inattendu.")
        browser.close()
    return screens


def record(generate, variants, variant, chrome, output):
    with make_server(0, generate, variants) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            screenshots = take_screenshots(server.server_port, chrome, variant)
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
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--variant", default=None)
    parser.add_argument("--chrome", default=None)
    parser.add_argument("--output", type=Path, default=Path("demo/demo_tp05.mp4"))
    args = parser.parse_args()

    from src.inference import load_generator

    names = available_variants(args.config)
    variant = args.variant or names[0]
    if variant not in names:
        parser.error(f"Adaptation non configurée : {variant}")
    record(load_generator(args.config, args.device), names, variant, args.chrome, args.output)
