"""Enregistrer une démonstration des deux générateurs dans Chrome local."""

import argparse
from pathlib import Path
from threading import Thread

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

from demo.app import make_server
from src.generative import make_sampler


SIZE = (1280, 768)


def capture(port, chrome):
    from io import BytesIO

    from PIL import Image

    shots = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chrome, headless=True)
        page = browser.new_page(viewport={"width": SIZE[0], "height": SIZE[1]}, device_scale_factor=1)
        page.goto(f"http://127.0.0.1:{port}/", wait_until="load")
        page.select_option("#condition", "3")
        for method in ("cvae", "gan"):
            page.select_option("#method", method)
            with page.expect_response(lambda response: response.url.endswith("/generate")) as pending:
                if method == "cvae":
                    shots.append((page.screenshot(), 3))
                page.get_by_role("button", name="Générer 4 images").click()
            response = pending.value
            if not response.ok or len(response.json()["images"]) != 4:
                raise RuntimeError(f"Génération de démonstration échouée : {response.text()}")
            page.locator("#images img").last.wait_for(state="visible")
            page.evaluate("Promise.all([...document.querySelectorAll('#images img')].map(image => image.decode()))")
            shots.append((page.screenshot(), 6))
        browser.close()
    return [(Image.open(BytesIO(shot)).convert("RGB").tobytes(), seconds) for shot, seconds in shots]


def record(config, device, chrome, output):
    with make_server(0, make_sampler(config, device)) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            shots = capture(server.server_port, chrome)
        finally:
            server.shutdown()
            worker.join()

    output.parent.mkdir(parents=True, exist_ok=True)
    fps = 8
    video = imageio_ffmpeg.write_frames(str(output), SIZE, fps=fps, codec="libx264", pix_fmt_out="yuv420p", quality=8,
                                        output_params=["-movflags", "+faststart"], ffmpeg_log_level="warning")
    video.send(None)
    try:
        for frame, seconds in shots:
            for _ in range(seconds * fps):
                video.send(frame)
    finally:
        video.close()
    print(f"Vidéo enregistrée dans {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/generators.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--chrome", default=None, help="Chemin de Chrome. Par défaut, utilise Chromium de Playwright.")
    parser.add_argument("--output", type=Path, default=Path("demo/demo_tp02.mp4"))
    args = parser.parse_args()
    record(args.config, args.device, args.chrome, args.output)
