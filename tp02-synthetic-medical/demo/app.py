"""Démonstration locale des générateurs conditionnels dermoscopiques."""

import argparse
from base64 import b64encode
from functools import cache, partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin


ROOT = Path(__file__).resolve().parent
MODELS = {"cvae": "CVAE", "gan": "GAN conditionnel"}
LABELS = (
    "Kératose actinique et carcinome intraépithélial",
    "Carcinome basocellulaire",
    "Lésion bénigne de type kératose",
    "Dermatofibrome",
    "Mélanome",
    "Nævus mélanocytaire",
    "Lésion vasculaire",
)


@cache
def watermark():
    windows_font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arial.ttf"
    for font_path in (str(windows_font), "DejaVuSans.ttf"):
        try:
            return "IMAGE SYNTHÉTIQUE", ImageFont.truetype(font_path, size=14)
        except OSError:
            pass
    return "SYNTHETIC IMAGE", ImageFont.load_default(size=14)


def display_png(sample, label, method):
    canvas = Image.new("RGB", (256, 282), "#1f2a42")
    canvas.paste(Image.fromarray(sample).resize((256, 256), Image.Resampling.NEAREST))
    draw = ImageDraw.Draw(canvas)
    stamp, font = watermark()
    draw.text((128, 269), stamp, fill="#ffffff", anchor="mm", font=font)
    context = PngImagePlugin.PngInfo()
    context.add_text("Description", f"Image synthétique de démonstration. Classe demandée {label}. Modèle {method}.")
    content = BytesIO()
    canvas.save(content, format="PNG", pnginfo=context)
    return "data:image/png;base64," + b64encode(content.getvalue()).decode("ascii")


class DemoHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, sample, **kwargs):
        self.sample = sample
        super().__init__(*args, **kwargs)

    def respond(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def respond_json(self, status, content):
        self.respond(status, "application/json", json.dumps(content).encode("utf-8"))

    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        options = "".join(f'<option value="{index}">{label}</option>' for index, label in enumerate(LABELS))
        page = (ROOT / "index.html").read_text(encoding="utf-8").replace("__CLASS_OPTIONS__", options)
        self.respond(200, "text/html; charset=utf-8", page.encode("utf-8"))

    def do_POST(self):
        if self.path != "/generate":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if self.headers.get_content_type() != "application/json" or not 0 < length < 4096:
                raise ValueError("Sélectionnez une classe, un modèle et une graine.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Requête de génération invalide.")
            method, label, seed = data.get("method"), data.get("label"), data.get("seed")
            if not isinstance(method, str) or method not in MODELS:
                raise ValueError("Modèle inconnu.")
            if type(label) is not int or not 0 <= label < len(LABELS):
                raise ValueError("Classe inconnue.")
            if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
                raise ValueError("Saisissez une graine entre 0 et 4294967295.")
        except (ValueError, UnicodeError) as error:
            self.respond_json(400, {"error": str(error)})
            return

        try:
            samples = self.sample(method, label, seed, 4)
            if samples.shape != (4, 64, 64, 3) or samples.dtype.name != "uint8":
                raise RuntimeError("Sortie du générateur incompatible.")
            images = [display_png(sample, LABELS[label], MODELS[method]) for sample in samples]
        except (OSError, RuntimeError, ValueError) as error:
            self.log_error("Échec de génération : %s", error)
            self.respond_json(500, {"error": "La génération a échoué. Consultez le terminal."})
            return
        self.respond_json(200, {"images": images, "label": LABELS[label], "method": MODELS[method]})


def make_server(port, sample):
    return HTTPServer(("127.0.0.1", port), partial(DemoHandler, sample=sample))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/generators.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--port", type=int, default=7860)
    options = parser.parse_args()

    from src.generative import make_sampler

    with make_server(options.port, make_sampler(options.config, options.device)) as server:
        print(f"Ouvrez http://127.0.0.1:{server.server_port} dans le navigateur.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
