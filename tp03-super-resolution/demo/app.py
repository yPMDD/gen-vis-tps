"""Comparateur local des méthodes de super-résolution du TP3."""

import argparse
import base64
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image


PAGE = Path(__file__).with_name("index.html")
MAX_INPUT_SIDE = 160
METHODS = {"bicubic": "Bicubique", "cnn": "CNN", "gan": "GAN", "diffusion": "Diffusion légère"}


def decode_low_resolution(encoded):
    if not isinstance(encoded, str):
        raise ValueError("Chargez une image avant le calcul.")
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
        if image.format != "PNG" or min(image.size) < 1 or max(image.size) > MAX_INPUT_SIDE:
            raise ValueError(f"La taille d’entrée doit être comprise entre 1 et {MAX_INPUT_SIDE} pixels par côté.")
        return np.asarray(image.convert("RGB"))


def png_url(pixels):
    data = BytesIO()
    Image.fromarray(pixels).save(data, format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")


class DemoHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, upscale, **kwargs):
        self.upscale = upscale
        super().__init__(*args, **kwargs)

    def respond(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def json_response(self, status, payload):
        self.respond(status, "application/json", json.dumps(payload).encode("utf-8"))

    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        html = PAGE.read_text(encoding="utf-8").replace("__MAX_SIDE__", str(MAX_INPUT_SIDE))
        self.respond(200, "text/html; charset=utf-8", html.encode("utf-8"))

    def do_POST(self):
        if self.path != "/upscale":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length < 500_000 or self.headers.get_content_type() != "application/json":
                raise ValueError("La requête image est vide ou trop grande.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("La requête image est invalide.")
            low = decode_low_resolution(data.get("image"))
            scale = data.get("scale")
            selection = data.get("method")
            if type(scale) is not int or scale not in (2, 4):
                raise ValueError("Choisissez un facteur ×2 ou ×4.")
            if not isinstance(selection, str) or (selection != "all" and selection not in METHODS):
                raise ValueError("Choisissez une méthode proposée dans la liste.")
        except (OSError, ValueError, UnicodeError, Image.DecompressionBombError) as error:
            self.json_response(400, {"error": str(error)})
            return

        methods = METHODS if selection == "all" else {selection: METHODS[selection]}
        try:
            outputs = []
            for name, label in methods.items():
                pixels = np.asarray(self.upscale(name, low, scale, 42))
                expected = (low.shape[0] * scale, low.shape[1] * scale, 3)
                if pixels.dtype != np.uint8 or pixels.shape != expected:
                    raise RuntimeError(f"Dimensions de sortie inattendues pour {name}.")
                outputs.append({"name": name, "label": label, "image": png_url(pixels)})
        except (OSError, RuntimeError, ValueError) as error:
            self.log_error("Calcul échoué : %s", error)
            self.json_response(500, {"error": "Le calcul a échoué. Consultez le terminal."})
            return
        self.json_response(200, {"outputs": outputs, "width": low.shape[1] * scale, "height": low.shape[0] * scale})


def make_server(port, upscale):
    return HTTPServer(("127.0.0.1", port), partial(DemoHandler, upscale=upscale))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/models.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--port", type=int, default=7860)
    options = parser.parse_args()

    from src.inference import make_upscaler

    with make_server(options.port, make_upscaler(options.config, options.device)) as server:
        print(f"Ouvrez http://127.0.0.1:{server.server_port}.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
