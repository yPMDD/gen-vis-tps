"""Application locale pour échantillonner Fashion-MNIST avec TP4."""

import argparse
import base64
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image


PAGE = Path(__file__).with_name("index.html")
CLASSES = ("T-shirt / haut", "Pantalon", "Sac", "Bottine")
STEPS = {"ddpm": (100,), "ddim": (10, 25, 50, 100)}


def parameters(data):
    if not isinstance(data, dict):
        raise ValueError("Requête invalide.")
    label, steps, seed = (data.get(key) for key in ("label", "steps", "seed"))
    sampler, guidance = data.get("sampler"), data.get("guidance")
    if type(label) is not int or not 0 <= label < len(CLASSES):
        raise ValueError("Choisissez une classe proposée.")
    if (not isinstance(sampler, str) or sampler not in STEPS
            or type(steps) is not int or steps not in STEPS[sampler]):
        raise ValueError("Choisissez un échantillonneur et un nombre de pas compatibles.")
    if type(guidance) not in (int, float) or guidance not in (1, 2):
        raise ValueError("Le guidage doit valoir 1 ou 2.")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("La graine doit être un entier compris entre 0 et 4 294 967 295.")
    return label, sampler, steps, guidance, seed


def png_url(pixels):
    data = BytesIO()
    Image.fromarray(pixels).save(data, format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")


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

    def json_response(self, status, payload):
        self.respond(status, "application/json", json.dumps(payload).encode("utf-8"))

    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        self.respond(200, "text/html; charset=utf-8", PAGE.read_bytes())

    def do_POST(self):
        if self.path != "/sample":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 2048 or self.headers.get_content_type() != "application/json":
                raise ValueError("Requête vide, trop grande ou de type incorrect.")
            label, sampler, steps, guidance, seed = parameters(json.loads(self.rfile.read(length)))
        except (ValueError, UnicodeError) as error:
            self.json_response(400, {"error": str(error)})
            return

        try:
            start = perf_counter()
            batch = self.sample([label], sampler, steps, guidance, seed)
            pixels = batch.detach().cpu().numpy()
            elapsed = 1000 * (perf_counter() - start)
            if pixels.shape != (1, 1, 28, 28) or not np.isfinite(pixels).all():
                raise RuntimeError(f"Sortie de diffusion invalide ({pixels.shape}).")
            display_pixels = np.rint(np.clip(pixels[0, 0], 0, 1) * 255).astype(np.uint8)
        except (OSError, RuntimeError, ValueError) as error:
            self.log_error("Génération échouée : %s", error)
            self.json_response(500, {"error": "La génération a échoué. Consultez le terminal."})
            return
        self.json_response(200, {"image": png_url(display_pixels), "class_name": CLASSES[label], "elapsed_ms": elapsed})


def make_server(port, sample):
    return HTTPServer(("127.0.0.1", port), partial(DemoHandler, sample=sample))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/model.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--port", type=int, default=7860)
    options = parser.parse_args()

    from src.diffusion import load_sampler

    with make_server(options.port, load_sampler(options.config, options.device)) as server:
        print(f"Ouvrez http://127.0.0.1:{server.server_port}.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
