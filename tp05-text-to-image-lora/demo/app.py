"""Comparer la base texte-image et une adaptation LoRA locale."""

import argparse
import base64
from functools import lru_cache, partial
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import math
from pathlib import Path
from time import perf_counter

from PIL import Image


PAGE = Path(__file__).with_name("index.html")
CONFIG = Path("configs/model.json")


def available_variants(config):
    settings = json.loads(Path(config).read_text(encoding="utf-8"))
    return tuple(name for name in settings["variants"] if name != "base")


def parameters(data, variants):
    if not isinstance(data, dict):
        raise ValueError("Requête invalide.")
    prompt, seed, variant, strength = (data.get(key) for key in ("prompt", "seed", "variant", "strength"))
    if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 360:
        raise ValueError("Saisissez une description entre 1 et 360 caractères.")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("La graine doit être un entier compris entre 0 et 4 294 967 295.")
    if not isinstance(variant, str) or variant not in variants:
        raise ValueError("Sélectionnez une adaptation disponible.")
    if type(strength) not in (int, float) or not math.isfinite(strength) or not 0 <= strength <= 1.5:
        raise ValueError("L’intensité doit être comprise entre 0 et 1,5.")
    return prompt.strip(), seed, variant, strength


def png_url(image):
    if not isinstance(image, Image.Image) or image.mode != "RGB":
        raise RuntimeError("Une image RGB est attendue.")
    data = BytesIO()
    image.save(data, format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")


class DemoHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, generate, base, variants, **kwargs):
        self.generate, self.base, self.variants = generate, base, variants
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
        options = "".join(f'<option value="{escape(key)}">{escape(key)}</option>' for key in self.variants)
        body = PAGE.read_text(encoding="utf-8").replace("<!-- ADAPTER_OPTIONS -->", options)
        self.respond(200, "text/html; charset=utf-8", body.encode("utf-8"))

    def do_POST(self):
        if self.path != "/compare":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 4096 or self.headers.get_content_type() != "application/json":
                raise ValueError("Requête vide, trop grande ou de type incorrect.")
            prompt, seed, variant, strength = parameters(json.loads(self.rfile.read(size)), self.variants)
        except (ValueError, UnicodeError) as error:
            self.json_response(400, {"error": str(error)})
            return
        try:
            base_image = self.base(prompt, seed)
            start = perf_counter()
            adapted_image = self.generate(prompt, seed, variant=variant, strength=strength)
            elapsed = perf_counter() - start
            if not isinstance(adapted_image, Image.Image) or adapted_image.size != base_image.size:
                raise RuntimeError("Les tailles des sorties doivent être identiques.")
            self.json_response(200, {"base": png_url(base_image), "adapted": png_url(adapted_image),
                                     "width": base_image.width, "height": base_image.height, "adapter_seconds": elapsed})
        except (OSError, RuntimeError, ValueError) as error:
            self.log_error("Génération échouée : %s", error)
            self.json_response(500, {"error": "La génération a échoué. Consultez le terminal."})


def make_server(port, generate, variants):
    if not variants:
        raise ValueError("Aucune adaptation LoRA disponible dans la configuration.")

    @lru_cache(maxsize=4)
    def base(prompt, seed):
        return generate(prompt, seed, variant="base").copy()

    return HTTPServer(("127.0.0.1", port), partial(DemoHandler, generate=generate, base=base, variants=variants))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--port", type=int, default=7860)
    options = parser.parse_args()

    from src.inference import load_generator

    with make_server(options.port, load_generator(options.config, options.device), available_variants(options.config)) as server:
        print(f"Ouvrez http://127.0.0.1:{server.server_port}.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
