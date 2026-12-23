"""Serve the TP1 inpainting demo on this computer."""

import argparse
import base64
from binascii import Error as Base64Error
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image


PAGE = Path(__file__).with_name("index.html")
MAX_BODY_BYTES = 1_000_000


def decode_image(encoded, mode, side):
    if not isinstance(encoded, str):
        raise ValueError("The image and mask must be PNGs.")
    try:
        content = base64.b64decode(encoded, validate=True)
        with Image.open(BytesIO(content)) as image:
            if image.format != "PNG" or image.size != (side, side):
                raise ValueError(f"Expected a {side} x {side} PNG.")
            return np.asarray(image.convert(mode))
    except (Base64Error, OSError, Image.DecompressionBombError) as error:
        raise ValueError("The image or mask could not be decoded.") from error


def encode_image(pixels):
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class DemoHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, complete, image_size, **kwargs):
        self.complete = complete
        self.image_size = image_size
        super().__init__(*args, **kwargs)

    def send_body(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, data):
        self.send_body(status, "application/json", json.dumps(data).encode("utf-8"))

    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        page = PAGE.read_text(encoding="utf-8").replace("__IMAGE_SIZE__", str(self.image_size))
        self.send_body(200, "text/html; charset=utf-8", page.encode("utf-8"))

    def do_POST(self):
        if self.path != "/complete":
            self.send_error(404)
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Send the image and mask as JSON.")
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError("The image and mask request is too large or empty.")
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError("Expected an image and a mask.")
            image = decode_image(request.get("image"), "RGB", self.image_size)
            mask = decode_image(request.get("mask"), "L", self.image_size) > 127
            if not mask.any() or mask.all():
                raise ValueError("Mark a region and leave some pixels visible.")
            seed = request.get("seed", 42)
            if not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
                raise ValueError("Enter a seed between 0 and 4294967295.")
        except (ValueError, UnicodeError) as error:
            self.send_json(400, {"error": str(error)})
            return

        damaged = image.copy()
        damaged[mask] = 0
        try:
            candidates = []
            for label, output in self.complete(damaged, mask, seed):
                pixels = np.asarray(output)
                if pixels.shape != image.shape or pixels.dtype != np.uint8:
                    raise RuntimeError(f"Invalid output from {label}.")
                if not np.array_equal(pixels[~mask], image[~mask]):
                    raise RuntimeError(f"{label} changed visible pixels.")
                candidates.append({"label": label, "image": encode_image(pixels)})
            if len(candidates) != 4:
                raise RuntimeError("Expected exactly four completions.")
        except (OSError, RuntimeError, ValueError) as error:
            self.log_error("Inference failed: %s", error)
            self.send_json(500, {"error": "Inference failed. Check the terminal for details."})
            return
        self.send_json(200, {"candidates": candidates})


def make_server(port, complete, image_size):
    handler = partial(DemoHandler, complete=complete, image_size=image_size)
    return HTTPServer(("127.0.0.1", port), handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    from src.inference import make_completer

    complete = make_completer(args.config, args.device)
    image_size = json.loads(args.config.read_text(encoding="utf-8"))["image_size"]
    with make_server(args.port, complete, image_size) as server:
        print(f"Open http://127.0.0.1:{server.server_port} in your browser.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
