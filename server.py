"""Serve the local prototype and its image recognition endpoint."""

import argparse
import json
import os
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from meter_tap_inference import MeterModelError
from ocr import recognize

ROOT = Path(__file__).resolve().parent
PAGES = {"/": ROOT / "index.html", "/ocr": ROOT / "index.html"}
MAX_UPLOAD = 10 * 1024 * 1024
MAX_DOCUMENT_PIXELS = 12_000_000
MAX_METER_PIXELS = 20_000_000
Image.MAX_IMAGE_PIXELS = MAX_METER_PIXELS


class Handler(BaseHTTPRequestHandler):
    def send_data(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, data):
        self.send_data(status, "application/json; charset=utf-8",
                       json.dumps(data, ensure_ascii=False).encode())

    def do_GET(self):
        page = PAGES.get(urlsplit(self.path).path)
        if page is None:
            self.send_error(404)
            return
        self.send_data(200, "text/html; charset=utf-8", page.read_bytes())

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != "/api/ocr":
            self.send_error(404)
            return
        params = parse_qs(url.query)
        kind = params.get("kind", [""])[0]
        if kind not in {"table", "receipt", "meter", "electric"}:
            self.send_json(400, {"error": "Выберите тип изображения."})
            return
        is_meter = kind in {"meter", "electric"}
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_UPLOAD:
            self.send_json(413, {"error": "Размер изображения должен быть до 10 МБ."})
            return
        self.connection.settimeout(15)
        try:
            with TemporaryDirectory() as directory:
                path = Path(directory) / "upload"
                path.write_bytes(self.rfile.read(size))
                with Image.open(path) as image:
                    limit = MAX_METER_PIXELS if is_meter else MAX_DOCUMENT_PIXELS
                    if image.width * image.height > limit:
                        self.send_json(413, {"error": f"Разрешение изображения должно быть до {limit // 1_000_000} Мп."})
                        return
                region = None
                raw_region = params.get("region", [""])[0]
                if raw_region:
                    region = [float(value) for value in raw_region.split(",")]
                raw_digits = params.get("digits", [""])[0]
                meter_digits = int(raw_digits) if is_meter and raw_digits else None
                result = recognize(path, kind, os.getenv("OCR_TESSDATA_DIR"), region, meter_digits)
        except TimeoutExpired:
            self.send_json(504, {"error": "Распознавание заняло слишком много времени."})
            return
        except MeterModelError as error:
            traceback.print_exc()
            self.send_json(503, {"error": str(error)})
            return
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            self.log_error("OCR failed: %s", error)
            self.send_json(422, {"error": "Не удалось обработать изображение. Проверьте файл, выделенную область и настройку OCR."})
            return
        except Exception:
            traceback.print_exc()
            self.send_json(500, {"error": "Сбой при распознавании. Подробности в окне сервера."})
            return
        self.send_json(200, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"http://127.0.0.1:{args.port}/ocr", flush=True)
        server.serve_forever()
