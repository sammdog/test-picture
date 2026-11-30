"""Local OCR for table screenshots and printed utility receipts."""

import argparse
import csv
import io
import json
import re
import subprocess
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageOps

from meter_model import classify_row, classify_row_candidates, locate_row

RECEIPT_FIELDS = {
    "period": r"(?:расч[её]тный\s+период|период)",
    "resource": r"ресурс",
    "volume": r"(?:объ[её]м|расход)",
    "tariff": r"тариф",
}
NUMBER = re.compile(r"(?<![\d.,-])[-−]?\d+(?:[ \u00a0\u202f]\d{3})*(?:[,.]\d+)?(?![\d.,])")

TOTAL = re.compile(
    r"(?<!\w)(?P<label>(?:итого|всего|сумма)\s+к\s+оплате"
    r"(?:\s+за\s+расч[её]тный\s+период)?|итого)"
    r"\s*[:=]?\s+(?P<amount>\d+(?:\s\d{3})*[,.]\d{2})(?![\d,.])",
    re.I,
)
PERIOD_BEFORE_LABEL = re.compile(
    r"(\b[а-яё]+\s+20\d{2})\s*\(расч[её]тный\s+период\)", re.I
)


def load_image(path, color=False):
    with Image.open(path) as image:
        if image.format not in {"PNG", "JPEG", "WEBP"}:
            raise ValueError("Use PNG, JPEG or WebP.")
        oriented = ImageOps.exif_transpose(image).convert("RGB")
        pixels = np.array(oriented)
        return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR if color else cv2.COLOR_RGB2GRAY)


def prepare(image, kind):
    # Keep the original coordinate system for the preview.
    if kind == "receipt":
        background = cv2.GaussianBlur(image, (0, 0), 21)
        image = cv2.divide(image, np.maximum(background, 1), scale=245)
    return image


def read_words(image, tessdata_dir):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Unable to encode image.")
    command = ["tesseract", "stdin", "stdout", "-l", "rus+eng", "--psm", "11"]
    if tessdata_dir:
        command += ["--tessdata-dir", str(tessdata_dir)]
    result = subprocess.run(
        command + ["-c", "tessedit_create_tsv=1"], input=encoded.tobytes(), capture_output=True, timeout=45
    )
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip())
    words = []
    for row in csv.DictReader(io.StringIO(result.stdout.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] != "5" or not row["text"].strip():
            continue
        x, y, width, height = (
            int(row[key]) for key in ("left", "top", "width", "height")
        )
        words.append({
            "text": row["text"], "box": [x, y, x + width, y + height],
            "confidence": float(row["conf"]) / 100,
        })
    return words


def center_y(word):
    return (word["box"][1] + word["box"][3]) / 2


def group_rows(words):
    if not words:
        return []
    tolerance = median(word["box"][3] - word["box"][1] for word in words) * 0.60
    rows = []
    for word in sorted(words, key=center_y):
        if not rows or abs(center_y(word) - median(map(center_y, rows[-1]))) > tolerance:
            rows.append([])
        rows[-1].append(word)
    return [sorted(row, key=lambda word: word["box"][0]) for row in rows]


def join_words(words):
    return {
        "text": " ".join(word["text"] for word in words),
        "box": [min(w["box"][0] for w in words), min(w["box"][1] for w in words),
                max(w["box"][2] for w in words), max(w["box"][3] for w in words)],
        "confidence": round(min(word["confidence"] for word in words), 3),
    }


def vertical_separators(image):
    height, width = image.shape
    ink = cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12
    )
    vertical = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, np.ones((max(12, height // 12), 1), dtype=np.uint8)
    )
    positions = np.flatnonzero(np.count_nonzero(vertical, axis=0) >= height * 0.22)
    runs = np.split(positions, np.where(np.diff(positions) > 2)[0] + 1)
    return [int(np.median(run)) for run in runs if len(run) and 0 < run[0] < width - 1]


def extract_table(image, rows):
    boundaries = vertical_separators(image)
    if len(boundaries) >= 3:
        cells = []
        for row in rows:
            columns = [[] for _ in range(len(boundaries) - 1)]
            for word in row:
                x = (word["box"][0] + word["box"][2]) / 2
                index = int(np.searchsorted(boundaries, x)) - 1
                if 0 <= index < len(columns):
                    columns[index].append(word)
            if any(columns):
                cells.append([join_words(column) if column else None for column in columns])
        if cells:
            return {"layout": "grid", "rows": cells}
    # Keep variable-width rows as candidates when no grid can be established.
    cells = []
    for row in rows:
        threshold = max(12, median(w["box"][3] - w["box"][1] for w in row) * 0.85)
        groups = [[row[0]]]
        for previous, word in zip(row, row[1:]):
            if word["box"][0] - previous["box"][2] > threshold:
                groups.append([])
            groups[-1].append(word)
        cells.append([join_words(group) for group in groups])
    return {"layout": "candidate_rows", "rows": cells}


def extract_receipt(rows):
    fields = {}
    for row in rows:
        line = join_words(row)
        for match in TOTAL.finditer(line["text"]):
            start = 0
            evidence = []
            for word in row:
                end = start + len(word["text"])
                if start < match.end() and end > match.start():
                    evidence.append(word)
                start = end + 1
            value = re.sub(r"\s+", "", match["amount"]).replace(",", ".")
            fields.setdefault("total", []).append({
                **join_words(evidence), "value": value, "label": match["label"]
            })
        period = PERIOD_BEFORE_LABEL.search(line["text"])
        if period:
            fields.setdefault("period", []).append({**line, "value": period[1]})
        for field, label in RECEIPT_FIELDS.items():
            match = re.fullmatch(rf"\s*{label}\s*[:=]?\s+(.+)", line["text"], re.I)
            if not match:
                continue
            raw = match[1].strip()
            if field in {"volume", "tariff"}:
                amounts = list(NUMBER.finditer(raw))
                if len(amounts) != 1 or raw[:amounts[0].start()].strip():
                    continue
                raw = re.sub(r"\s+", "", amounts[0][0]).replace(",", ".").replace("−", "-")
            fields.setdefault(field, []).append({**line, "value": raw})
    return fields


def extract_meter(display, tessdata_dir):
    scale = min(4, max(1, 90 / display.shape[0]), 1600 / display.shape[1])
    display = cv2.resize(display, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(display, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    candidates = []
    # OCR expects dark glyphs on a light background. Some odometers invert them.
    border = np.concatenate((binary[0], binary[-1], binary[:, 0], binary[:, -1]))
    if np.median(border) == 0:
        binary = cv2.bitwise_not(binary)
    for variant in (display, binary):
        digits = read_meter_digits(variant, tessdata_dir)
        if len(digits) >= 3 and digits not in candidates:
            candidates.append(digits)
    return candidates


def read_meter_digits(display, tessdata_dir, mode="7", padding=12):
    command = ["tesseract", "stdin", "stdout", "-l", "eng", "--psm", mode,
               "-c", "tessedit_char_whitelist=0123456789"]
    if tessdata_dir:
        command += ["--tessdata-dir", str(tessdata_dir)]
    region = cv2.copyMakeBorder(display, padding, padding, padding, padding,
                               cv2.BORDER_CONSTANT, value=255)
    _, encoded = cv2.imencode(".png", region)
    result = subprocess.run(command, input=encoded.tobytes(), capture_output=True, timeout=15)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip())
    digits = re.sub(r"\s+", "", result.stdout.decode())
    return digits if re.fullmatch(r"[0-9]{2,10}", digits) else ""


def pixel_box(region, width, height):
    if region is None or len(region) != 4:
        raise ValueError("Выделите область на изображении.")
    x1, y1, x2, y2 = region
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("Некорректная область.")
    box = [round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height)]
    if box[2] - box[0] < 16 or box[3] - box[1] < 8:
        raise ValueError("Область слишком мала.")
    return box


def meter_display(image, region):
    height, width = image.shape
    if region is None or len(region) != 8:
        box = pixel_box(region, width, height)
        left, top, right, bottom = box
        return image[top:bottom, left:right], box

    if not all(0 <= value <= 1 for value in region):
        raise ValueError("Углы окошка должны быть внутри изображения.")
    points = np.array(region, dtype=np.float32).reshape(4, 2)
    points *= [width - 1, height - 1]
    edges = np.roll(points, -1, axis=0) - points
    cross = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if not np.all(cross > 0):
        raise ValueError("Отметьте четыре угла окошка по часовой стрелке.")
    lengths = np.linalg.norm(edges, axis=1)
    out_width = round(max(lengths[0], lengths[2]))
    out_height = round(max(lengths[1], lengths[3]))
    if out_width < 16 or out_height < 8:
        raise ValueError("Область слишком мала.")
    scale = min(1, 1600 / max(out_width, out_height))
    out_width = max(2, round(out_width * scale))
    out_height = max(2, round(out_height * scale))
    target = np.float32([[0, 0], [out_width - 1, 0],
                         [out_width - 1, out_height - 1], [0, out_height - 1]])
    transform = cv2.getPerspectiveTransform(points, target)
    display = cv2.warpPerspective(image, transform, (out_width, out_height),
                                  flags=cv2.INTER_CUBIC)
    left, top = np.floor(points.min(axis=0)).astype(int)
    right, bottom = np.ceil(points.max(axis=0)).astype(int) + 1
    return display, list(map(int, [left, top, right, bottom]))


def read_meter_line(image, region, digits):
    if region is None or len(region) not in {2, 4} or not 2 <= digits <= 10:
        raise ValueError("Отметьте первый и последний целые разряды.")
    if not all(0 <= value <= 1 for value in region):
        raise ValueError("Точки должны быть внутри изображения.")
    if len(region) == 2 and digits == 5:
        from meter_tap_inference import read_meter_tap

        return read_meter_tap(image, region)
    height, width = image.shape[:2]
    scale = np.float32([width - 1, height - 1])
    points = np.float32(region).reshape(-1, 2) * scale
    if len(points) == 1:
        if digits not in {4, 5, 6}:
            raise ValueError("Для этого числа разрядов отметьте два конца ряда.")
        first, last = locate_row(image, points[0], digits)
    else:
        first, last = points
        if digits == 5 and last[0] > first[0] and np.linalg.norm(last - first) >= 16:
            from meter_tap_inference import MeterModelError, read_marked_wheels

            try:
                candidates = read_marked_wheels(image, first, last, digits)
            except MeterModelError:
                candidates = []
            if candidates:
                return {"candidates": candidates, "line": (points / scale).tolist()}
        if digits in {4, 5, 6} and last[0] > first[0]:
            located = locate_row(image, points.mean(axis=0), digits)
            pitch = np.linalg.norm(last - first) / (digits - 1)
            # A nearby window can correct independent errors in both taps.
            if (located[1, 0] > located[0, 0]
                    and np.all(np.linalg.norm(located - points, axis=1) <= 1.15 * pitch)):
                first, last = located
    if last[0] <= first[0] or np.linalg.norm(last - first) < 16:
        raise ValueError("Отметьте первый и последний целые разряды слева направо.")
    if len(points) == 1:
        candidates, points = classify_row_candidates(image, first, last, digits)
    else:
        reading, points = classify_row(image, first, last, digits)
        candidates = [reading]
    line = np.clip(np.array(points) / scale, 0, 1).tolist()
    return {"candidates": candidates, "line": line}


def recognize(path, kind, tessdata_dir=None, region=None, meter_digits=None):
    line_mode = kind == "meter" and meter_digits is not None
    image = load_image(path, color=line_mode or kind == "electric")
    height, width = image.shape[:2]
    output = {"kind": kind, "image_size": [width, height], "requires_review": True}
    if kind == "electric":
        from electric_meter import read_electric_meter

        return {**output, **read_electric_meter(image, region, meter_digits)}
    if line_mode:
        return {**output, **read_meter_line(image, region, meter_digits)}
    if kind == "meter":
        display, box = meter_display(image, region)
        return {**output, "box": box, "candidates": extract_meter(display, tessdata_dir)}
    box = pixel_box(region, width, height) if region is not None else None
    left, top = (0, 0) if box is None else box[:2]
    if box:
        image = image[top:box[3], left:box[2]]
    words = read_words(prepare(image, kind), tessdata_dir)
    rows = group_rows(words)
    output["words"] = words
    if kind == "table":
        output.update(extract_table(image, rows))
        extracted = [cell for row in output["rows"] for cell in row if cell is not None]
    else:
        output["fields"] = extract_receipt(rows)
        extracted = [candidate for group in output["fields"].values() for candidate in group]
    for item in words + extracted:
        x1, y1, x2, y2 = item["box"]
        item["box"] = [x1 + left, y1 + top, x2 + left, y2 + top]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["table", "receipt"])
    parser.add_argument("image", type=Path)
    parser.add_argument("--tessdata-dir", type=Path)
    args = parser.parse_args()
    try:
        result = recognize(args.image, args.kind, args.tessdata_dir)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
