"""Locate and read electricity-meter registers using a single tap."""

import re
from functools import lru_cache
from itertools import product

import cv2
import numpy as np

from meter_tap_inference import (
    UNIT,
    align_order,
    hypotheses,
    intersection,
    model_probabilities,
    net,
    rectified,
    softmax_logits,
    warp_crop,
)

COUNTS = (4, 5, 6)
DISPLAY_COUNTS = (2, 3, *COUNTS)
LAYOUTS = tuple(
    product((0.0, -0.24, 0.24), (0.0, -0.14, 0.14), (1.0, 0.80), (0.0, -0.10, 0.10))
)
LAYOUT_WEIGHTS = np.exp(
    np.float32(
        [
            -0.6 * abs(dx) / 0.24
            - 0.6 * abs(dy) / 0.14
            - 0.28 * (height < 1)
            - 0.52 * (span != 0)
            for dx, dy, height, span in LAYOUTS
        ]
    )
)


def locate_patches(image, tap):
    h, w = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    patches, matrices = [], []
    for extent in np.geomspace(0.038, 1.40, 20) * min(w, h):
        for angle in range(0, 360, 30):
            matrix = cv2.getRotationMatrix2D(tuple(map(float, tap)), angle, 64 / extent)
            matrix[:, 2] += 32 - tap
            strip = cv2.warpAffine(
                rgb, matrix, (64, 64), borderMode=cv2.BORDER_REPLICATE
            )
            gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY).astype(np.float32)
            red, green, blue = cv2.split(strip.astype(np.float32))
            patches.append(
                np.stack(
                    (
                        (gray - gray.mean()) / (gray.std() + 10),
                        (red - (green + blue) * 0.5) / 85,
                    )
                )
            )
            matrices.append(matrix)
    return np.float32(patches), matrices


def projected_windows(output, matrices, min_aspect=1.85, max_margin=0.43):
    for raw, matrix in zip(output, matrices):
        q = raw[1:9].reshape(4, 2) * 64
        if not cv2.isContourConvex(q) or cv2.contourArea(q, oriented=True) < 14:
            continue
        width = np.linalg.norm((q[1] - q[0] + q[2] - q[3]) * 0.5)
        height = np.linalg.norm((q[3] - q[0] + q[2] - q[1]) * 0.5)
        margin = np.linalg.norm(q.mean(axis=0) - 32)
        if not (
            15 < width < 63
            and min_aspect * height < width < 16 * height
            and margin < max_margin * width
        ):
            continue
        if q.min() < -6 or q.max() > 70:
            continue
        quad = cv2.transform(q[None], cv2.invertAffineTransform(matrix))[0]
        yield float(raw[0] - 0.16 * margin), quad, raw


def proposals(patches, matrices, model):
    output = net(model).run(None, {"image": patches})[0]
    found = []
    for score, quad, raw in projected_windows(output, matrices):
        count = softmax_logits(raw[10:13], 1.15)
        lcd = 1 / (1 + np.exp(-np.clip(raw[13], -15.0, 15.0)))
        found.append((score, quad, count, float(lcd)))
    return sorted(found, key=lambda item: item[0], reverse=True)


def cluster(found):
    groups = []
    for result in found[:56]:
        _, quad, _, _ = result
        for group in groups:
            anchor = group[0][1]
            if (
                intersection(quad, anchor) >= 0.57
                and np.square(align_order(anchor, quad) - quad).sum() < 1e-4
            ):
                group.append(result)
                break
        else:
            groups.append([result])
    ranked = []
    for group in groups:
        first = group[0][0]
        weights = np.exp([0.55 * (score - first) for score, _, _, _ in group])
        score = first + 0.55 * np.log1p(len(group))
        quad = np.float32(
            np.average([q for _, q, _, _ in group], axis=0, weights=weights)
        )
        count = np.average([prior for _, _, prior, _ in group], axis=0, weights=weights)
        lcd = float(np.average([prior for *_, prior in group], weights=weights))
        ranked.append((float(score), quad, count, lcd))
    return sorted(ranked, key=lambda item: item[0], reverse=True)


def lcd_probabilities(crop, count):
    gray = crop.min(axis=2)
    base_pitch = gray.shape[1] / count
    height = gray.shape[0]
    cells = []
    for dx, dy, scale, span in LAYOUTS:
        pitch = base_pitch * (1 + span)
        top = height * (0.5 + dy - 0.5 * scale)
        for i in range(count):
            center = gray.shape[1] * 0.5 + pitch * (i + 0.5 + dx - count * 0.5)
            cells.append(
                warp_crop(
                    gray,
                    32,
                    48,
                    center - pitch * 0.5,
                    center + pitch * 0.5,
                    top,
                    top + height * scale,
                )
            )
    predictions = net("electric-lcd-digits.onnx").run(
        None, {"cells": np.float32(cells)[:, None]}
    )[0]
    return softmax_logits(predictions, 1.15).reshape(len(LAYOUTS), count, 10)


def read_display(crop, count):
    probs = lcd_probabilities(crop, count)
    confidence = np.log(probs.max(axis=-1) + 1e-6)
    quality = 0.8 * confidence.mean(axis=1) + 0.2 * confidence.min(axis=1)
    weights = LAYOUT_WEIGHTS * np.exp(7 * quality)
    return hypotheses(probs, weights / weights.sum(), [])[:4]


def read_wheels(crop, count):
    probs, weights = model_probabilities(crop, count, 1.0, span_search=True)
    return hypotheses(probs, weights, [])[:4]


@lru_cache(maxsize=1)
def text_reader():
    model = net("paddleocr/ppocr-v4-rec.onnx")
    characters = [
        "",
        *model.get_modelmeta().custom_metadata_map["character"].splitlines(),
        " ",
    ]
    return model, characters


def read_strips(strips):
    model, characters = text_reader()
    images = np.zeros((len(strips), 3, 48, 320), dtype=np.float32)
    for index, strip in enumerate(strips):
        pixels = cv2.resize(strip, (240, 48)).transpose(2, 0, 1)
        images[index, :, :, :240] = pixels / 127.5 - 1
    for first in range(0, len(strips), 12):
        logits = model.run(
            None, {model.get_inputs()[0].name: images[first : first + 12]}
        )[0]
        for sequence in logits:
            ids = sequence.argmax(axis=1)
            used = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
            text = "".join(characters[index] for index in ids[used]).strip()
            confidence = float(sequence.max(axis=1)[used].mean()) if used.any() else 0.0
            yield text, confidence


def display_windows(image, windows):
    # Test small edge adjustments because a clipped LCD glyph can disappear entirely.
    edges = (
        (0.0, 0.0, 0.0),
        (-0.13, 0.0, 0.0),
        (0.0, 0.17, 0.0),
        (-0.10, 0.14, 0.0),
        (0.12, 0.14, 0.0),
        (-0.10, -0.08, 0.0),
        (0.16, 0.14, 0.14),
        (0.0, 0.0, 0.16),
    )
    crops, sources = [], []
    for detection, quad, prior, lcd in windows:
        transform = cv2.getPerspectiveTransform(UNIT, quad)
        for left, right, top in edges:
            box = UNIT.copy()
            box[:, 0] = left + (1 + right - left) * box[:, 0]
            box[:, 1] = top + (1 - top) * box[:, 1]
            adjusted = cv2.perspectiveTransform(box[None], transform)[0]
            crops.append(rectified(image, adjusted))
            sources.append(
                (detection, adjusted, prior, lcd, abs(left) + abs(right) + top)
            )
    return crops, sources


def area_between(quad, left, right, top=0.0, bottom=1.0):
    box = np.float32([[left, top], [right, top], [right, bottom], [left, bottom]])
    return cv2.perspectiveTransform(box[None], cv2.getPerspectiveTransform(UNIT, quad))[
        0
    ]


def split_display_text(text, separator, decimal, integer_crop):
    match = re.fullmatch(
        r"(?:(?:[ТT][1-4]|1[.]8[.][0-4])[\s–-]+)?([0-9]{2,9})(?:[.,]([0-9]{1,3}))?",
        text,
    )
    if not match:
        return None
    integer, fraction = match.groups()
    if fraction or decimal <= 1.0 or integer_crop:
        if len(integer) in DISPLAY_COUNTS:
            return integer, fraction, 0.88 if fraction and not integer_crop else 0.43
        return None
    # A dim decimal point can be lost by OCR even though its position is visible to the locator.
    estimate = (len(integer) + 0.25) * separator - 0.10
    count = round(estimate)
    if (
        count in DISPLAY_COUNTS
        and 1 <= len(integer) - count <= 3
        and abs(count - estimate) <= 0.32
    ):
        return integer[:count], integer[count:], 0.32
    return None


def whole_display_readings(image, tap, patches, matrices, forced_count):
    output = net("electric-lcd-window.onnx").run(None, {"image": patches})[0]
    proposals = [
        (score, quad, raw[9:11], 1.0)
        for score, quad, raw in projected_windows(
            output, matrices, min_aspect=1.24, max_margin=0.62
        )
    ]
    windows = cluster(sorted(proposals, key=lambda r: -r[0]))
    if not windows or windows[0][0] < 1.3:
        return {}
    strongest = windows[0][0]
    crops, sources = [], []
    layouts = (
        (0.0, 1.0, 0.0, 1.0),
        (-0.07, 1.08, 0.0, 1.0),
        (0.05, 1.05, 0.08, 0.99),
        (-0.04, 1.05, -0.13, 1.13),
        (-0.08, 1.0, 0.05, 1.04),
        (0.02, 1.04, -0.07, 1.0),
    )
    for index, (detection, quad, (separator, decimal), _) in enumerate(windows[:7]):
        if detection < max(0.7, strongest - 4.0):
            continue
        for left, right, top, bottom in layouts if index < 4 else layouts[:2]:
            new_quad = area_between(quad, left, right, top, bottom)
            crops.append(rectified(image, new_quad))
            penalty = abs(left) + abs(right - 1) + abs(top) + abs(bottom - 1)
            sources.append(
                (
                    detection,
                    new_quad,
                    (separator - left) / (right - left),
                    decimal,
                    penalty,
                    False,
                )
            )
        if index < 3 and 0.36 < separator < 0.92:
            for left, offset in ((0.0, 0.0), (-0.04, 0.03), (0.025, -0.03)):
                integer_quad = area_between(quad, left, separator + offset)
                crops.append(rectified(image, integer_quad))
                sources.append(
                    (
                        detection,
                        integer_quad,
                        1.0,
                        decimal,
                        abs(left) + abs(offset),
                        True,
                    )
                )
    results = {}
    for (text, confidence), source in zip(read_strips(crops), sources):
        detection, quad, separator, decimal, penalty, integer_crop = source
        if confidence < 0.75:
            continue
        reading = split_display_text(text, separator, decimal, integer_crop)
        if reading is None:
            continue
        integer, fraction, strength = reading
        count = len(integer)
        if forced_count is not None and count != forced_count:
            continue
        ratio = (
            count / (count + len(fraction) + 0.25)
            if fraction and not integer_crop
            else 1.0
        )
        int_quad = area_between(quad, 0.0, ratio)
        dest = cv2.perspectiveTransform(
            np.float32(tap)[None, None], cv2.getPerspectiveTransform(int_quad, UNIT)
        )[0, 0]
        if not (-0.07 <= dest[0] <= 1.07 and -0.36 <= dest[1] <= 1.36):
            continue
        geometry = np.exp(0.15 * (detection - strongest) - 1.1 * penalty)
        boundary = np.exp(-1.8 * abs(ratio - np.clip(separator, 0.33, 1.0)))
        lcd_support = 1 / (1 + np.exp(-np.clip(detection - 1.3, -14, 14)))
        score = strength * confidence**4 * geometry * boundary * lcd_support
        key = int(integer)
        if score > results.get(key, (0, None, None))[0]:
            results[key] = (score, integer, int_quad)
    return results


def scan_display(image, tap, forced_count):
    crops, quads = [], []
    for width in np.geomspace(0.06, 0.72, 13) * min(image.shape[:2]):
        for aspect, tap_fraction in (
            (2.6, 0.35),
            (3.6, 0.35),
            (3.0, 0.30),
            (3.0, 0.42),
        ):
            half_height = width / (2 * aspect)
            left = -width * tap_fraction
            right = left + width
            quad = tap + np.float32(
                [
                    [left, -half_height],
                    [right, -half_height],
                    [right, half_height],
                    [left, half_height],
                ]
            )
            crops.append(rectified(image, quad))
            quads.append(quad)
    matches = {}
    for quad, (text, confidence) in zip(quads, read_strips(crops)):
        match = re.fullmatch(r"([0-9]{2,6})[.,]([0-9]{1,3})", text)
        if confidence < 0.80 or not match:
            continue
        integer, fraction = match.groups()
        if forced_count is not None and len(integer) != forced_count:
            continue
        ratio = len(integer) / (len(integer) + len(fraction) + 0.25)
        matches.setdefault(int(integer), []).append(
            (confidence, integer, area_between(quad, 0.0, ratio))
        )
    results = {}
    for key, items in matches.items():
        if len(items) < 2:
            continue
        best = max(items, key=lambda item: item[0])
        score = 0.70 * best[0] ** 4 * min(1.0, len(items) / 5)
        results[key] = (score, best[1], best[2])
    return results


def display_rankings(image, tap, patches, matrices, forced_count):
    evidence = whole_display_readings(image, tap, patches, matrices, forced_count)
    if max((item[0] for item in evidence.values()), default=0.0) < 0.62:
        merge_readings(evidence, scan_display(image, tap, forced_count))
    return sorted(evidence.values(), key=lambda item: -item[0])


def combine_options(legacy, display):
    if not display:
        return legacy[:3]
    confidence, reading, quad = display[0]
    suggestion = (reading, quad)
    if not legacy:
        return [(reading, quad) for _, reading, quad in display[:3]]
    if confidence < 0.12 or int(reading) == int(legacy[0][0]):
        return legacy[:3]
    # Keep the primary legacy reading available when the complete LCD row is interpreted differently.
    ranked = (
        [suggestion, *legacy]
        if confidence >= 0.52
        else [legacy[0], suggestion, *legacy[1:]]
    )
    choices = {}
    for value, source in ranked:
        choices.setdefault(int(value), (value, source))
    return list(choices.values())[:3]


def merge_readings(readings, other):
    for key, (score, reading, quad) in other.items():
        if key in readings:
            previous, value, source = readings[key]
            readings[key] = (
                max(score, previous) + 0.50 * min(score, previous),
                value if previous > score else reading,
                source if previous > score else quad,
            )
        else:
            readings[key] = (score, reading, quad)


def meter_results(image, tap, forced_count=None):
    patches, matrices = locate_patches(image, tap)
    display = display_rankings(image, tap, patches, matrices, forced_count)
    if forced_count in (2, 3):
        options = combine_options([], display)
        return [value for value, _ in options], options[0][1] if options else None
    windows = []
    for model in ("electric-locator-base.onnx", "electric-locator.onnx"):
        ranked = cluster(proposals(patches, matrices, model))
        if not ranked:
            continue
        strongest = ranked[0][0]
        windows.extend(
            (detection - strongest, quad, prior, lcd)
            for detection, quad, prior, lcd in ranked[:4]
            if detection >= strongest - 4.6
        )
    readings = {}
    sizes = (forced_count,) if forced_count is not None else COUNTS
    strips, sources = display_windows(image, windows)
    text_results = {}
    for (text, confidence), (detection, quad, prior, lcd, shift) in zip(
        read_strips(strips), sources
    ):
        match = re.fullmatch(r"(?:[1-4][-–_] *)?([0-9]{4,6})(?:[.,][0-9]{0,3})?", text)
        if not match or confidence < 0.74:
            continue
        reading = match[1]
        if len(reading) not in sizes:
            continue
        count_weight = (
            1.0 if forced_count else (0.32 + 0.68 * prior[len(reading) - 4]) ** 0.55
        )
        score = (
            (0.26 + 0.30 * lcd)
            * confidence**5
            * np.exp(0.17 * detection - 0.65 * shift)
            * count_weight
        )
        key = int(reading)
        if score > text_results.get(key, (0, None, None))[0]:
            text_results[key] = (score, reading, quad)

    for detection, quad, prior, lcd in windows:
        crop = rectified(image, quad)
        geometry = np.exp(0.25 * detection)
        for count in sizes:
            count_weight = (
                1.0
                if forced_count is not None
                else (0.12 + 0.88 * prior[count - 4]) ** 0.82
            )
            readers = ((read_wheels, 1 - lcd), (read_display, lcd))
            for reader, style in readers:
                if style < 0.32:
                    continue
                for confidence, reading in reader(crop, count):
                    score = (
                        confidence ** (5 / count)
                        * geometry
                        * count_weight
                        * (0.20 + 0.80 * style)
                    )
                    key = int(reading)
                    if score > readings.get(key, (0, None, None))[0]:
                        readings[key] = (score, reading, quad)
    merge_readings(readings, text_results)
    ranked = sorted(readings.values(), key=lambda item: -item[0])
    legacy = [(reading, quad) for score, reading, quad in ranked[:3] if score >= 0.008]
    options = combine_options(legacy, display)
    return [value for value, _ in options], options[0][1] if options else None


def read_electric_meter(image, position, digits=None):
    point = np.asarray(position, dtype=np.float32)
    if (
        point.shape != (2,)
        or not np.isfinite(point).all()
        or ((point < 0) | (point > 1)).any()
    ):
        raise ValueError("Коснитесь ряда цифр на фото.")
    if digits is not None and digits not in DISPLAY_COUNTS:
        raise ValueError("Укажите от 2 до 6 целых разрядов.")
    h, w = image.shape[:2]
    scale = np.float32([max(1, w - 1), max(1, h - 1)])
    options, quad = meter_results(image, point * scale, digits)
    line = None
    if quad is not None:
        left = (quad[0] + quad[3]) * 0.5
        right = (quad[1] + quad[2]) * 0.5
        inset = (right - left) * (0.5 / len(options[0]))
        line = np.clip(np.float32([left + inset, right - inset]) / scale, 0, 1).tolist()
    return {"candidates": options, "line": line, "unit": "кВт·ч"}
