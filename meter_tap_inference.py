"""Offline recognition of five mechanical wheels from one tap."""

from functools import lru_cache
from itertools import product
from pathlib import Path

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models"
CANDIDATE_DETECTORS = (
    "locator-whole.onnx",
    "locator-ult-early.onnx",
    "locator-toloka.onnx",
)
UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


class MeterModelError(RuntimeError):
    """The runtime or weights for the meter models could not be loaded."""


@lru_cache(maxsize=1)
def meter_runtime():
    try:
        import onnxruntime
    except (ImportError, OSError) as error:
        raise MeterModelError(
            "Не удалось загрузить ONNX Runtime. Установите зависимости из "
            "requirements.txt тем же Python, которым запускаете server.py. "
            "Подробности в окне сервера."
        ) from error
    return onnxruntime


@lru_cache(maxsize=9)
def net(name):
    rt = meter_runtime()
    options = rt.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    try:
        weights = (MODEL_DIR / name).read_bytes()
    except OSError as error:
        raise MeterModelError(
            f"Файл модели {name} недоступен. Распакуйте архив проекта целиком."
        ) from error
    try:
        return rt.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
    except Exception as error:
        raise MeterModelError(
            f"Не удалось открыть модель {name}. Проверьте установку зависимостей. "
            "Подробности в окне сервера."
        ) from error


def rectified(image, quad):
    transform = cv2.getPerspectiveTransform(
        np.float32(quad), np.float32([[0, 0], [479, 0], [479, 95], [0, 95]])
    )
    return cv2.warpPerspective(
        image, transform, (480, 96), borderMode=cv2.BORDER_REPLICATE
    )


def intersection(first, second):
    a = np.float32(first)
    b = np.float32(second)
    area, _ = cv2.intersectConvexConvex(a, b)
    return float(area / max(1e-4, cv2.contourArea(a) + cv2.contourArea(b) - area))


def candidates(
    net, image, tap, count, angles=(0, 45, -45, 135, -135, 180), anchor_last=False
):
    min_dim = min(image.shape[:2])
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    patches = []
    warps = []
    for extent in np.geomspace(0.033, 0.85, 17) * min_dim:
        for angle in angles:
            warp = cv2.getRotationMatrix2D(tuple(tap.astype(float)), angle, 64 / extent)
            warp[:, 2] += 32 - tap
            if anchor_last:
                warp[0, 2] += 8
            pix = cv2.warpAffine(rgb, warp, (64, 64), borderMode=cv2.BORDER_REPLICATE)
            gray = cv2.cvtColor(pix, cv2.COLOR_RGB2GRAY).astype(np.float32)
            pix = pix.astype(np.float32)
            red = (pix[:, :, 0] - (pix[:, :, 1] + pix[:, :, 2]) * 0.5) / 85
            patches.append(np.stack(((gray - gray.mean()) / (gray.std() + 10), red)))
            warps.append(warp)
    predictions = net.run(None, {"image": np.float32(patches)})[0]
    proposals = []
    for raw, warp in zip(predictions, warps):
        quad = raw[1:9].reshape(4, 2) * 64
        if not cv2.isContourConvex(quad) or cv2.contourArea(quad, oriented=True) < 12:
            continue
        dx = ((quad[1] - quad[0]) + (quad[2] - quad[3])) * 0.5
        dy = ((quad[3] - quad[0]) + (quad[2] - quad[1])) * 0.5
        width = np.linalg.norm(dx)
        height = np.linalg.norm(dy)
        if not 2.1 < width / max(height, 0.1) < 15.0:
            continue
        if not (quad.min() > -7 and quad.max() < 71):
            continue
        frac = float(np.clip(raw[9], count / (count + 4), 1))
        if anchor_last:
            anchor = quad.mean(0) + (frac * (1 - 0.5 / count) - 0.5) * dx
            error = np.linalg.norm(anchor - [40, 32])
        else:
            center = quad.mean(0) + (frac - 1) * 0.5 * dx
            error = np.linalg.norm(center - 32)
        if error > width * 0.32:
            continue
        points = cv2.transform(quad[None], cv2.invertAffineTransform(warp))[0]
        score = float(raw[0] - (0.24 if anchor_last else 0.16) * error)
        proposals.append((score, points, frac))
    return sorted(proposals, key=lambda x: x[0], reverse=True)


def align_order(first, second):
    offsets = [np.roll(second, k, axis=0) for k in (0, 2)]
    return min(offsets, key=lambda q: np.square(first - q).sum())


def consensus(proposals):
    output = []
    for score, quad, frac in proposals:
        near = []
        for other, shape, sep in proposals:
            if other < score - 3:
                continue
            if intersection(quad, shape) < 0.48:
                continue
            direct = align_order(quad, shape)
            if np.square(direct - shape).sum() > 1e-4:
                continue
            weight = np.exp(np.clip(other - score, -5, 2) * 0.45)
            near.append((weight, shape, sep))
        if not near:
            output.append((score, quad, frac))
            continue
        weight, shapes, parts = zip(*near)
        output.append(
            (
                score + 0.66 * np.log1p(len(near)),
                np.float32(np.average(shapes, weights=weight, axis=0)),
                float(np.average(parts, weights=weight)),
            )
        )
    return sorted(output, key=lambda p: p[0], reverse=True)


def unique(proposals, limit=8):
    selected = []
    for score, quad, part in proposals:
        duplicate = any(
            intersection(quad, other) > 0.86
            and np.square(quad - other).sum()
            < np.square(quad - np.roll(other, 2, axis=0)).sum()
            for _, other, _ in selected
        )
        if not duplicate:
            selected.append((score, quad, part))
        if len(selected) >= limit:
            break
    return selected


def softmax_logits(logits, temperature):
    z = logits / temperature
    z = z - z.max(axis=-1, keepdims=True)
    z = np.exp(z)
    return z / z.sum(axis=-1, keepdims=True)


def warp_crop(image, width, height, a, b, top, bottom):
    return cv2.warpAffine(
        image,
        np.float32(
            [
                [width / (b - a), 0, -width * a / (b - a)],
                [0, height / (bottom - top), -height * top / (bottom - top)],
            ]
        ),
        (width, height),
        borderMode=cv2.BORDER_REPLICATE,
    )


def beam(probabilities, width=8):
    current = [(0.0, ())]
    for wheel in probabilities:
        digits = np.argsort(wheel)[-width:]
        options = []
        for score, prefix in current:
            for digit in digits:
                options.append(
                    (score + np.log(max(wheel[digit], 1e-12)), prefix + (int(digit),))
                )
        current = sorted(options, reverse=True)[:width]
    return [reading for score, reading in current]


def hypotheses(probs, weights, extra):
    pool = set(extra)
    for layout in probs:
        pool.update(beam(layout, 5))
    # Include hypotheses from the marginal distribution across crop positions.
    pool.update(beam(np.einsum("l,ldk->dk", weights, probs), 8))
    values = []
    for digits in pool:
        likelihood = probs[:, np.arange(len(digits)), list(digits)].prod(axis=1)
        values.append((float(weights @ likelihood), "".join(map(str, digits))))
    return sorted(values, key=lambda item: (-item[0], item[1]))


def predict_positions(cells, contexts):
    def contrast(images):
        pixels = np.float32(images)
        bounds = np.percentile(pixels, [1, 99], axis=(1, 2)).astype(np.float32)
        lower, upper = bounds[:, :, None, None]
        return np.clip((pixels - lower) / np.maximum(upper - lower, 1), 0.0, 1.0)[
            :, None
        ]

    logits = net("external-wheels/wheels-v2.onnx").run(
        ["logits"], {"cells": contrast(cells), "context": contrast(contexts)}
    )[0]
    return softmax_logits(logits, 1.35)


def read_layout(gray, pitch, count, top, bottom, center_offset, cells, contexts):
    for index in range(count):
        center = pitch * (index + 0.5) + center_offset
        cells.append(
            warp_crop(
                gray, 32, 48, center - pitch * 0.5, center + pitch * 0.5, top, bottom
            )
        )
        contexts.append(
            warp_crop(gray, 64, 48, center - pitch, center + pitch, top, bottom)
        )


def quick_vision_quality(crops, count):
    cells, contexts = [], []
    for crop in crops:
        gray = crop.min(axis=2)
        h, w = gray.shape
        read_layout(gray, w / count, count, 0, h, 0, cells, contexts)
    positions = predict_positions(cells, contexts)
    digits = (
        np.roll(positions, 5, axis=-1).reshape(len(crops), count, 10, 10).sum(axis=-1)
    )
    confidence = digits.max(axis=-1)
    return 0.7 * confidence.mean(axis=-1) + 0.3 * confidence.min(axis=-1)


def model_probabilities(crop, count, fraction, span_search=False):
    gray = crop.min(axis=2)
    width = crop.shape[1]
    height = crop.shape[0]
    typical_pitch = width * fraction / count
    layouts = [
        (*layout, 0.0)
        for layout in product((0.0, -0.18, 0.18), (0.0, -0.10, 0.10), (1.0, 0.86))
    ]
    if span_search:
        layouts.extend(
            (dx, dy, 1.0, span)
            for dx, dy, span in product(
                (0.0, -0.20, 0.20), (0.0, -0.11, 0.11), (-0.09, 0.09)
            )
        )
    cells, contexts = [], []
    for dx, dy, vertical_scale, span in layouts:
        pitch = typical_pitch * (1 + span)
        top = height * (0.5 + dy - vertical_scale * 0.5)
        bottom = top + height * vertical_scale
        center_offset = 0.5 * count * (typical_pitch - pitch) + dx * pitch
        read_layout(gray, pitch, count, top, bottom, center_offset, cells, contexts)
    positions = predict_positions(cells, contexts).reshape(len(layouts), count, 100)
    nearest = (
        np.roll(positions, 5, axis=-1).reshape(len(layouts), count, 10, 10).sum(axis=-1)
    )
    flooring = positions.reshape(len(layouts), count, 10, 10).sum(axis=-1)
    probs = 0.82 * nearest + 0.18 * flooring
    confidence = probs.max(axis=2)
    strength = 0.77 * np.log(confidence + 0.00001).mean(axis=1) + 0.23 * np.log(
        confidence + 0.00001
    ).min(axis=1)
    prior = np.array(
        [
            np.exp(
                -0.60 * (abs(dx) / 0.18 + abs(dy) / 0.10)
                - 0.36 * (scale < 1)
                - 0.70 * (span != 0)
            )
            for dx, dy, scale, span in layouts
        ]
    )
    weights = prior * np.exp(6 * strength)
    return probs, weights / weights.sum()


def vision_suggestions(crop, count, fraction, span_search=False):
    probabilities, weights = model_probabilities(crop, count, fraction, span_search)
    ranked = hypotheses(probabilities, weights, [])
    displayed = [] if ranked[0][0] < 0.010 else [reading for _, reading in ranked[:3]]
    return {
        "candidates": displayed,
        "score": ranked[0][0],
        "ranked": [[s, v] for v, s in ranked[:12]],
    }


def read_marked_wheels(image, first, last, count):
    """Rectify the row using the centers of the first and last whole wheels."""
    pitch = (last - first) / (count - 1)
    normal = np.float32([-pitch[1], pitch[0]]) * 0.82
    start, end = first - 0.5 * pitch, last + 0.5 * pitch
    quad = np.float32([start - normal, end - normal, end + normal, start + normal])
    return vision_suggestions(rectified(image, quad), count, 1.0, span_search=True)[
        "candidates"
    ]


def whole_model_window(detector, image, tap, count, limit=3):
    angles = (0, 45, -45, 90, -90, 135, -135, 180)
    spans = candidates(detector, image, tap, count, angles=angles)
    ranked = consensus(spans[:36])
    selected = unique(ranked, 6)
    windows = [
        {"quad": quad, "crop": rectified(image, quad), "fraction": 1.0, "score": score}
        for score, quad, _ in selected
    ]
    if windows:
        qualities = quick_vision_quality([window["crop"] for window in windows], count)
        for window, quality in zip(windows, qualities):
            window["selection_score"] = window["score"] + 5.2 * quality
    return sorted(windows, key=lambda window: window["selection_score"], reverse=True)[
        :limit
    ]


def read_whole_windows(windows, decode):
    chosen = windows[0]
    baseline = decode(chosen["crop"], 1.0)
    if len(windows) == 1 or baseline["score"] > 0.60:
        scores = dict(baseline["ranked"][:3])
        return (
            chosen,
            baseline["candidates"],
            {guess: scores[guess] for guess in baseline["candidates"]},
        )
    votes, sources = {}, {}
    top_score = chosen["selection_score"]
    for window in windows:
        if window["selection_score"] < top_score - 2.7:
            continue
        result = decode(window["crop"], 1.0)
        if not result["candidates"]:
            continue
        prior = np.exp(0.26 * (window["selection_score"] - top_score))
        for reading, confidence in result["ranked"][:3]:
            score = prior * confidence
            votes[reading] = max(votes.get(reading, 0.0), score)
            if reading not in sources or sources[reading][0] < score:
                sources[reading] = (score, window)
    if not votes:
        return chosen, [], {}
    options = sorted(votes, key=votes.get, reverse=True)[:3]
    return sources[options[0]][1], options, {guess: votes[guess] for guess in options}


def red_wheels(crop):
    hue, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    red = ((hue < 20) | (hue > 160)) & (saturation > 90) & (value > 55)
    return red[12:85].mean(axis=0)


def offer_extended_reading(image, tap, window):
    quad = np.float32(window["quad"])
    to_unit = cv2.getPerspectiveTransform(quad, UNIT)
    point = cv2.perspectiveTransform(np.float32(tap).reshape(1, 1, 2), to_unit)[0, 0]
    if not (0.53 <= point[0] <= 0.91 and -0.06 <= point[1] <= 1.06):
        return None
    original = window["crop"]
    four = float(quick_vision_quality([original], 4)[0])
    five = float(quick_vision_quality([original], 5)[0])
    if four < five + 0.055:
        return None
    to_photo = cv2.getPerspectiveTransform(UNIT, quad)
    candidates = []
    for amount in (0.19, 0.26, 0.33):
        new_quad = UNIT.copy()
        new_quad[:, 0] *= 1 + amount
        projected = cv2.perspectiveTransform(new_quad[None], to_photo)[0]
        crop = rectified(image, projected)
        columns = red_wheels(crop)
        if (
            columns[-77:-12].mean() > 0.085
            and columns[-77:-12].mean() > columns[15:360].mean() + 0.045
        ):
            continue
        candidates.append(crop)
    if not candidates:
        return None
    strength = quick_vision_quality(candidates, 5)
    winner = int(strength.argmax())
    if strength[winner] < max(0.53, five + 0.04):
        return None
    result = vision_suggestions(candidates[winner], 5, 1.0)
    if not result["candidates"] or result["score"] < 0.06:
        return None
    return result["candidates"][0], result["score"]


def fuse_detectors(evidence, agreement=0.5):
    options = list(dict.fromkeys(reading for scores in evidence for reading in scores))
    weights = (1.0, agreement, 0.15)

    # Scores are products of five wheel probabilities from the same wheel reader.
    def score(reading):
        hits = sorted((scores.get(reading, 0.0) for scores in evidence), reverse=True)
        return sum(weight * hit for weight, hit in zip(weights, hits))

    return sorted(options, key=score, reverse=True)[:3]


def detect(image, tap, detector):
    windows = whole_model_window(net(detector), image, tap, 5)
    if not windows:
        return {}, None
    chosen, _, scores = read_whole_windows(
        windows, lambda crop, fraction: vision_suggestions(crop, 5, fraction)
    )
    if detector == "locator-toloka.onnx":
        rescue = offer_extended_reading(image, tap, windows[0])
        if rescue and rescue[0] not in scores:
            reading, confidence = rescue
            scores = {
                **scores,
                reading: min(
                    0.84 * confidence, 0.95 * max(scores.values(), default=confidence)
                ),
            }
    return scores, chosen["quad"]


def evidence_strength(scores):
    best = sorted(scores.values(), reverse=True)
    return best[0] if best else 0.0


def proposed_retry(image, tap, quads):
    h, w = image.shape[:2]
    limit = max(2.0, min(6.0, 0.008 * min(h, w)))
    if not quads:
        return np.float32([0.0, limit])
    tips = np.asarray(quads, dtype=np.float32)
    centers = tips.mean(axis=1)
    # Stay near the given tap and disregard centers from distant proposals.
    displacements = centers - tap
    near = displacements[np.linalg.norm(displacements, axis=1) < 3 * limit]
    if len(near):
        adjustment = np.median(near, axis=0)
        length = np.linalg.norm(adjustment)
        if length >= 1.4:
            return np.float32(adjustment * min(1.0, limit / length))
    across = (tips[:, 1] - tips[:, 0] + tips[:, 2] - tips[:, 3]) * 0.5
    axis = across[np.argmax(np.linalg.norm(across, axis=1))]
    if np.linalg.norm(axis) < 1.0:
        return np.float32([0.0, limit])
    normal = np.float32([-axis[1], axis[0]]) / np.linalg.norm(axis)
    return normal * limit


def read_jitter_evidence(image, tap, locations):
    first = [detect(image, tap, model) for model in CANDIDATE_DETECTORS]
    locations.extend((scores, quad) for scores, quad in first if quad is not None)
    primary = [scores for scores, _ in first]
    leading = [max(scores, key=scores.get) for scores in primary if scores]
    unchanged = (
        len(leading) >= 2
        and len(set(leading)) == 1
        and max(map(evidence_strength, primary)) >= 0.42
    )
    retry = []
    if not unchanged:
        shift = proposed_retry(
            image, tap, [quad for _, quad in first if quad is not None]
        )
        h, w = image.shape[:2]
        for offset, detector in (
            (shift, "locator-toloka.onnx"),
            (-shift, "locator-ult-early.onnx"),
        ):
            point = np.clip(tap + offset, 0, np.float32([w - 1, h - 1]))
            scores, quad = detect(image, point, detector)
            retry.append(scores)
            if quad is not None:
                locations.append((scores, quad))
    return primary, retry


def rank_jitter(primary, retry, weight=0.9):
    baseline = fuse_detectors(primary)
    if not retry:
        return baseline
    main = {reading for scores in primary for reading in scores}
    options = dict.fromkeys(
        [
            *(reading for scores in primary for reading in scores),
            *(reading for scores in retry for reading in scores),
        ]
    )

    def score(reading):
        ranked = sorted((scores.get(reading, 0.0) for scores in primary), reverse=True)
        earlier = sum(value * factor for value, factor in zip(ranked, (1.0, 0.5, 0.15)))
        other = sorted((scores.get(reading, 0.0) for scores in retry), reverse=True)
        later = weight * (other[0] + 0.5 * other[1])
        return max(earlier, later) + (0.38 if reading in main else 0.0) * min(
            earlier, later
        )

    ranked = sorted(options, key=score, reverse=True)[:3]
    if len(baseline) == 3:
        # Use the nearby readings to reorder a complete shortlist without dropping options.
        ranked = [reading for reading in ranked if reading in baseline]
    return list(dict.fromkeys([*ranked, *baseline]))[:3]


def read_meter_tap(image, position):
    """Return up to three readings after one normalized tap within the digit row."""
    position = np.asarray(position, dtype=np.float32)
    if (
        position.shape != (2,)
        or not np.isfinite(position).all()
        or ((position < 0) | (position > 1)).any()
    ):
        raise ValueError("Tap must be a normalized point inside the photo")
    h, w = image.shape[:2]
    size = np.float32([max(w - 1, 1), max(h - 1, 1)])
    locations = []
    primary, retry = read_jitter_evidence(image, position * size, locations)
    readings = rank_jitter(primary, retry)
    if retry:
        from meter_window_refinement import refine_readings

        readings, refined_quad = refine_readings(image, position * size, readings)
        if refined_quad is not None and readings and not any(
            scores.get(readings[0], 0.0) > 0.0 for scores, _ in locations
        ):
            locations.append(({readings[0]: 1.0}, refined_quad))
    line = None
    if readings and locations:
        best, quad = max(locations, key=lambda item: item[0].get(readings[0], 0.0))
        if best.get(readings[0], 0.0) > 0.0:
            left = (quad[0] + quad[3]) * 0.5
            right = (quad[1] + quad[2]) * 0.5
            line = np.clip(
                np.float32([left + 0.1 * (right - left), right - 0.1 * (right - left)])
                / size,
                0,
                1,
            ).tolist()
    return {"candidates": readings, "line": line}
