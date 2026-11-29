"""Classify whole digits on a row of mechanical meter wheels."""

from functools import lru_cache
from itertools import product
from pathlib import Path

import cv2
import numpy as np

CELL_WIDTH = 20
CELL_HEIGHT = 32
WINDOWS = tuple(product((0.32, 0.39, 0.46), (0.52, 0.63, 0.74),
                        (-0.2, -0.1, 0, 0.1, 0.2)))


def wheel_crops(image, first, last, digits, windows=WINDOWS):
    step = (last - first) / (digits - 1)
    normal = np.float32([-step[1], step[0]])
    target = np.float32([[0, 0], [CELL_WIDTH - 1, 0],
                         [CELL_WIDTH - 1, CELL_HEIGHT - 1], [0, CELL_HEIGHT - 1]])
    for width, height, shift in windows:
        horizontal = step * width
        vertical = normal * height
        offset = normal * shift
        for center in np.linspace(first + offset, last + offset, digits):
            box = np.float32([
                center - horizontal - vertical, center + horizontal - vertical,
                center + horizontal + vertical, center - horizontal + vertical,
            ])
            transform = cv2.getPerspectiveTransform(box, target)
            yield cv2.warpPerspective(image, transform, (CELL_WIDTH, CELL_HEIGHT),
                                      borderMode=cv2.BORDER_REPLICATE)


def wheel_features(cells):
    contrast = cv2.createCLAHE(2, (4, 4))
    features = []
    for cell in cells:
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY) if cell.ndim == 3 else cell
        gray = contrast.apply(gray)
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        magnitude, angle = cv2.cartToPolar(dx, dy, angleInDegrees=True)
        bins = (angle % 180 / 20).astype(np.int32)
        orientation = magnitude[..., None] * (bins[..., None] == np.arange(9))
        blocks = cv2.resize(orientation, (5, 8), interpolation=cv2.INTER_AREA)
        vector = blocks.transpose(2, 0, 1).ravel()
        vector /= np.linalg.norm(vector) + 1e-6
        pixels = cv2.resize(gray, (10, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        detail = pixels - cv2.GaussianBlur(pixels, (0, 0), 1.6)
        detail /= np.linalg.norm(detail) + 1e-6
        features.append(np.concatenate([vector, detail.ravel() * 0.85]))
    return np.float32(features)


@lru_cache(maxsize=4)
def load_weights(filename):
    with np.load(Path(__file__).with_name(filename)) as data:
        return tuple(data[key] for key in data.files)


def locate_row(image, point, digits):
    """Estimate the whole-wheel endpoints and recenter the crop on the row."""
    for _ in range(3):
        points = estimate_row(image, point, digits)
        # Damping prevents the estimated midpoint from oscillating on either
        # side of a row when the crop moves by a fraction of a wheel.
        point = (point + points.mean(axis=0)) * 0.5
    return estimate_row(image, point, digits)


def estimate_row(image, point, digits):
    radius = min(image.shape[:2]) * 0.48
    x, y = point
    source = np.float32([
        [x - radius, y - radius], [x + radius, y - radius],
        [x + radius, y + radius], [x - radius, y + radius],
    ])
    target = np.float32([[0, 0], [63, 0], [63, 39], [0, 39]])
    transform = cv2.getPerspectiveTransform(source, target)
    crop = cv2.warpPerspective(image, transform, (64, 40),
                               borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    normalized = (gray - gray.mean()) / (gray.std() + 1)
    detail = normalized - cv2.GaussianBlur(normalized, (0, 0), 1)
    detail /= detail.std() + 0.05
    pixels = cv2.resize(normalized, (40, 26), interpolation=cv2.INTER_AREA)
    edges = cv2.resize(detail, (40, 26), interpolation=cv2.INTER_AREA)
    features = np.float32(np.r_[pixels.ravel() * 0.055, edges.ravel() * 0.044,
                                (digits - 5) * 0.3])
    w1, b1, w2, b2, w3, b3 = load_weights("meter_tap.npz")
    hidden = np.maximum(features @ w1 + b1, 0)
    hidden = np.maximum(hidden @ w2 + b2, 0)
    return point + (hidden @ w3 + b3).reshape(2, 2) * radius


def alignment_features(image, first, last, digits):
    step = (last - first) / (digits - 1)
    normal = np.float32([-step[1], step[0]])
    start = first - step * 1.05
    end = last + step * 1.05
    height = normal * 1.2
    source = np.float32([start - height, end - height, end + height, start + height])
    target = np.float32([[0, 0], [95, 0], [95, 27], [0, 27]])
    transform = cv2.getPerspectiveTransform(source, target)
    strip = cv2.warpPerspective(image, transform, (96, 28), borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    pixels = cv2.resize(gray, (64, 14), interpolation=cv2.INTER_AREA).astype(np.float32)
    normalized = (pixels - pixels.mean()) / (pixels.std() + 1)
    detail = pixels - cv2.GaussianBlur(pixels, (0, 0), 1.1)
    detail /= detail.std() + 1
    return np.concatenate((normalized.ravel(), detail.ravel())) * np.float32(0.055)


def refine_line(image, first, last, digits, weights):
    step = (last - first) / (digits - 1)
    normal = np.float32([-step[1], step[0]])
    w1, b1, w2, b2, w3, b3 = weights
    features = alignment_features(image, first, last, digits)
    hidden = np.maximum(features @ w1 + b1, 0)
    hidden = np.maximum(hidden @ w2 + b2, 0)
    shifts = (hidden @ w3 + b3).reshape(2, 2)
    points = np.float32([first, last])
    return points + shifts[:, :1] * step + shifts[:, 1:] * normal


def row_features(image, first, last, digits):
    features = wheel_features(wheel_crops(image, first, last, digits))
    return features.reshape(-1, digits, features.shape[-1])


def wheel_scores(features):
    hidden_weights, hidden_bias, output_weights, output_bias = load_weights("meter_weights.npz")
    hidden = np.maximum(features @ hidden_weights + hidden_bias, 0)
    return (hidden @ output_weights + output_bias).mean(axis=0)


def row_evidence(image, first, last, digits):
    features = row_features(image, first, last, digits)
    scores = wheel_scores(features)
    centers, center_norms, coefficients = load_weights("meter_glyphs.npz")
    descriptors = features.mean(axis=0)
    distances = ((descriptors ** 2).sum(axis=1, keepdims=True) + center_norms
                 - 2 * (descriptors @ centers.T))
    # Local corrections decay as the wheel crop differs from the training examples.
    similarity = np.exp(-24 * np.maximum(distances, 0))
    scores += similarity @ coefficients
    ranked = np.sort(scores, axis=1)
    # Use the weakest wheel to compare the two interpretations of the line.
    margin = float((ranked[:, -1] - ranked[:, -2]).min())
    return scores, margin


def score_row(image, first, last, digits):
    scores, margin = row_evidence(image, first, last, digits)
    return "".join(map(str, scores.argmax(axis=1))), margin


def aligned_line(image, first, last, digits):
    weights = load_weights("meter_alignment.npz")
    step = (last - first) / (digits - 1)
    normal = np.float32([-step[1], step[0]])
    nearby_lines = (
        step * x + normal * y
        for x, y in product((-0.075, 0, 0.075), repeat=2)
    )
    # Average the geometrical corrections so a one-pixel shift does not
    # move the final crop abruptly to a different wheel.
    return np.mean([
        refine_line(image, first + delta, last + delta, digits, weights)
        for delta in nearby_lines
    ], axis=0)


def best_row_evidence(image, first, last, digits):
    direct, margin = row_evidence(image, first, last, digits)
    if digits in {4, 5, 6}:
        start, end = aligned_line(image, first, last, digits)
        if end[0] > start[0]:
            scores, confidence = row_evidence(image, start, end, digits)
            if confidence >= margin - 0.15:
                return scores, (start, end)
    return direct, (first, last)


def classify_row(image, first, last, digits):
    scores, points = best_row_evidence(image, first, last, digits)
    return "".join(map(str, scores.argmax(axis=1))), points


def classify_row_candidates(image, first, last, digits):
    scores, points = best_row_evidence(image, first, last, digits)
    ranked = np.argsort(-scores, axis=1, kind="stable")[:, :3]
    best = ranked[:, 0]
    reading = "".join(map(str, best))
    alternatives = np.take_along_axis(scores, ranked[:, 1:], axis=1)
    costs = scores[np.arange(digits), best, None] - alternatives
    candidates = [reading]
    for flat_index in costs.ravel().argsort(kind="stable")[:2]:
        digit, alternative = divmod(int(flat_index), 2)
        replacement = str(ranked[digit, alternative + 1])
        candidates.append(reading[:digit] + replacement + reading[digit + 1:])
    return candidates, points
