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


@lru_cache(maxsize=1)
def model_weights():
    with np.load(Path(__file__).with_name("meter_weights.npz")) as data:
        return data["w"], data["b"], data["v"], data["a"]


def classify_row(image, first, last, digits):
    hidden_weights, hidden_bias, output_weights, output_bias = model_weights()
    features = wheel_features(wheel_crops(image, first, last, digits))
    hidden = np.maximum(features @ hidden_weights + hidden_bias, 0)
    logits = hidden @ output_weights + output_bias
    wheel_scores = logits.reshape(-1, digits, 10).mean(axis=0)
    return "".join(map(str, wheel_scores.argmax(axis=1)))
