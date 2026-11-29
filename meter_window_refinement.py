"""Recheck the water register when the detectors disagree."""

import cv2
import numpy as np

from meter_tap_inference import (
    CANDIDATE_DETECTORS,
    candidates,
    consensus,
    net,
    quick_vision_quality,
    rectified,
    unique,
    vision_suggestions,
)

UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
# A few residual pitch, translation and tilt changes around the detector proposal.
LAYOUTS = (
    (0.0, 0.0, 0.0, 0.0, 0.0),
    (-0.07, 0.0, 0.0, 0.0, 0.045),
    (0.07, 0.0, 0.0, 0.0, 0.045),
    (0.0, -0.14, 0.0, 0.0, 0.045),
    (0.0, 0.14, 0.0, 0.0, 0.045),
    (0.0, 0.0, -0.12, 0.0, 0.055),
    (0.0, 0.0, 0.12, 0.0, 0.055),
    (-0.045, 0.0, 0.09, 0.0, 0.065),
    (0.045, 0.0, 0.09, 0.0, 0.065),
    (0.0, 0.0, 0.0, -0.13, 0.055),
    (0.0, 0.0, 0.0, 0.13, 0.055),
)


def refine(image, windows, count=5):
    images, quads, penalties, ranges = [], [], [], []
    for window in windows:
        transform = cv2.getPerspectiveTransform(UNIT, np.float32(window["quad"]))
        start = len(images)
        for dx, dy, dw, tilt, penalty in LAYOUTS:
            box = UNIT.copy()
            box[:, 0] = (box[:, 0] - 0.5) * (1 + dw) + 0.5 + dx
            box[:, 1] += dy + np.float32([-tilt, tilt, tilt, -tilt])
            projected = cv2.perspectiveTransform(box[None], transform)[0]
            crop = window["crop"] if penalty == 0 else rectified(image, projected)
            images.append(crop)
            quads.append(projected)
            penalties.append(penalty)
        ranges.append(slice(start, len(images)))
    if not images:
        return []
    quality = quick_vision_quality(images, count) - np.float32(penalties)
    refined = []
    for window, interval in zip(windows, ranges):
        j = int(np.argmax(quality[interval])) + interval.start
        improvement = float(quality[j] - quality[interval.start])
        if improvement < 0.045:
            refined.append(window)
        else:
            refined.append(
                {
                    **window,
                    "crop": images[j],
                    "quad": quads[j],
                    "selection_score": window["selection_score"] + 1.2 * improvement,
                }
            )
    return refined


def local_windows(image, tap):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(
        lab[:, :, 0]
    )
    alternate = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    windows = []
    for detector, sampling in zip(CANDIDATE_DETECTORS[1:], (alternate, image)):
        proposals = candidates(
            net(detector), sampling, tap, 5, angles=tuple(np.arange(16) * 22.5)
        )
        ranked = unique(consensus(proposals[:40]), limit=5)
        windows.extend(
            {"quad": quad, "crop": rectified(image, quad), "selection_score": score}
            for score, quad, _ in ranked
        )
    if not windows:
        return []
    rects = quick_vision_quality([row["crop"] for row in windows], 5)
    for window, value in zip(windows, rects):
        window["selection_score"] += 5.0 * value
    selected = sorted(windows, key=lambda row: row["selection_score"], reverse=True)[:4]
    return refine(image, selected)


def refine_readings(image, tap, previous_options):
    readings = []
    for crop in local_windows(image, tap):
        result = vision_suggestions(crop["crop"], 5, 1.0)
        if not result["candidates"]:
            continue
        readings.append(
            (
                result["score"],
                crop["selection_score"],
                result["candidates"][0],
                crop["quad"],
            )
        )
    if not readings:
        return previous_options, None
    top = max(readings, key=lambda r: r[1])
    best = max(readings, key=lambda r: r[0] * np.exp(0.25 * (r[1] - top[1])))
    if best[0] < 0.13:
        return previous_options, None
    # Rescue candidates fill the last slot; retain the two primary choices.
    options = list(
        dict.fromkeys([*previous_options[:2], best[2], *previous_options[2:]])
    )[:3]
    return options, best[3]
