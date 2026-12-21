"""Non-ML 3x3 color recognition for grid-aligned face photos.

The mobile capture UI asks the user to put the physical face over a square
3x3 guide. The recognizer locates the bright/saturated cube component, samples
eight points around each sticker center (avoiding center logos and seams), and
votes each sample into the standard U/R/F/D/L/B palette using HSV rules.
"""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageOps

from vision.inference import analyze_image_quality, rotate_image_clockwise


LABELS = "URFDLB"


def _locate_face(image: Image.Image) -> tuple[tuple[int, int, int, int] | None, float]:
    """Locate the largest central colored/bright component."""
    rgb = np.asarray(image, dtype=np.uint8)
    height, width = rgb.shape[:2]
    scale = min(1.0, 1024.0 / max(width, height))
    if scale < 1.0:
        work = cv2.resize(
            rgb,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = rgb

    hsv = cv2.cvtColor(work, cv2.COLOR_RGB2HSV)
    bright_mask = (
        ((hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 95))
        | (hsv[:, :, 2] > 160)
    ).astype(np.uint8) * 255
    colored_mask = (
        (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 80)
    ).astype(np.uint8) * 255
    center_x, center_y = work.shape[1] / 2, work.shape[0] / 2
    minimum_area = work.shape[0] * work.shape[1] * 0.12
    candidates: list[tuple[float, float, tuple[int, int, int, int]]] = []
    for base_mask, close_factor, open_factor in [
        (bright_mask, 0.044, 0.024),
        (colored_mask, 0.090, 0.025),
    ]:
        close_size = max(3, round(work.shape[1] * close_factor))
        open_size = max(3, round(work.shape[1] * open_factor))
        if close_size % 2 == 0:
            close_size += 1
        if open_size % 2 == 0:
            open_size += 1
        mask = cv2.morphologyEx(
            base_mask,
            cv2.MORPH_CLOSE,
            np.ones((close_size, close_size), np.uint8),
        )
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            np.ones((open_size, open_size), np.uint8),
        )
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        for label in range(1, count):
            x, y, w, h, area = [int(value) for value in stats[label]]
            if area < minimum_area:
                continue
            if not (
                0.28 <= w / work.shape[1] <= 0.98
                and 0.28 <= h / work.shape[0] <= 0.98
            ):
                continue
            if not (0.65 <= w / max(h, 1) <= 1.55):
                continue
            cx, cy = centroids[label]
            distance = float(np.hypot(cx - center_x, cy - center_y) / max(work.shape))
            score = area / max(1.0, 1.0 + distance * 5.0)
            candidates.append((score, float(area), (x, y, w, h)))

    if not candidates:
        return None, 0.0

    _, area, (x, y, w, h) = max(candidates, key=lambda item: item[0])
    original = (
        int(round(x / scale)),
        int(round(y / scale)),
        int(round(w / scale)),
        int(round(h / scale)),
    )
    coverage = min(1.0, area / max(1.0, w * h) / 0.62)
    centered = max(0.0, 1.0 - abs((x + w / 2) - center_x) / max(work.shape) * 3.0)
    return original, round(max(0.0, min(1.0, 0.55 * coverage + 0.45 * centered)), 4)


COLOR_TO_INDEX = {label: index for index, label in enumerate(LABELS)}


def _classify_block(block: np.ndarray) -> tuple[str, float, dict]:
    """Classify every usable pixel in a sticker patch and take the mode."""
    hsv = cv2.cvtColor(np.ascontiguousarray(block), cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0].astype(np.int16)
    saturation = hsv[:, :, 1].astype(np.int16)
    value = hsv[:, :, 2].astype(np.int16)
    red = block[:, :, 0].astype(np.float32)
    green = block[:, :, 1].astype(np.float32)
    green_ratio = green / np.maximum(red, 1.0)

    valid = value >= 70
    classes = np.full(hue.shape, COLOR_TO_INDEX["L"], dtype=np.uint8)

    white = saturation <= 52
    green_mask = (hue >= 46) & (hue < 95)
    blue_mask = (hue >= 95) & (hue < 145)
    yellow_mask = (hue >= 20) & (hue < 46)
    other_warm = (hue < 20) | (hue >= 145)

    classes[green_mask] = COLOR_TO_INDEX["F"]
    classes[blue_mask] = COLOR_TO_INDEX["B"]
    classes[yellow_mask] = COLOR_TO_INDEX["D"]
    classes[other_warm & (green_ratio >= 0.32)] = COLOR_TO_INDEX["L"]
    classes[other_warm & (green_ratio < 0.32)] = COLOR_TO_INDEX["R"]
    classes[white] = COLOR_TO_INDEX["U"]

    values = classes[valid]
    if values.size == 0:
        return "U", 0.0, {"pixel_votes": {}}
    counts = Counter(int(value) for value in values)
    ranked = counts.most_common()
    index, top_count = ranked[0]
    second_count = ranked[1][1] if len(ranked) > 1 else 0
    separation = (top_count - second_count) / max(top_count, 1)
    confidence = 0.55 + 0.45 * max(0.0, min(1.0, separation))
    return LABELS[index], round(confidence, 6), {
        "pixel_votes": {
            LABELS[color_index]: count
            for color_index, count in ranked
        },
    }


def _classify_cell(
    rgb: np.ndarray,
    center_x: int,
    center_y: int,
    cell_size: int,
) -> tuple[str, float, dict]:
    """Sample the inner two-thirds of a sticker and classify by pixel mode."""
    height, width = rgb.shape[:2]
    half = max(2, round(cell_size * 0.33))
    x0 = max(0, center_x - half)
    x1 = min(width, center_x + half + 1)
    y0 = max(0, center_y - half)
    y1 = min(height, center_y + half + 1)
    if x1 <= x0 or y1 <= y0:
        return "U", 0.0, {"pixel_votes": {}}
    return _classify_block(rgb[y0:y1, x0:x1])


def recognize_aligned_face(
    image: Image.Image,
    *,
    expected_face: str | None = None,
    rotation: int = 0,
) -> dict:
    """Recognize one face without a neural network.

    The image may already be cropped to the UI guide or be a wider face photo.
    A bright/saturated central component is located automatically so the same
    sampler also works with the gallery fallback and test photos.
    """
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = rotate_image_clockwise(image, rotation)
    bbox, location_confidence = _locate_face(image)
    rgb = np.asarray(image, dtype=np.uint8)

    if bbox is None:
        # The UI contract still allows a pre-aligned square capture. In that
        # case the whole image is the 3x3 guide.
        x, y, w, h = 0, 0, image.width, image.height
        location_confidence = 0.5
        located = False
    else:
        x, y, w, h = bbox
        located = True

    cell_w = w / 3.0
    cell_h = h / 3.0
    cell_size = max(4, int(round(min(cell_w, cell_h))))
    cells = []
    details = []
    for row in range(3):
        for column in range(3):
            center_x = int(round(x + (column + 0.5) * cell_w))
            center_y = int(round(y + (row + 0.5) * cell_h))
            color, confidence, detail = _classify_cell(
                rgb,
                center_x,
                center_y,
                cell_size,
            )
            cells.append({"color": color, "confidence": confidence})
            details.append(detail)

    expected = expected_face.upper() if expected_face else None
    if expected is not None and expected not in LABELS:
        raise ValueError("expected_face must be one of URFDLB")
    letters = [cell["color"] for cell in cells]
    confidences = [float(cell["confidence"]) for cell in cells]
    return {
        "method": "grid-majority-hsv",
        "face": expected,
        "face_string": "".join(letters),
        "grid": [letters[0:3], letters[3:6], letters[6:9]],
        "cells": cells,
        "cell_confidence": confidences,
        "mean_confidence": round(float(np.mean(confidences)), 6),
        "min_confidence": round(float(np.min(confidences)), 6),
        "expected_center": expected,
        "predicted_center": letters[4],
        "center_ok": expected is None or letters[4] == expected,
        "quality": analyze_image_quality(image),
        "image_size": [image.width, image.height],
        "bbox": {"x": x, "y": y, "width": w, "height": h},
        "located": located,
        "location_confidence": location_confidence,
        "cell_samples": details,
    }
