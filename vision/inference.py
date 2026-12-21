"""Reusable inference helpers for the 3x3 face recognizer."""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from vision.model import build_model


LABELS = "URFDLB"
PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = PROJECT_DIR / "ckpt" / "vision_v3" / "checker_lattice_best.pt"


def normalize_rotation(rotation: int) -> int:
    value = int(rotation) % 360
    if value not in {0, 90, 180, 270}:
        raise ValueError("rotation must be one of 0, 90, 180, 270")
    return value


def rotate_image_clockwise(image: Image.Image, rotation: int) -> Image.Image:
    """Rotate an image clockwise by a multiple of 90 degrees."""
    rotation = normalize_rotation(rotation)
    if rotation == 90:
        return image.transpose(Image.Transpose.ROTATE_270)
    if rotation == 180:
        return image.transpose(Image.Transpose.ROTATE_180)
    if rotation == 270:
        return image.transpose(Image.Transpose.ROTATE_90)
    return image


def analyze_image_quality(image: Image.Image) -> dict:
    """Return lightweight capture-quality diagnostics for a face photo."""
    width, height = image.size
    preview = image.copy()
    preview.thumbnail((640, 640), Image.Resampling.BICUBIC)
    gray = np.asarray(preview.convert("L"), dtype=np.float32)

    brightness = float(gray.mean()) if gray.size else 0.0
    contrast = float(gray.std()) if gray.size else 0.0
    if gray.shape[0] >= 3 and gray.shape[1] >= 3:
        center = -4.0 * gray[1:-1, 1:-1]
        center += gray[:-2, 1:-1]
        center += gray[2:, 1:-1]
        center += gray[1:-1, :-2]
        center += gray[1:-1, 2:]
        sharpness = float(center.var())
    else:
        sharpness = 0.0

    issues: list[str] = []
    if min(width, height) < 220:
        issues.append("图片分辨率过低，请靠近魔方重新拍摄")
    if brightness < 38:
        issues.append("画面偏暗，请增加光线或避免逆光")
    elif brightness > 225:
        issues.append("画面过亮，可能发生曝光过度")
    if contrast < 16:
        issues.append("画面颜色对比度过低，请确认只拍到一个完整盘面")
    if sharpness < 22:
        issues.append("画面可能模糊失焦，请稳住手机后重拍")

    score = 100.0
    score -= 25.0 if min(width, height) < 220 else 0.0
    score -= 22.0 if brightness < 38 or brightness > 225 else 0.0
    score -= 25.0 if contrast < 16 else 0.0
    score -= 28.0 if sharpness < 22 else 0.0

    return {
        "status": "ok" if not issues else "warn",
        "score": max(0, round(score)),
        "messages": issues,
        "width": width,
        "height": height,
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "sharpness": round(sharpness, 2),
    }


class FaceRecognizer:
    """Load CheckerLatticeNet once and classify one photographed face."""

    def __init__(
        self,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        device: str | torch.device | None = None,
    ):
        self.checkpoint_path = Path(checkpoint).resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"vision checkpoint not found: {self.checkpoint_path}")
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        checkpoint_data = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )
        config = checkpoint_data.get("config", {})
        self.image_size = int(config.get("image_size", 128))
        self.model = build_model(
            num_colors=6,
            dropout=float(config.get("dropout", 0.20)),
        ).to(self.device)
        self.model.load_state_dict(checkpoint_data["model_state"])
        self.model.eval()
        self._inference_lock = threading.Lock()

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        resized = image.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        array = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self.device, non_blocking=True)

    @torch.inference_mode()
    def predict(
        self,
        image: Image.Image,
        *,
        expected_face: str | None = None,
        rotation: int = 0,
    ) -> dict:
        """Classify one complete face in row-major top-left order."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        image = ImageOps.exif_transpose(image)
        image = rotate_image_clockwise(image, rotation)
        quality = analyze_image_quality(image)
        inputs = self._preprocess(image)

        # A single GPU is shared by the web worker threads.
        with self._inference_lock:
            logits = self.model(inputs)

        probabilities = logits.softmax(dim=-1)[0].detach().cpu()
        confidence = probabilities.max(dim=-1).values
        indices = probabilities.argmax(dim=-1).tolist()
        letters = [LABELS[int(index)] for index in indices]
        cells = [
            {
                "color": letter,
                "confidence": round(float(score), 6),
            }
            for letter, score in zip(letters, confidence)
        ]

        expected = expected_face.upper() if expected_face else None
        if expected is not None and expected not in LABELS:
            raise ValueError("expected_face must be one of URFDLB")
        center = cells[4]
        confidence_values = [cell["confidence"] for cell in cells]
        return {
            "face": expected,
            "face_string": "".join(letters),
            "grid": [letters[0:3], letters[3:6], letters[6:9]],
            "cells": cells,
            "cell_confidence": confidence_values,
            "mean_confidence": round(float(np.mean(confidence_values)), 6),
            "min_confidence": round(float(np.min(confidence_values)), 6),
            "expected_center": expected,
            "predicted_center": center["color"],
            "center_ok": expected is None or center["color"] == expected,
            "quality": quality,
            "image_size": list(image.size),
        }

