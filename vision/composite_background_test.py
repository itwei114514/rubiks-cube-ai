"""Composite labeled cube faces onto a supplied background and evaluate them."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps
from torchvision import transforms

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vision.model import build_model
from vision.synthetic_dataset import BASE_PALETTE, _draw_sticker


LABELS = "URFDLB"


def _draw_face(grid: list[str], size: int, seed: int, scale: float) -> tuple[Image.Image, tuple[int, int, int, int]]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    face_size = int(size * scale)
    gap = max(4, int(face_size * rng.uniform(0.020, 0.030)))
    margin = max(5, int(face_size * rng.uniform(0.017, 0.028)))
    cell = (face_size - 2 * margin - 2 * gap) // 3
    actual = cell * 3 + gap * 2 + 2 * margin
    left = (size - actual) // 2 + rng.randint(-18, 18)
    top = (size - actual) // 2 + rng.randint(-18, 18)

    frame = rng.randint(12, 20)
    draw.rounded_rectangle(
        (left, top, left + actual - 1, top + actual - 1),
        radius=max(12, actual // 28),
        fill=(frame, frame + 1, frame + 2, 255),
        outline=(55, 55, 57, 225),
        width=max(1, actual // 250),
    )
    for row in range(3):
        for col in range(3):
            x0 = left + margin + col * (cell + gap)
            y0 = top + margin + row * (cell + gap)
            _draw_sticker(
                layer,
                (x0, y0, x0 + cell, y0 + cell),
                BASE_PALETTE[grid[row * 3 + col]],
                rng,
                np_rng,
                1.0,
                24,
            )

    angle = rng.uniform(-1.5, 1.5)
    layer = layer.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        center=(left + actual / 2, top + actual / 2),
    )
    return layer, (left, top, left + actual, top + actual)


def _composite(background: Image.Image, grid: list[str], seed: int, scale: float) -> Image.Image:
    size = background.width
    face, _ = _draw_face(grid, size, seed, scale)

    alpha = face.getchannel("A")
    shadow_alpha = alpha.filter(ImageFilter.GaussianBlur(max(8, size // 80)))
    shadow_alpha = shadow_alpha.point(lambda value: int(value * 0.55))
    shadow = Image.new("RGBA", face.size, (0, 0, 0, 0))
    shadow.putalpha(shadow_alpha)
    shadow = ImageChops.offset(shadow, size // 90, size // 80)

    canvas = Image.alpha_composite(background.convert("RGBA"), shadow)
    return Image.alpha_composite(canvas, face).convert("RGB")


def _load_rows(root: Path, split: str) -> list[dict]:
    with open(root / f"{split}.csv", "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--background", required=True)
    parser.add_argument("--data-root", default=str(PROJECT_DIR / "data" / "cube_faces_synthetic_30k_v3"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--ckpt", default=str(PROJECT_DIR / "ckpt" / "vision_v3" / "checker_lattice_best.pt"))
    parser.add_argument("--out", default=str(PROJECT_DIR / "outputs" / "vision_background_test"))
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()

    out = Path(args.out)
    image_dir = out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    background_source = Image.open(args.background).convert("RGB")
    side = min(background_source.size)
    background = ImageOps.fit(
        background_source,
        (side, side),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )

    rows = _load_rows(Path(args.data_root), args.split)
    if args.count > len(rows):
        raise ValueError(f"count={args.count} exceeds split size={len(rows)}")
    if args.count == 1:
        selected = [rows[0]]
    else:
        selected = [rows[round(index * (len(rows) - 1) / (args.count - 1))] for index in range(args.count)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    image_size = int(config.get("image_size", 128))
    model = build_model(num_colors=6, dropout=float(config.get("dropout", 0.20))).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    preprocess = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    records = []
    for index, row in enumerate(selected):
        truth = "".join(row[f"c{i}"] for i in range(9))
        grid = list(truth)
        scale = 0.50 + (index % 4) * 0.055
        image = _composite(background, grid, seed=41000 + index, scale=scale)
        output_path = image_dir / f"{index:02d}_gt_{truth}.jpg"
        image.save(output_path, quality=95, subsampling=1)

        tensor = preprocess(image).unsqueeze(0).to(device)
        logits = model(tensor)
        probabilities = logits.softmax(dim=-1)[0]
        prediction = "".join(LABELS[int(value)] for value in probabilities.argmax(dim=-1))
        confidence = probabilities.max(dim=-1).values
        records.append(
            {
                "image": str(output_path),
                "state_id": int(row["state_id"]),
                "ground_truth": truth,
                "prediction": prediction,
                "face_correct": prediction == truth,
                "cell_correct": sum(a == b for a, b in zip(prediction, truth)),
                "mean_confidence": round(float(confidence.mean()), 6),
                "min_confidence": round(float(confidence.min()), 6),
                "cell_confidence": [round(float(value), 6) for value in confidence],
            }
        )

    # Create a visual contact sheet with exact and predicted labels.
    thumb = 310
    cols = 4
    rows_n = (len(records) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 350, rows_n * 410), (28, 28, 30))
    draw = ImageDraw.Draw(sheet)
    for index, record in enumerate(records):
        source = Image.open(record["image"]).convert("RGB")
        source.thumbnail((thumb, thumb), Image.Resampling.LANCZOS)
        x = (index % cols) * 350 + (350 - source.width) // 2
        y = (index // cols) * 410 + 8
        sheet.paste(source, (x, y))
        color = (120, 230, 140) if record["face_correct"] else (255, 100, 100)
        draw.text(((index % cols) * 350 + 12, (index // cols) * 410 + 325), f"GT   {record['ground_truth']}", fill=(220, 220, 220))
        draw.text(((index % cols) * 350 + 12, (index // cols) * 410 + 345), f"PRED {record['prediction']}", fill=color)
        draw.text(
            ((index % cols) * 350 + 12, (index // cols) * 410 + 365),
            f"cells={record['cell_correct']}/9  conf={record['mean_confidence']:.4f}",
            fill=(190, 190, 190),
        )
    contact_path = out / "contact_sheet.jpg"
    sheet.save(contact_path, quality=95)

    result = {
        "background": str(Path(args.background).resolve()),
        "checkpoint": str(Path(args.ckpt).resolve()),
        "n": len(records),
        "face_correct": sum(record["face_correct"] for record in records),
        "face_accuracy": sum(record["face_correct"] for record in records) / len(records),
        "cell_accuracy": sum(record["cell_correct"] for record in records) / (len(records) * 9),
        "mean_confidence": sum(record["mean_confidence"] for record in records) / len(records),
        "records": records,
        "contact_sheet": str(contact_path),
    }
    (out / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
