"""Evaluate CheckerLatticeNet on cube-style and sticker-palette variations."""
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
from vision.synthetic_dataset import _sticker_patch


LABELS = "URFDLB"
STANDARD_PALETTE = {
    "U": (235, 235, 228),
    "R": (198, 30, 42),
    "F": (0, 156, 84),
    "D": (246, 211, 25),
    "L": (241, 117, 26),
    "B": (14, 78, 190),
}
SHIFTED_PALETTE = {
    "U": (218, 213, 190),
    "R": (156, 28, 54),
    "F": (0, 122, 112),
    "D": (218, 183, 34),
    "L": (230, 92, 21),
    "B": (25, 56, 145),
}
VARIANTS = {
    "standard": {"gap": True, "palette": STANDARD_PALETTE},
    "no_black_gap": {"gap": False, "palette": STANDARD_PALETTE},
    "shifted_palette": {"gap": True, "palette": SHIFTED_PALETTE},
    "no_gap_shifted": {"gap": False, "palette": SHIFTED_PALETTE},
}


def _draw_tile(
    layer: Image.Image,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    rng: random.Random,
    np_rng: np.random.Generator,
    edge_alpha: int,
) -> None:
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    patch = _sticker_patch(width, height, color, rng.random() < 0.5, np_rng)
    mask = Image.new("L", (width, height), 0)
    draw_mask = ImageDraw.Draw(mask)
    radius = max(2, int(min(width, height) * rng.uniform(0.10, 0.16)))
    draw_mask.rounded_rectangle((0, 0, width - 1, height - 1), radius=radius, fill=255)
    layer.paste(patch, (x0, y0), mask)

    if edge_alpha:
        edge = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw_edge = ImageDraw.Draw(edge)
        draw_edge.rounded_rectangle(
            (1, 1, width - 2, height - 2),
            radius=radius,
            outline=(245, 245, 245, edge_alpha),
            width=1,
        )
        layer.alpha_composite(edge, (x0, y0))


def _render_face(
    grid: list[str],
    size: int,
    seed: int,
    scale: float,
    *,
    use_black_gap: bool,
    palette: dict[str, tuple[int, int, int]],
) -> Image.Image:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    face_size = int(size * scale)
    if use_black_gap:
        gap = max(4, int(face_size * rng.uniform(0.020, 0.030)))
        margin = max(5, int(face_size * rng.uniform(0.017, 0.028)))
        cell = (face_size - 2 * margin - 2 * gap) // 3
        actual = cell * 3 + gap * 2 + 2 * margin
        frame = rng.randint(12, 20)
        draw.rounded_rectangle(
            ((size - actual) // 2, (size - actual) // 2,
             (size + actual) // 2, (size + actual) // 2),
            radius=max(10, actual // 28),
            fill=(frame, frame + 1, frame + 2, 255),
            outline=(55, 55, 57, 220),
            width=max(1, actual // 250),
        )
        edge_alpha = 20
    else:
        gap = 0
        margin = 0
        cell = face_size // 3
        actual = cell * 3
        edge_alpha = 70

    left = (size - actual) // 2 + rng.randint(-16, 16)
    top = (size - actual) // 2 + rng.randint(-16, 16)
    for row in range(3):
        for col in range(3):
            x0 = left + margin + col * (cell + gap)
            y0 = top + margin + row * (cell + gap)
            _draw_tile(
                layer,
                (x0, y0, x0 + cell, y0 + cell),
                palette[grid[row * 3 + col]],
                rng,
                np_rng,
                edge_alpha,
            )

    angle = rng.uniform(-1.2, 1.2)
    return layer.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        center=(left + actual / 2, top + actual / 2),
    )


def _load_rows(root: Path) -> list[dict]:
    with open(root / "test.csv", "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--background-dir", required=True)
    parser.add_argument("--data-root", default=str(PROJECT_DIR / "data" / "cube_faces_synthetic_30k_v3"))
    parser.add_argument("--ckpt", default=str(PROJECT_DIR / "ckpt" / "vision_v3" / "checker_lattice_best.pt"))
    parser.add_argument("--out", default=str(PROJECT_DIR / "outputs" / "cube_variants_test"))
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()

    out = Path(args.out)
    image_dir = out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    backgrounds = []
    for path in sorted(Path(args.background_dir).iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            continue
        image = Image.open(path).convert("RGB")
        side = min(image.size)
        backgrounds.append(ImageOps.fit(image, (side, side), Image.Resampling.LANCZOS))
    if not backgrounds:
        raise RuntimeError("no background images found")

    rows = _load_rows(Path(args.data_root))
    selected = [rows[round(index * (len(rows) - 1) / max(args.count - 1, 1))] for index in range(args.count)]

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
    all_variants = list(VARIANTS.items())
    for row_index, row in enumerate(selected):
        truth = "".join(row[f"c{i}"] for i in range(9))
        background = backgrounds[row_index % len(backgrounds)]
        base_seed = 61000 + row_index * 31
        scale = 0.51 + (row_index % 4) * 0.05
        for variant_name, spec in all_variants:
            face = _render_face(
                list(truth),
                background.width,
                base_seed,
                scale,
                use_black_gap=spec["gap"],
                palette=spec["palette"],
            )
            shadow_alpha = face.getchannel("A").filter(
                ImageFilter.GaussianBlur(max(8, background.width // 80))
            ).point(lambda value: int(value * 0.5))
            shadow = Image.new("RGBA", face.size, (0, 0, 0, 0))
            shadow.putalpha(shadow_alpha)
            shadow = ImageChops.offset(shadow, background.width // 90, background.width // 80)
            image = Image.alpha_composite(background.convert("RGBA"), shadow)
            image = Image.alpha_composite(image, face).convert("RGB")

            output_path = image_dir / f"{row_index:02d}_{variant_name}.jpg"
            image.save(output_path, quality=95, subsampling=1)
            logits = model(preprocess(image).unsqueeze(0).to(device))
            probabilities = logits.softmax(dim=-1)[0]
            prediction = "".join(LABELS[int(value)] for value in probabilities.argmax(dim=-1))
            confidence = probabilities.max(dim=-1).values
            records.append(
                {
                    "row": row_index,
                    "variant": variant_name,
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

    summary = {}
    for variant_name, _ in all_variants:
        group = [record for record in records if record["variant"] == variant_name]
        face_correct = sum(record["face_correct"] for record in group)
        cell_correct = sum(record["cell_correct"] for record in group)
        summary[variant_name] = {
            "n": len(group),
            "face_correct": face_correct,
            "face_accuracy": face_correct / len(group),
            "cell_accuracy": cell_correct / (len(group) * 9),
            "mean_confidence": sum(record["mean_confidence"] for record in group) / len(group),
        }

    thumb = 240
    cell_w, cell_h = 270, 350
    sheet = Image.new("RGB", (len(all_variants) * cell_w, len(selected) * cell_h), (28, 28, 30))
    draw = ImageDraw.Draw(sheet)
    for record in records:
        col = [name for name, _ in all_variants].index(record["variant"])
        row = record["row"]
        image = Image.open(record["image"]).convert("RGB")
        image.thumbnail((thumb, thumb), Image.Resampling.LANCZOS)
        x = col * cell_w + (cell_w - image.width) // 2
        y = row * cell_h + 8
        sheet.paste(image, (x, y))
        color = (120, 230, 140) if record["face_correct"] else (255, 100, 100)
        draw.text((col * cell_w + 8, row * cell_h + 255), f"{record['variant']}", fill=(225, 225, 225))
        draw.text((col * cell_w + 8, row * cell_h + 278), f"GT   {record['ground_truth']}", fill=(210, 210, 210))
        draw.text((col * cell_w + 8, row * cell_h + 300), f"PRED {record['prediction']}", fill=color)
        draw.text(
            (col * cell_w + 8, row * cell_h + 322),
            f"cells={record['cell_correct']}/9 conf={record['mean_confidence']:.3f}",
            fill=(185, 185, 185),
        )
    contact_path = out / "contact_sheet.jpg"
    sheet.save(contact_path, quality=95)

    result = {
        "checkpoint": str(Path(args.ckpt).resolve()),
        "background_dir": str(Path(args.background_dir).resolve()),
        "n_images": len(records),
        "variants": summary,
        "records": records,
        "contact_sheet": str(contact_path),
    }
    (out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
