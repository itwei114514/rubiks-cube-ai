"""Generate a labeled synthetic dataset of single cube faces.

The intended deployment scenario is deliberately constrained:

* one visible 3x3 face per image;
* dark-to-light gray paper/table backgrounds;
* directional reflections and realistic cube shadows;
* an almost frontal camera;
* the complete face is visible.

All labels come from the existing cube state engine. No manual annotation is
required. Dataset splits are made by underlying cube state, so the six faces of
one state never leak across train/validation/test.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from cube import state as C


FACE_ORDER = "URFDLB"
BASE_PALETTE = {
    "U": (235, 235, 228),
    "R": (198, 30, 42),
    "F": (0, 156, 84),
    "D": (246, 211, 25),
    "L": (241, 117, 26),
    "B": (14, 78, 190),
}
PALETTES = {
    "standard": BASE_PALETTE,
    "muted": {
        "U": (218, 213, 190),
        "R": (156, 28, 54),
        "F": (0, 122, 112),
        "D": (218, 183, 34),
        "L": (230, 92, 21),
        "B": (25, 56, 145),
    },
    "vivid": {
        "U": (242, 242, 235),
        "R": (218, 18, 34),
        "F": (0, 174, 92),
        "D": (255, 210, 16),
        "L": (250, 108, 15),
        "B": (8, 76, 210),
    },
    "deep": {
        "U": (224, 224, 211),
        "R": (164, 22, 37),
        "F": (0, 128, 72),
        "D": (224, 187, 25),
        "L": (211, 91, 20),
        "B": (8, 57, 145),
    },
}
_PHOTO_BACKGROUND_CACHE: dict[tuple[str, int], list[Image.Image]] = {}


def _appearance_spec(seed: int) -> dict:
    rng = random.Random(seed ^ 0x5A17C3)
    geometry_roll = rng.random()
    if geometry_roll < 0.50:
        geometry = "black_gap"
    elif geometry_roll < 0.76:
        geometry = "no_black_gap"
    else:
        geometry = "light_seam"
    palette = rng.choices(
        list(PALETTES),
        weights=[0.52, 0.20, 0.16, 0.12],
        k=1,
    )[0]
    return {
        "geometry": geometry,
        "palette": palette,
        "sticker_shape": rng.choices(["rounded", "squareish"], weights=[0.72, 0.28], k=1)[0],
        "finish": rng.choices(["matte", "gloss"], weights=[0.68, 0.32], k=1)[0],
    }


def _state_from_seed(seed: int, scramble_len: int) -> tuple[str, str]:
    rng = np.random.default_rng(seed)
    scramble = C.random_scramble_str(scramble_len, rng=rng)
    states = C.apply_moves(C.solved_state(), C.parse_scramble(scramble))
    return C.to_kociemba(states), scramble


def _allocate_split(start_state: int, image_count: int) -> list[tuple[int, int]]:
    """Return (state_index, face_index) pairs for an exact image count."""
    full_states, remainder = divmod(image_count, 6)
    items: list[tuple[int, int]] = []
    for offset in range(full_states):
        state_idx = start_state + offset
        items.extend((state_idx, face_idx) for face_idx in range(6))
    if remainder:
        state_idx = start_state + full_states
        items.extend((state_idx, face_idx) for face_idx in range(remainder))
    return items


def _photo_backgrounds(path: str, size: int) -> list[Image.Image]:
    """Load cached random crops from a real paper/table reference image."""
    key = (path, size)
    if key in _PHOTO_BACKGROUND_CACHE:
        return _PHOTO_BACKGROUND_CACHE[key]
    source = Image.open(path).convert("RGB")
    bank: list[Image.Image] = []
    for index in range(12):
        rng = random.Random(70000 + size * 17 + index)
        crop_side = int(min(source.size) * rng.uniform(0.58, 0.98))
        max_x = max(0, source.width - crop_side)
        max_y = max(0, source.height - crop_side)
        left = rng.randint(0, max_x)
        top = rng.randint(0, max_y)
        crop = source.crop((left, top, left + crop_side, top + crop_side)).resize(
            (size, size), Image.Resampling.LANCZOS
        )
        crop = ImageEnhance.Brightness(crop).enhance(rng.uniform(0.72, 1.18))
        crop = ImageEnhance.Contrast(crop).enhance(rng.uniform(0.82, 1.22))
        crop = crop.rotate(
            rng.uniform(-4.0, 4.0),
            resample=Image.Resampling.BICUBIC,
            fillcolor=tuple(int(value) for value in np.asarray(crop).mean(axis=(0, 1))),
        )
        bank.append(crop)
    _PHOTO_BACKGROUND_CACHE[key] = bank
    return bank


def _paper_background(
    size: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    photo_path: str,
) -> Image.Image:
    # Mix the supplied real photograph with generated dark/medium/light papers.
    if photo_path and Path(photo_path).is_file() and rng.random() < 0.48:
        bank = _photo_backgrounds(photo_path, size)
        image = bank[rng.randrange(len(bank))].copy()
        arr = np.asarray(image, dtype=np.float32)
        arr *= rng.uniform(0.90, 1.08)
        arr += np_rng.normal(0.0, rng.uniform(0.3, 1.4), arr.shape)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

    # Gray paper with fine grain, blotches, and a directional left reflection.
    base_level = rng.uniform(38.0, 168.0)
    arr = np.full((size, size, 3), base_level, dtype=np.float32)
    grain = np_rng.normal(0.0, rng.uniform(2.5, 5.0), (size, size, 1))
    low = np_rng.normal(0.0, 1.5, (size // 16 + 1, size // 16 + 1))
    low = (low - low.min()) / (low.max() - low.min() + 1e-6) * 255.0
    low_img = Image.fromarray(low.astype(np.uint8)).resize(
        (size, size), Image.Resampling.BILINEAR
    )
    low_arr = np.asarray(low_img, dtype=np.float32)

    yy, xx = np.mgrid[0:size, 0:size]
    cx = rng.uniform(0.12, 0.52) * size
    cy = rng.uniform(0.20, 0.80) * size
    sigma = size * rng.uniform(0.24, 0.46)
    reflection = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))
    side_light = np.clip(1.0 - xx / max(size - 1, 1), 0.0, 1.0) ** rng.uniform(1.0, 2.8)
    low_strength = rng.uniform(15.0, 42.0)
    reflection_strength = rng.uniform(5.0, 24.0)
    side_strength = rng.uniform(2.0, 18.0)
    arr += grain
    arr += (low_arr[..., None] - 127.5) * (low_strength / 255.0)
    arr += reflection[..., None] * reflection_strength
    arr += side_light[..., None] * side_strength
    return Image.fromarray(np.clip(arr, 0, 220).astype(np.uint8), "RGB")


def _sticker_patch(
    width: int,
    height: int,
    color: tuple[int, int, int],
    light_from_left: bool,
    np_rng: np.random.Generator,
) -> Image.Image:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = xx / max(width - 1, 1)
    ny = yy / max(height - 1, 1)
    side = (1.0 - nx) if light_from_left else nx
    shade = 0.80 + 0.18 * (1.0 - ny) + 0.08 * side
    radial = 1.0 - 0.08 * (((nx - 0.5) ** 2 + (ny - 0.5) ** 2) * 4.0)
    patch = np.asarray(color, dtype=np.float32)[None, None, :] * shade[..., None] * radial[..., None]
    patch += np_rng.normal(0.0, 1.4, patch.shape)
    return Image.fromarray(np.clip(patch, 0, 255).astype(np.uint8), "RGB")


def _draw_sticker(
    layer: Image.Image,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    rng: random.Random,
    np_rng: np.random.Generator,
    radius_scale: float,
    edge_alpha: int,
) -> None:
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    patch = _sticker_patch(width, height, color, rng.random() < 0.5, np_rng)
    mask = Image.new("L", (width, height), 0)
    draw_mask = ImageDraw.Draw(mask)
    radius = max(1, int(min(width, height) * rng.uniform(0.11, 0.17) * radius_scale))
    draw_mask.rounded_rectangle((0, 0, width - 1, height - 1), radius=radius, fill=255)

    bevel = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw_bevel = ImageDraw.Draw(bevel)
    draw_bevel.rounded_rectangle(
        (1, 1, width - 2, height - 2),
        radius=radius,
        outline=(255, 255, 255, edge_alpha),
        width=1 if rng.random() < 0.5 else 2,
    )
    draw_bevel.rounded_rectangle(
        (2, height - 4, width - 3, height - 2),
        radius=3,
        fill=(0, 0, 0, rng.randint(28, 55)),
    )
    layer.paste(patch, (x0, y0), mask)
    layer.alpha_composite(bevel, (x0, y0))


def _render_face(
    facelet: str,
    face_idx: int,
    output_path: str,
    image_seed: int,
    image_size: int,
    jpeg_quality: int,
    background_photo: str,
    appearance: dict,
) -> None:
    rng = random.Random(image_seed)
    np_rng = np.random.default_rng(image_seed)

    letters = list(facelet[face_idx * 9 : face_idx * 9 + 9])
    grid = [letters[row * 3 : row * 3 + 3] for row in range(3)]

    # Preserve color identity while introducing limited camera/cube color drift.
    gain = np_rng.uniform(0.92, 1.06, 3)
    offset = np_rng.uniform(-4.0, 4.0, 3)
    base_palette = PALETTES[appearance["palette"]]
    palette = {
        key: tuple(np.clip(np.asarray(rgb, dtype=np.float32) * gain + offset, 0, 255).astype(np.uint8))
        for key, rgb in base_palette.items()
    }

    background = _paper_background(image_size, rng, np_rng, background_photo).convert("RGBA")
    layer = Image.new("RGBA", (image_size, image_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    face_size = int(image_size * rng.uniform(0.40, 0.72))
    geometry = appearance["geometry"]
    if geometry == "black_gap":
        gap = max(2, int(face_size * rng.uniform(0.020, 0.032)))
        margin = max(3, int(face_size * rng.uniform(0.016, 0.028)))
        frame = rng.randint(9, 22)
        outline = rng.randint(38, 62)
        edge_alpha = rng.randint(16, 34)
    elif geometry == "light_seam":
        gap = max(2, int(face_size * rng.uniform(0.006, 0.013)))
        margin = max(2, int(face_size * rng.uniform(0.004, 0.010)))
        frame = rng.randint(92, 158)
        outline = rng.randint(118, 190)
        edge_alpha = rng.randint(45, 85)
    else:
        gap = 0
        margin = 0
        frame = 0
        outline = 0
        edge_alpha = rng.randint(55, 95)
    cell = (face_size - 2 * margin - 2 * gap) // 3
    actual = cell * 3 + gap * 2 + 2 * margin
    offset_limit = int(image_size * 0.035)
    left = (image_size - actual) // 2 + rng.randint(-offset_limit, offset_limit)
    top = (image_size - actual) // 2 + rng.randint(-offset_limit, offset_limit)

    if geometry != "no_black_gap":
        draw.rounded_rectangle(
            (left, top, left + actual - 1, top + actual - 1),
            radius=max(6, actual // (28 if geometry == "black_gap" else 45)),
            fill=(frame, frame + 1, frame + 2, 255),
            outline=(outline, outline, outline + 2, 210),
            width=max(1, actual // 260),
        )

    shadow = Image.new("RGBA", (image_size, image_size), (0, 0, 0, 0))
    draw_shadow = ImageDraw.Draw(shadow)
    shadow_shift = int(actual * 0.025)
    draw_shadow.rounded_rectangle(
        (
            left - shadow_shift,
            top + shadow_shift,
            left + actual + shadow_shift,
            top + actual + shadow_shift * 2,
        ),
        radius=max(12, actual // 20),
        fill=(0, 0, 0, rng.randint(80, 135)),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(max(5, actual // 38)))
    background = Image.alpha_composite(background, shadow)

    for row in range(3):
        for col in range(3):
            x0 = left + margin + col * (cell + gap)
            y0 = top + margin + row * (cell + gap)
            _draw_sticker(
                layer,
                (x0, y0, x0 + cell, y0 + cell),
                palette[grid[row][col]],
                rng,
                np_rng,
                0.58 if appearance["sticker_shape"] == "squareish" else 1.0,
                edge_alpha,
            )

    # The capture scenario is frontal, so only model tiny hand-placement error.
    angle = rng.uniform(-2.6, 2.6)
    layer = layer.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        center=(left + actual / 2, top + actual / 2),
    )
    image = Image.alpha_composite(background, layer).convert("RGB")

    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.86, 1.10))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.90, 1.10))
    image = ImageEnhance.Color(image).enhance(rng.uniform(0.88, 1.08))
    if rng.random() < 0.30:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.15, 0.55)))

    yy, xx = np.mgrid[0:image_size, 0:image_size]
    vignette = np.clip(
        1.0
        - rng.uniform(0.05, 0.15)
        * (
            ((xx - image_size / 2) / (image_size * 0.72)) ** 2
            + ((yy - image_size / 2) / (image_size * 0.72)) ** 2
        ),
        0.75,
        1.0,
    )
    arr = np.asarray(image, dtype=np.float32) * vignette[..., None]
    arr += np_rng.normal(0.0, rng.uniform(0.2, 1.1), arr.shape)
    image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

    if rng.random() < 0.18:
        # Simulate a few dust specks without covering the grid.
        draw_dust = ImageDraw.Draw(image)
        for _ in range(rng.randint(1, 5)):
            x = rng.randrange(image_size)
            y = rng.randrange(image_size)
            r = rng.randint(0, 1)
            shade = rng.randint(8, 22)
            draw_dust.ellipse((x - r, y - r, x + r, y + r), fill=(shade, shade, shade))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=jpeg_quality, subsampling=1)


def _render_task(task: dict) -> dict:
    if not (Path(task["path"]).exists() and Path(task["path"]).stat().st_size > 1000):
        _render_face(
            task["facelet"],
            task["face_idx"],
            task["path"],
            task["image_seed"],
            task["image_size"],
            task["jpeg_quality"],
            task["background_photo"],
            task["appearance"],
        )
    return {key: task[key] for key in (
        "split", "image", "state_id", "face", "grid", "facelet", "scramble", "image_seed",
        "appearance",
    )}


def _build_states(count: int, base_seed: int, scramble_len: int) -> list[dict]:
    states: list[dict] = []
    seen: set[str] = set()
    candidate = 0
    while len(states) < count:
        seed = base_seed + candidate
        facelet, scramble = _state_from_seed(seed, scramble_len)
        candidate += 1
        if facelet in seen:
            continue
        seen.add(facelet)
        states.append(
            {
                "state_id": len(states),
                "seed": seed,
                "facelet": facelet,
                "scramble": scramble,
            }
        )
        if len(states) % 250 == 0:
            print(f"states: {len(states)}/{count}", flush=True)
    return states


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(PROJECT_DIR / "data" / "cube_faces_synthetic_30k_v3"))
    parser.add_argument("--total", type=int, default=30_000)
    parser.add_argument("--train", type=int, default=24_000)
    parser.add_argument("--val", type=int, default=3_000)
    parser.add_argument("--test", type=int, default=3_000)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--scramble-len", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 4) - 2)))
    parser.add_argument(
        "--background-photo",
        default=str(PROJECT_DIR / "vision" / "assets" / "paper_background.jpg"),
    )
    args = parser.parse_args()

    if args.train + args.val + args.test != args.total:
        raise ValueError("train + val + test must equal total")
    if args.total != 30_000:
        print(f"warning: generating {args.total} images instead of the requested 30,000")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    split_specs = [
        ("train", args.train),
        ("val", args.val),
        ("test", args.test),
    ]
    total_states = sum(math.ceil(count / 6) for _, count in split_specs)
    print(f"building {total_states} unique legal cube states...", flush=True)
    states = _build_states(total_states, args.seed, args.scramble_len)

    tasks: list[dict] = []
    split_rows = {name: [] for name, _ in split_specs}
    state_cursor = 0
    global_image_index = 0
    for split, count in split_specs:
        allocations = _allocate_split(state_cursor, count)
        for local_index, (state_offset, face_idx) in enumerate(allocations):
            state = states[state_offset]
            letters = list(state["facelet"][face_idx * 9 : face_idx * 9 + 9])
            grid = "".join(letters)
            image_name = f"{local_index:05d}.jpg"
            image_rel = f"{split}/{image_name}"
            image_path = out / image_rel
            image_seed = args.seed * 10 + global_image_index
            appearance = _appearance_spec(image_seed)
            task = {
                "split": split,
                "path": str(image_path),
                "image": image_rel,
                "state_id": state["state_id"],
                "face_idx": face_idx,
                "face": FACE_ORDER[face_idx],
                "grid": grid,
                "facelet": state["facelet"],
                "scramble": state["scramble"],
                "image_seed": image_seed,
                "image_size": args.image_size,
                "jpeg_quality": args.jpeg_quality,
                "background_photo": args.background_photo,
                "appearance": appearance,
            }
            tasks.append(task)
            split_rows[split].append(task)
            global_image_index += 1
        state_cursor += math.ceil(count / 6)

    print(
        f"rendering {len(tasks)} images with {args.workers} workers "
        f"at {args.image_size}x{args.image_size}...",
        flush=True,
    )
    rows_by_path: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(_render_task, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows_by_path[row["image"]] = row
            if done % 250 == 0 or done == len(futures):
                print(f"rendered: {done}/{len(futures)}", flush=True)

    fieldnames = [
        "image",
        "state_id",
        "face",
        *[f"c{i}" for i in range(9)],
        "facelet",
        "scramble",
        "image_seed",
        "appearance",
        "palette_style",
        "sticker_style",
    ]
    split_counts: dict[str, int] = {}
    state_counts: dict[str, int] = {}
    for split, expected in split_specs:
        rows = [rows_by_path[task["image"]] for task in split_rows[split]]
        if len(rows) != expected:
            raise RuntimeError(f"{split}: got {len(rows)}, expected {expected}")
        with open(out / f"{split}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        "image": row["image"],
                        "state_id": row["state_id"],
                        "face": row["face"],
                        **{f"c{i}": row["grid"][i] for i in range(9)},
                        "facelet": row["facelet"],
                        "scramble": row["scramble"],
                        "image_seed": row["image_seed"],
                        "appearance": row["appearance"]["geometry"],
                        "palette_style": row["appearance"]["palette"],
                        "sticker_style": f'{row["appearance"]["sticker_shape"]}_{row["appearance"]["finish"]}',
                    }
                )
        split_counts[split] = len(rows)
        state_counts[split] = len({row["state_id"] for row in rows})

    metadata = {
        "dataset": "synthetic_single_face_gray_paper_v3",
        "created_by": "vision/synthetic_dataset.py",
        "seed": args.seed,
        "image_size": args.image_size,
        "jpeg_quality": args.jpeg_quality,
        "scramble_len": args.scramble_len,
        "background_profile": "mixed_gray_paper_plus_real_photo",
        "background_photo": args.background_photo,
        "appearance_counts": dict(Counter(
            row["appearance"]["geometry"] for rows in split_rows.values() for row in rows
        )),
        "palette_counts": dict(Counter(
            row["appearance"]["palette"] for rows in split_rows.values() for row in rows
        )),
        "label_convention": BASE_PALETTE,
        "label_order": "URFDLB",
        "grid_order": "row-major, c0..c8 from image top-left",
        "split_images": split_counts,
        "split_states": state_counts,
        "total_images": sum(split_counts.values()),
        "notes": [
            "One frontal face per image.",
            "Mixed black-to-light-gray paper backgrounds with reflections and shadows.",
            "Standard black-gap, gapless, and light-seam cube geometries.",
            "Multiple nearby sticker palettes and matte/gloss finishes.",
            "Labels are generated from legal cube states.",
            "Splits are grouped by cube state to prevent leakage.",
        ],
    }
    (out / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
