"""Command-line pipeline: six face photos -> 3x3 grids -> 54 facelets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vision.grid_color import recognize_aligned_face
from vision.state_builder import FACE_ORDER, assemble_facelet, validate_facelet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recognize six cube faces and assemble a validated 54-facelet state."
    )
    for face in FACE_ORDER:
        parser.add_argument(
            f"--{face.lower()}",
            required=True,
            help=f"photo for the {face} face in canonical top-left orientation",
        )
    parser.add_argument(
        "--rotate",
        action="append",
        default=[],
        metavar="FACE=90",
        help="clockwise rotation before recognition; may be repeated, e.g. --rotate R=90",
    )
    parser.add_argument("--output", help="optional path for the JSON result")
    return parser.parse_args()


def parse_rotations(values: list[str]) -> dict[str, int]:
    rotations = {face: 0 for face in FACE_ORDER}
    for value in values:
        if "=" not in value:
            raise ValueError("--rotate must use FACE=DEGREES")
        face, raw_degrees = value.split("=", 1)
        face = face.strip().upper()
        if face not in FACE_ORDER:
            raise ValueError(f"unknown face in --rotate: {face}")
        degrees = int(raw_degrees)
        if degrees % 90 != 0:
            raise ValueError("rotation must be a multiple of 90 degrees")
        rotations[face] = degrees % 360
    return rotations


def main() -> int:
    args = parse_args()
    rotations = parse_rotations(args.rotate)
    recognized: dict[str, dict] = {}
    grids: dict[str, str] = {}

    for face in FACE_ORDER:
        image_path = Path(getattr(args, face.lower())).resolve()
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            result = recognize_aligned_face(
                image,
                expected_face=face,
                rotation=rotations[face],
            )
        result["image"] = str(image_path)
        result["rotation"] = rotations[face]
        recognized[face] = result
        grids[face] = result["face_string"]

    facelet = assemble_facelet(grids)
    validation = validate_facelet(facelet)
    output = {
        "faces": recognized,
        "facelet": facelet,
        "validation": validation,
    }
    rendered = json.dumps(output, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    return 0 if validation["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
