"""Run CheckerLatticeNet on one face image."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vision.inference import DEFAULT_CHECKPOINT, FaceRecognizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--ckpt",
        default=str(DEFAULT_CHECKPOINT),
    )
    parser.add_argument(
        "--rotation",
        type=int,
        default=0,
        help="clockwise rotation in degrees (0, 90, 180 or 270)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    recognizer = FaceRecognizer(args.ckpt)
    with Image.open(args.image) as source:
        result = recognizer.predict(source.convert("RGB"), rotation=args.rotation)
    result.update({
        "image": str(Path(args.image).resolve()),
        "checkpoint": str(Path(args.ckpt).resolve()),
    })
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
