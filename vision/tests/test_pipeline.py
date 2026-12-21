from __future__ import annotations

import csv
import unittest
from pathlib import Path

from cube import state as C
from vision.grid_color import recognize_aligned_face
from vision.inference import DEFAULT_CHECKPOINT, FaceRecognizer
from vision.state_builder import (
    FACE_ORDER,
    assemble_facelet,
    rotate_grid_clockwise,
    validate_facelet,
)


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_DIR / "data" / "cube_faces_synthetic_30k_v3"


class StateBuilderTests(unittest.TestCase):
    def test_clockwise_rotation(self) -> None:
        self.assertEqual(
            "".join(rotate_grid_clockwise(list("abcdefghi"), 1)),
            "gdahebifc",
        )
        self.assertEqual(
            "".join(rotate_grid_clockwise(list("abcdefghi"), 4)),
            "abcdefghi",
        )

    def test_known_state_is_physically_valid(self) -> None:
        state = C.apply_moves(
            C.solved_state(),
            C.parse_scramble("R U R' U'"),
        )
        facelet = C.to_kociemba(state[0])
        result = validate_facelet(facelet)
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["stage"], "complete")

    def test_assembly_uses_kociemba_face_order(self) -> None:
        faces = {
            "B": "BBBBBBBBB",
            "L": "LLLLLLLLL",
            "D": "DDDDDDDDD",
            "F": "FFFFFFFFF",
            "R": "RRRRRRRRR",
            "U": "UUUUUUUUU",
        }
        facelet = assemble_facelet(faces)
        self.assertEqual(facelet[:9], "U" * 9)
        self.assertEqual(facelet[18:27], "F" * 9)
        self.assertEqual(facelet[45:54], "B" * 9)
        self.assertEqual(facelet, "".join(face * 9 for face in FACE_ORDER))

    def test_centers_are_checked_even_when_counts_match(self) -> None:
        facelet = list(C.to_kociemba(C.solved_stickers()))
        facelet[4], facelet[13] = facelet[13], facelet[4]
        result = validate_facelet("".join(facelet))
        self.assertFalse(result["valid"])
        self.assertEqual(result["stage"], "centers")

    def test_corner_twist_is_rejected(self) -> None:
        facelet = list(C.to_kociemba(C.solved_stickers()))
        # URF corner facelets: U8, R0, F2. A cyclic swap preserves color
        # counts but makes the corner twist error observable.
        a, b, c = facelet[8], facelet[9], facelet[20]
        facelet[8], facelet[9], facelet[20] = b, c, a
        result = validate_facelet("".join(facelet))
        self.assertFalse(result["valid"])
        self.assertEqual(result["stage"], "solvability")
        self.assertEqual(result["verification_code"], -5)


class GridColorAlgorithmTests(unittest.TestCase):
    def test_direct_color_statistics_on_grid_aligned_image(self) -> None:
        from PIL import Image, ImageDraw

        palette = {
            "U": (230, 230, 220),
            "R": (230, 45, 16),
            "F": (30, 195, 32),
            "D": (232, 238, 42),
            "L": (245, 126, 34),
            "B": (20, 105, 190),
        }
        expected = "URFDLBFUR"
        image = Image.new("RGB", (480, 480), (58, 58, 62))
        draw = ImageDraw.Draw(image)
        for row in range(3):
            for column in range(3):
                x0 = column * 160 + 18
                y0 = row * 160 + 18
                draw.rounded_rectangle(
                    (x0, y0, x0 + 124, y0 + 124),
                    radius=16,
                    fill=palette[expected[row * 3 + column]],
                )
        result = recognize_aligned_face(image)
        self.assertEqual(result["method"], "grid-majority-hsv")
        self.assertEqual(result["face_string"], expected)
        self.assertGreater(result["min_confidence"], 0.72)


@unittest.skipUnless(
    (DATA_ROOT / "test.csv").is_file(),
    "generated test data is not available",
)
class GridDatasetTests(unittest.TestCase):
    def test_one_legal_six_face_state(self) -> None:
        from PIL import Image

        with open(DATA_ROOT / "test.csv", "r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))[:6]
        self.assertEqual({row["state_id"] for row in rows}, {rows[0]["state_id"]})
        for row in rows:
            expected = "".join(row[f"c{i}"] for i in range(9))
            with Image.open(DATA_ROOT / row["image"]) as image:
                result = recognize_aligned_face(image)
            self.assertEqual(result["face_string"], expected)


@unittest.skipUnless(
    DEFAULT_CHECKPOINT.is_file() and (DATA_ROOT / "test.csv").is_file(),
    "vision checkpoint or generated test data is not available",
)
class RecognizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.recognizer = FaceRecognizer(DEFAULT_CHECKPOINT)
        with open(DATA_ROOT / "test.csv", "r", encoding="utf-8", newline="") as handle:
            cls.row = next(csv.DictReader(handle))

    def test_manifest_face_is_recognized(self) -> None:
        from PIL import Image

        expected = "".join(self.row[f"c{i}"] for i in range(9))
        image_path = DATA_ROOT / self.row["image"]
        with Image.open(image_path) as source:
            result = self.recognizer.predict(
                source,
                expected_face=self.row["face"],
            )
        self.assertEqual(result["face_string"], expected)
        self.assertTrue(result["center_ok"])
        self.assertGreater(result["min_confidence"], 0.9)
        self.assertEqual(result["quality"]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
