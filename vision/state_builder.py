"""Assemble six recognized face grids and validate a complete cube state."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence


FACE_ORDER = "URFDLB"
CENTER_INDEX = {"U": 4, "R": 13, "F": 22, "D": 31, "L": 40, "B": 49}


def rotate_grid_clockwise(values: Sequence, turns: int = 0) -> list:
    """Rotate a 3x3 row-major sequence clockwise by 90-degree turns."""
    if len(values) != 9:
        raise ValueError("a face grid must contain exactly 9 cells")
    result = list(values)
    for _ in range(int(turns) % 4):
        result = [
            result[6], result[3], result[0],
            result[7], result[4], result[1],
            result[8], result[5], result[2],
        ]
    return result


def normalize_face(
    values: Sequence,
    turns: int = 0,
) -> str:
    """Return an uppercase, row-major face string after clockwise rotation."""
    if len(values) != 9:
        raise ValueError("a face grid must contain exactly 9 cells")
    rotated = rotate_grid_clockwise(list(values), turns)
    result = "".join(str(value).strip().upper() for value in rotated)
    if len(result) != 9 or not set(result) <= set(FACE_ORDER):
        raise ValueError("face grid contains an invalid color")
    return result


def assemble_facelet(
    faces: Mapping[str, Sequence],
    rotations: Mapping[str, int] | None = None,
) -> str:
    """Assemble U,R,F,D,L,B faces into a 54-character Kociemba string."""
    rotations = rotations or {}
    missing = [face for face in FACE_ORDER if face not in faces]
    if missing:
        raise ValueError("missing faces: " + ", ".join(missing))
    return "".join(
        normalize_face(faces[face], rotations.get(face, 0))
        for face in FACE_ORDER
    )


def validate_facelet(facelet: str) -> dict:
    """Validate counts, centers and physical cube legality.

    The facelet format is the existing project convention:
    U(0..8), R(9..17), F(18..26), D(27..35), L(36..44), B(45..53),
    with each face stored row-major from the observer's point of view.
    """
    normalized = str(facelet).strip().upper()
    errors: list[str] = []
    codes: list[str] = []

    if len(normalized) != 54:
        return {
            "valid": False,
            "facelet": normalized,
            "stage": "length",
            "error_codes": ["length"],
            "errors": [f"盘面共需 54 格，当前为 {len(normalized)} 格"],
        }
    if not set(normalized) <= set(FACE_ORDER):
        invalid = "".join(sorted(set(normalized) - set(FACE_ORDER)))
        return {
            "valid": False,
            "facelet": normalized,
            "stage": "characters",
            "error_codes": ["characters"],
            "errors": [f"包含无法识别的颜色字符：{invalid}"],
        }

    counts = Counter(normalized)
    wrong_counts = [face for face in FACE_ORDER if counts[face] != 9]
    if wrong_counts:
        detail = "，".join(f"{face}={counts[face]}" for face in FACE_ORDER)
        return {
            "valid": False,
            "facelet": normalized,
            "stage": "counts",
            "error_codes": ["counts"],
            "errors": [f"每种颜色必须恰好出现 9 次，当前为：{detail}"],
        }

    center_errors = [
        face for face, index in CENTER_INDEX.items() if normalized[index] != face
    ]
    if center_errors:
        detail = "，".join(
            f"{face} 面中心当前是 {normalized[CENTER_INDEX[face]]}"
            for face in center_errors
        )
        return {
            "valid": False,
            "facelet": normalized,
            "stage": "centers",
            "error_codes": ["centers"],
            "errors": [f"中心颜色与标准配色不符：{detail}"],
        }

    try:
        from kociemba.pykociemba.facecube import FaceCube

        cube = FaceCube(normalized).toCubieCube()
        code = int(cube.verify())
    except Exception as exc:
        return {
            "valid": False,
            "facelet": normalized,
            "stage": "cubies",
            "error_codes": ["cubies"],
            "errors": [f"无法把颜色盘面解析成合法角块与棱块：{exc}"],
        }

    code_messages = {
        -2: "棱块组合不合法：存在重复或缺失的棱块，请重点检查每条棱的两色组合",
        -3: "棱块翻转方向不合法：至少需要翻转一个棱块",
        -4: "角块组合不合法：存在重复或缺失的角块，请重点检查每个角的三色组合",
        -5: "角块扭转方向不合法：至少需要扭转一个角块",
        -6: "角块与棱块的置换奇偶性不一致，通常表示至少有一组色块装反",
    }
    if code != 0:
        message = code_messages.get(code, f"物理合法性检查失败（错误码 {code}）")
        return {
            "valid": False,
            "facelet": normalized,
            "stage": "solvability",
            "error_codes": [f"cubie_{code}"],
            "errors": [message],
            "verification_code": code,
        }

    return {
        "valid": True,
        "facelet": normalized,
        "stage": "complete",
        "error_codes": [],
        "errors": [],
        "verification_code": 0,
    }

