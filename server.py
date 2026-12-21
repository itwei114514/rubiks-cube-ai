"""Web UI backend: serves the 3D cube page and solves scrambles with the trained
diffusion-distance ResMLP + beam search agent.

Run (from the project directory, using the project venv):
    python server.py
Then open http://127.0.0.1:8000/
"""
from __future__ import annotations

import os
import sys
import threading
import socket
from io import BytesIO

import torch
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from config import Config
from cube import state as C
from solve.agent import CubeAgent
from vision.grid_color import recognize_aligned_face
from vision.state_builder import validate_facelet

app = FastAPI(title="Rubik's Cube AI")
cfg = Config()
agent = CubeAgent([cfg.primary_ckpt], cfg)
MAX_UPLOAD_BYTES = 12 * 1024 * 1024


class SolveReq(BaseModel):
    scramble: str = ""
    beam: int = 4096


class FaceletReq(BaseModel):
    facelet: str = ""
    beam: int = 4096


class ValidateReq(BaseModel):
    facelet: str = ""


def api_error(message: str, status_code: int = 400, **extra):
    return JSONResponse(
        status_code=status_code,
        content={"ok": False, "error": message, **extra},
    )


def lan_addresses() -> list[str]:
    addresses: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = info[4][0]
            if not address.startswith("127."):
                addresses.add(address)
    except OSError:
        pass
    return sorted(addresses)


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE, "ui", "index.html"))


app.mount("/ui", StaticFiles(directory=os.path.join(BASE, "ui")), name="ui")


@app.get("/api/scramble")
def scramble(n: int = 22):
    return {"scramble": C.random_scramble_str(n)}


@app.get("/api/network")
def network(port: int = 8000):
    return {
        "port": port,
        "addresses": [
            f"http://{address}:{port}" for address in lan_addresses()
        ],
    }


@app.post("/api/vision/recognize")
@app.post("/api/vision/recognize_grid")
def recognize_grid_face(
    image: UploadFile = File(...),
    face: str | None = Form(None),
    rotation: int = Form(0),
):
    """Recognize one face by direct 3x3 pixel statistics (no neural network)."""
    payload = image.file.read(MAX_UPLOAD_BYTES + 1)
    if not payload:
        return api_error("上传的图片为空")
    if len(payload) > MAX_UPLOAD_BYTES:
        return api_error("图片超过 12 MB，请使用相机原图的居中裁切版本", status_code=413)
    try:
        with Image.open(BytesIO(payload)) as source:
            rgb = source.convert("RGB")
            result = recognize_aligned_face(
                rgb,
                expected_face=face,
                rotation=rotation,
            )
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        return api_error(f"无法识别这张图片：{exc}")
    return {"ok": True, **result}


@app.post("/api/validate_facelet")
def validate_imported_facelet(req: ValidateReq):
    """Check counts, centers and full physical solvability."""
    return validate_facelet(req.facelet)


@app.post("/api/solve")
def solve(req: SolveReq):
    moves = C.parse_scramble(req.scramble) if req.scramble.strip() else []
    st = torch.tensor(C.solved_stickers(), dtype=torch.int64)
    st = C.apply_moves(st, moves)
    beam = min(5120, max(1, int(req.beam)))
    sol = agent.solve(st, beam=beam, max_depth=cfg.max_depth)
    if sol is None:
        return {"moves": [], "length": 0, "solved": False,
                "error": "未找到解（100 步窗口内）"}
    end = C.apply_moves(st, sol)
    solved = bool(C.is_solved(end))
    return {"moves": sol, "length": len(sol), "solved": solved}


@app.post("/api/solve_facelet")
def solve_facelet(req: FaceletReq):
    s = req.facelet.strip().upper()
    validation = validate_facelet(s)
    if not validation["valid"]:
        return {
            "moves": [],
            "length": 0,
            "solved": False,
            "error": validation["errors"][0],
            "validation": validation,
        }
    st = C.from_kociemba(s)
    beam = min(5120, max(1, int(req.beam)))
    sol = agent.solve(st, beam=beam, max_depth=cfg.max_depth)
    if sol is None:
        return {"moves": [], "length": 0, "solved": False,
                "error": "未找到解（可能无解，或 100 步窗口内未找到）"}
    end = C.apply_moves(st, sol)
    solved = bool(C.is_solved(end))
    return {"moves": sol, "length": len(sol), "solved": solved}


@app.post("/api/shutdown")
def shutdown(request: Request):
    """Gracefully stop the web server (used by the in-page close button)."""
    forwarded_headers = {
        "forwarded",
        "x-forwarded-for",
        "cf-connecting-ip",
        "true-client-ip",
    }
    if any(name in request.headers for name in forwarded_headers):
        return JSONResponse(
            status_code=403,
            content={"ok": False, "error": "公网访问时不允许远程关闭服务"},
        )
    threading.Timer(0.3, lambda: os._exit(0)).start()
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("RUBIK_HOST", "0.0.0.0")
    port = int(os.getenv("RUBIK_PORT", "8000"))
    print(f"电脑访问: http://127.0.0.1:{port}", flush=True)
    for url in [f"http://{address}:{port}" for address in lan_addresses()]:
        print(f"手机访问: {url}", flush=True)
    uvicorn.run(app, host=host, port=port)
