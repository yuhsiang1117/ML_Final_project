"""Beyond Beige Babies — API entry point.

Implemented: /api/health, /api/detect, /api/analyze, /api/room (room assessment).
Planned: /api/babyview (the browser renders it for now) — contract in web/js/api.js.
"""
import io
import json

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError

from .pipeline.config import load_config
from .pipeline.room import analyze_room
from .pipeline.single import SelectionError, analyze_object, detect_objects, parse_selection
from .pipeline.whitebalance import METHODS, WhiteBalanceError, parse_box

app = FastAPI(title="Beyond Beige Babies API", version="0.2.0")

MAX_UPLOAD = 25 * 1024 * 1024


@app.get("/api/health")
def health() -> dict:
    cuda = torch.cuda.is_available()
    return {
        "status": "ok",
        "torch": torch.__version__,
        "cuda": cuda,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
    }


def _read_image(data: bytes) -> np.ndarray:
    """Decode an upload to RGB uint8, applying the EXIF orientation by hand
    (some phone exports carry malformed EXIF that PIL's exif_transpose rejects)."""
    try:
        im = Image.open(io.BytesIO(data))
        rot = {3: Image.ROTATE_180, 6: Image.ROTATE_270, 8: Image.ROTATE_90}.get(im.getexif().get(0x0112, 1))
        im = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, "無法讀取這張照片") from e
    return np.asarray(im.transpose(rot) if rot is not None else im)


async def _read_upload(image: UploadFile) -> np.ndarray:
    data = await image.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "照片太大")
    return _read_image(data)


@app.post("/api/detect")
async def detect(image: UploadFile = File(...)) -> dict:
    return await run_in_threadpool(detect_objects, await _read_upload(image))


@app.post("/api/analyze")
async def analyze(image: UploadFile = File(...), age_months: int = Form(6), selection: str = Form(...)) -> dict:
    try:
        sel = parse_selection(selection)
    except SelectionError as e:
        raise HTTPException(400, str(e)) from e
    rgb = await _read_upload(image)
    try:
        return await run_in_threadpool(analyze_object, rgb, max(0, min(60, age_months)), sel, load_config())
    except SelectionError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/api/room")
async def room(image: UploadFile = File(...), age_months: int = Form(6), points: str = Form("[]"),
               wb: str = Form("none"), card_box: str = Form("")) -> dict:
    """Room assessment. `points` = JSON list of normalised [x, y] taps for objects the detector missed.
    Photos are processed in memory and not stored."""
    data = await image.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "照片太大")
    try:
        pts = [[float(x), float(y)] for x, y in json.loads(points)][:20]
    except (ValueError, TypeError) as e:
        raise HTTPException(400, "points 格式錯誤") from e
    if not all(0 <= x <= 1 and 0 <= y <= 1 for x, y in pts):
        raise HTTPException(400, "points 必須介於 0 與 1 之間")
    if wb not in METHODS:
        raise HTTPException(400, f"wb 必須是 {', '.join(METHODS)} 其中之一")
    rgb = _read_image(data)
    age = max(0, min(60, age_months))
    try:
        return await run_in_threadpool(analyze_room, rgb, age, pts, load_config(), wb, parse_box(card_box))
    except WhiteBalanceError as e:
        raise HTTPException(400, str(e)) from e
