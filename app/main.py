"""Beyond Beige Babies — API entry point.

Implemented: /api/health, /api/detect, /api/analyze, /api/room (room assessment).
Planned: /api/babyview (the browser renders it for now) — contract in web/js/api.js.
"""
import io
import json
import os
from typing import Literal

import numpy as np
import torch
from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from . import storage
from .pipeline.config import load_config
from .pipeline.room import MAX_SIDE, analyze_room, remeasure_room
from .pipeline.similarity import find_similar_records, summarize_records
from .pipeline.single import SelectionError, analyze_object, detect_objects, outline_objects, parse_selection
from .pipeline.whitebalance import METHODS, WhiteBalanceError, parse_box

app = FastAPI(title="Beyond Beige Babies API", version="0.3.0")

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


@app.post("/api/outlines")
async def outlines(image: UploadFile = File(...), boxes: str = Form(...)) -> dict:
    try:
        rects = [[float(b[k]) for k in "xywh"] for b in json.loads(boxes)][:20]
    except (ValueError, TypeError, KeyError) as e:
        raise HTTPException(400, "boxes 格式錯誤") from e
    if not all(0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1 for x, y, w, h in rects):
        raise HTTPException(400, "boxes 必須介於 0 與 1 之間")
    return await run_in_threadpool(outline_objects, await _read_upload(image), rects)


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


class RegionInfo(BaseModel):
    source: Literal["detected", "tap", "manual", "merged"]
    label: str = Field(default="", max_length=120)
    label_en: str = Field(default="", max_length=120)
    score: float = Field(default=1, ge=0, le=1)


@app.post("/api/room/remeasure")
async def remeasure(image: UploadFile = File(...), labels: UploadFile = File(...),
                    objects: str = Form(...), age_months: int = Form(6),
                    wb: str = Form("none"), card_box: str = Form("")) -> dict:
    """Original JPEG and one unsigned byte per pixel in the resized room image."""
    if wb not in METHODS:
        raise HTTPException(400, "白平衡設定錯誤")
    try:
        items = json.loads(objects)
        if not isinstance(items, list) or not 1 <= len(items) <= 255:
            raise ValueError
        regions = [RegionInfo(**item).model_dump() for item in items]
    except (TypeError, ValueError) as e:
        raise HTTPException(400, "分區資料格式錯誤") from e
    data = await labels.read(MAX_SIDE * MAX_SIDE + 1)
    if len(data) > MAX_SIDE * MAX_SIDE:
        raise HTTPException(413, "分區圖太大")
    rgb = await _read_upload(image)
    try:
        return await run_in_threadpool(remeasure_room, rgb, max(0, min(60, age_months)), data,
                                       regions, load_config(), wb, parse_box(card_box))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


# ───────────────────────── observation records & similarity ─────────────────────────


def _records_api_enabled() -> None:
    """Server-side records have no per-family accounts, so anyone who can open the app could read or
    delete every family's notes and photos. The web app keeps records on each device instead, and these
    endpoints stay off unless RECORDS_API=1 (e.g. for local development)."""
    if os.environ.get("RECORDS_API", "").strip().lower() not in ("1", "true", "yes", "on"):
        raise HTTPException(404, "伺服器端觀察紀錄已停用，紀錄只存在各自的裝置上")


_RECORDS = [Depends(_records_api_enabled)]


@app.get("/api/records", dependencies=_RECORDS)
def get_records(
    category: str | None = Query(default=None),
    q: str | None = Query(default=None),
    age_min: int | None = Query(default=None, ge=0, le=60),
    age_max: int | None = Query(default=None, ge=0, le=60),
    limit: int = Query(default=200, ge=1, le=500),
) -> dict:
    items = storage.list_records(category=category, q=q, age_min=age_min, age_max=age_max, limit=limit)
    return {"records": items, "total": len(items)}


@app.post("/api/records", status_code=201, dependencies=_RECORDS)
def post_record(payload: dict = Body(...)) -> dict:
    try:
        rec = storage.create_record(payload)
    except storage.RecordValidationError as e:
        raise HTTPException(400, str(e)) from e
    return {"record": rec}


@app.patch("/api/records/{record_id}", dependencies=_RECORDS)
def patch_record(record_id: str, payload: dict = Body(...)) -> dict:
    try:
        rec = storage.update_record(record_id, payload)
    except storage.RecordValidationError as e:
        raise HTTPException(400, str(e)) from e
    if not rec:
        raise HTTPException(404, "找不到這筆觀察紀錄")
    return {"record": rec}


@app.delete("/api/records/{record_id}", dependencies=_RECORDS)
def remove_record(record_id: str) -> dict:
    if not storage.delete_record(record_id):
        raise HTTPException(404, "找不到這筆觀察紀錄")
    return {"deleted": True, "id": record_id}


@app.post("/api/records/similar", dependencies=_RECORDS)
def post_similar_records(payload: dict = Body(...)) -> dict:
    colors = payload.get("colors")
    if not isinstance(colors, list):
        raise HTTPException(400, "colors 必須是陣列")
    limit = int(payload.get("limit", 5) or 5)
    max_de = float(payload.get("max_de", 24.0) or 24.0)
    exclude_id = payload.get("exclude_id")
    all_records = storage.list_records(limit=500)
    matches = find_similar_records(colors, all_records, limit=limit, max_de=max_de, exclude_id=exclude_id)
    return {"matches": matches, "total_records": len(all_records)}


@app.get("/api/records/insights", dependencies=_RECORDS)
def get_record_insights() -> dict:
    all_records = storage.list_records(limit=500)
    return summarize_records(all_records)
