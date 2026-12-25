"""VLM advice API (served behind Caddy at /api/advice).

  GET  /api/advice/health  → { mode, model, ready, loading, error, external, auth }
  POST /api/advice         form: image (jpeg), context (JSON built by web/js/room.js from the room analysis)
                           → { mode, model, summary, suggestions[], activities[], format_ok, elapsed_s }
  POST /api/advice/ask     JSON { question, age_months? }: parenting Q&A grounded in the research notes
                           → { answerable, style, points[{text, source}], sources[], notes[], message, … } (see qa.py)

Photos are processed in memory and never stored. In `agy` mode the photo and context are sent to
Google (Gemini) — the UI tells the user before they press the button. Questions are not stored or logged.
"""
import io
import json
import os
import threading
import time

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError

from .backends import AdviceError, make_backend
from .prompt import (
    SYSTEM,
    SYSTEM_OBJECT,
    build_object_prompt,
    build_user_prompt,
    filter_for_age,
    filter_object_for_age,
    parse_object_response,
    parse_response,
    sanitize_context,
    sanitize_object_context,
)
from .qa import PICK_TOKENS, SYSTEM_COMPOSE, SYSTEM_PICK, build_answer, clean_question, compose_prompt, parse_compose, parse_pick, pick_prompt
from .rag import Index

MAX_UPLOAD = 20 * 1024 * 1024
MAX_SIDE = 1280

app = FastAPI(title="Beyond Beige Babies — VLM advice", version="0.1.0")
backend = make_backend()
index = Index()


@app.on_event("startup")
def _preload() -> None:
    if os.environ.get("VLM_PRELOAD", "true").lower() in ("1", "true", "yes"):
        # one after the other: importing transformers from two threads at once can fail
        threading.Thread(target=lambda: (_safe_index(), _safe_load()), daemon=True).start()


def _safe_load() -> None:
    try:
        backend.load()
    except Exception:  # noqa: BLE001 — reported by /health
        pass


def _safe_index() -> None:
    try:
        index.get()
    except Exception:  # noqa: BLE001 — reported by /health, retried on the next question
        pass


@app.get("/api/advice/health")
def health() -> dict:
    return {
        "mode": backend.mode,
        "model": backend.model_name,
        "ready": backend.ready,
        "loading": backend.loading,
        "error": backend.error,
        "external": backend.mode == "agy",  # photo leaves the server
        "auth": getattr(backend, "auth", None),  # agy: api_key | google_account
        "qa": index.status(),
    }


def _read_image(data: bytes) -> Image.Image:
    try:
        im = Image.open(io.BytesIO(data))
        rot = {3: Image.ROTATE_180, 6: Image.ROTATE_270, 8: Image.ROTATE_90}.get(im.getexif().get(0x0112, 1))
        im = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, "無法讀取這張照片") from e
    if rot is not None:
        im = im.transpose(rot)
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    return im


@app.post("/api/advice")
async def advice(image: UploadFile = File(...), context: str = Form(...)) -> dict:
    data = await image.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "照片太大")
    try:
        ctx = sanitize_context(json.loads(context))
    except (ValueError, TypeError) as e:
        raise HTTPException(400, "context 格式錯誤") from e
    img = _read_image(data)
    started = time.time()
    try:
        raw = await run_in_threadpool(backend.generate, img, SYSTEM, build_user_prompt(ctx))
    except AdviceError as e:
        raise HTTPException(e.status, str(e)) from e
    return {"mode": backend.mode, "model": backend.model_name, **filter_for_age(parse_response(raw), ctx),
            "elapsed_s": round(time.time() - started, 1)}


@app.post("/api/advice/object")
async def object_advice(image: UploadFile = File(...), context: str = Form(...)) -> dict:
    """Generate plain-language explanatory text for a single-object analysis and similar past records."""
    data = await image.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "照片太大")
    try:
        ctx = sanitize_object_context(json.loads(context))
    except (ValueError, TypeError) as e:
        raise HTTPException(400, "context 格式錯誤") from e
    img = _read_image(data)
    started = time.time()
    try:
        raw = await run_in_threadpool(backend.generate, img, SYSTEM_OBJECT, build_object_prompt(ctx))
    except AdviceError as e:
        raise HTTPException(e.status, str(e)) from e
    return {
        "mode": backend.mode,
        "model": backend.model_name,
        **filter_object_for_age(parse_object_response(raw), ctx),
        "elapsed_s": round(time.time() - started, 1),
    }


@app.post("/api/advice/ask")
async def ask(payload: dict = Body(...)) -> dict:
    """Answer a parent's question from the research notes only, with the passages it rests on."""
    try:
        question = clean_question(payload.get("question"))
        age = payload.get("age_months")
        age = None if age is None else max(0, min(60, int(age)))
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e) if "請輸入" in str(e) else "問題格式錯誤") from e
    started = time.time()
    try:
        retriever = await run_in_threadpool(index.get)
    except OSError as e:
        raise HTTPException(503, "找不到研究資料檔，無法回答問題") from e
    passages = [h["passage"] for h in await run_in_threadpool(retriever.search, question, age)]
    style = "pick" if backend.mode == "local" else "compose"
    parsed = {"points": [], "dropped": []}
    if passages:
        label = "" if age is None else ("未滿 1 個月" if age == 0 else f"{age} 個月")
        try:
            if style == "pick":
                prompt, items = pick_prompt(question, label, passages)
                raw = await run_in_threadpool(backend.generate, None, SYSTEM_PICK, prompt, PICK_TOKENS)
                sure = await run_in_threadpool(retriever.sure_sentence, question, [x for _, x in items])
                parsed = parse_pick(raw, items, sure)
            else:
                raw = await run_in_threadpool(backend.generate, None, SYSTEM_COMPOSE, compose_prompt(question, label, passages))
                parsed = parse_compose(raw, passages, question, label)
        except AdviceError as e:
            raise HTTPException(e.status, str(e)) from e
    return {"mode": backend.mode, "model": backend.model_name, **build_answer(question, parsed, passages, style),
            "elapsed_s": round(time.time() - started, 1)}
