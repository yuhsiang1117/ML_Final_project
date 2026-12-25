import base64
import io
import json

import numpy as np
from PIL import Image
from skimage.color import rgb2lab

from . import models
from .analysis import analyze_region
from .color import chroma, color_name_rule, hue, image_lab, lch_to_hex, to_linear
from .room import _keep_detection, _png_b64, _resize

MIN_MASK_PX = 50


class SelectionError(ValueError):
    pass


def parse_selection(text: str) -> dict:
    try:
        sel = json.loads(text)
        kind, x, y = sel["type"], float(sel["x"]), float(sel["y"])
        w, h = (float(sel["w"]), float(sel["h"])) if kind == "box" else (0.0, 0.0)
    except (ValueError, TypeError, KeyError) as e:
        raise SelectionError("selection 格式錯誤") from e
    if kind not in ("point", "box"):
        raise SelectionError("selection 格式錯誤")
    w, h = min(w, 1 - x), min(h, 1 - y)
    if not (0 <= x <= 1 and 0 <= y <= 1 and (kind == "point" or (w > 0 and h > 0))):
        raise SelectionError("selection 必須介於 0 與 1 之間")
    return {"type": kind, "x": x, "y": y, "w": w, "h": h}


def detect_objects(rgb: np.ndarray) -> dict:
    rgb = _resize(rgb)
    H, W = rgb.shape[:2]
    boxes = []
    for d in models.detect(rgb):
        if _keep_detection(d, H * W):
            x1, y1, x2, y2 = d["box"]
            boxes.append({"x": round(x1 / W, 4), "y": round(y1 / H, 4), "w": round((x2 - x1) / W, 4),
                          "h": round((y2 - y1) / H, 4), "label": d["label"], "score": round(d["score"], 3)})
    return {"boxes": boxes}


def outline_objects(rgb: np.ndarray, boxes: list[list[float]]) -> dict:
    """boxes: normalised [x, y, w, h]. Pixel value in the map = position in `boxes`, from 1; smaller objects on top."""
    rgb = _resize(rgb)
    H, W = rgb.shape[:2]
    masks = models.segment_boxes(rgb, [[x * W, y * H, (x + w) * W, (y + h) * H] for x, y, w, h in boxes])
    label_map = np.zeros((H, W), np.uint8)
    for i in sorted(range(len(masks)), key=lambda i: -masks[i].sum()):
        label_map[masks[i]] = i + 1
    return {"label_map": _png_b64(label_map)}


def _mask_png(mask: np.ndarray) -> str:
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[mask] = (255, 111, 69, 255)
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _hex_lab(hex_: str) -> np.ndarray:
    rgb = np.array([int(hex_[i:i + 2], 16) for i in (1, 3, 5)], float) / 255
    return rgb2lab(rgb.reshape(1, 1, 3)).reshape(3)


def suggestions(colors: list[dict], age: int) -> list[dict]:
    colorful = [c for c in colors if chroma(c["lab"]) >= 20]
    if colorful:
        h0 = float(hue(colorful[0]["lab"]))
        gap = lambda a, b: min(abs(a - b), 360 - abs(a - b))
        hues = [h for h in ((h0 + d) % 360 for d in (180, 120, 240))
                if all(gap(float(hue(c["lab"])), h) > 35 for c in colorful)]
    else:
        hues = [35, 95, 285]
    if age <= 1:
        hues = [h for h in hues if not 200 <= h < 290]
        if not any(h >= 345 or h < 50 for h in hues):
            hues.insert(0, 35)
    out = []
    for h in hues:
        hex_ = lch_to_hex(82 if 75 < h < 115 else 52, 70, h)
        out.append({"hex": hex_, "name": color_name_rule(_hex_lab(hex_))})
    if age <= 3:
        out.insert(0, {"hex": "#111111", "name": "黑白對比", "pattern": True})
    return out


def analyze_object(rgb: np.ndarray, age: int, selection: dict, config: dict) -> dict:
    rgb = _resize(rgb)
    H, W = rgb.shape[:2]
    s = selection
    if s["type"] == "box":
        masks = models.segment_boxes(rgb, [[s["x"] * W, s["y"] * H, (s["x"] + s["w"]) * W, (s["y"] + s["h"]) * H]])
    else:
        masks = models.segment_points(rgb, [[s["x"] * W, s["y"] * H]])
    if not masks or masks[0].sum() < MIN_MASK_PX:
        raise SelectionError("切不出這個物件，請點物件的中間再試一次")
    mask = masks[0]
    rgb01 = rgb.astype(np.float32) / 255.0
    res = analyze_region(image_lab(rgb01), to_linear(rgb01), mask, config)
    ys, xs = np.nonzero(mask)
    bbox = {"x": round(xs.min() / W, 4), "y": round(ys.min() / H, 4),
            "w": round((xs.max() - xs.min() + 1) / W, 4), "h": round((ys.max() - ys.min() + 1) / H, 4)}
    return {**res, "suggestions": suggestions(res["colors"], age),
            "mask": {"type": "png", "data": _mask_png(mask), **bbox}}
