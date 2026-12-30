"""Room assessment: find the objects in a room photo, cut each one out, analyse its colours,
and summarise the room as a whole.

Steps
  1. YOLO-World proposes objects (furniture, toys, textiles); the user can add missed ones by tapping.
  2. MobileSAM turns each box / tap into a mask.
  3. Overlaps are resolved so every pixel belongs to at most one object (smaller objects win,
     e.g. a toy lying on a sofa); objects left mostly hidden are dropped.
  4. Each object gets the same colour analysis as the single-object flow (analysis.py).
  5. Room summary: area-weighted palette, infant colour categories present, low-chroma share,
     and per-stage visibility.
"""
import base64
import io

import numpy as np
from PIL import Image

from . import models
from .analysis import LEVELS, analyze_region, dominant_colors
from .color import (INFANT_CATEGORIES, INFANT_HUES, chroma, chroma_level, color_name, image_lab,
                    infant_category, lab_to_hex, lch_to_hex, to_linear)
from .config import stage_for
from .whitebalance import white_balance

MAX_SIDE = 1024
MIN_AREA = 0.003      # objects smaller than 0.3 % of the image are ignored
MIN_VISIBLE = 0.35    # drop an object if less than 35 % of its mask is left after overlaps
LARGE_BOX = 0.3       # boxes covering > 30 % of the image need a higher score …
LARGE_MIN_SCORE = 0.15  # … otherwise they are usually the floor or a wall mistaken for furniture


def _keep_detection(d: dict, total: float) -> bool:
    x1, y1, x2, y2 = d["box"]
    area = (x2 - x1) * (y2 - y1)
    if area < MIN_AREA * total:
        return False
    return not (area > LARGE_BOX * total and d["score"] < LARGE_MIN_SCORE)


def _resize(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    if s == 1.0:
        return rgb
    return np.asarray(Image.fromarray(rgb).resize((round(w * s), round(h * s)), Image.LANCZOS))


def _png_b64(label_map: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(label_map.astype(np.uint8)).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _resolve_overlaps(cands: list[dict], shape) -> tuple[np.ndarray, list[dict]]:
    """Paint masks largest-first so smaller objects end up on top; keep objects still mostly visible."""
    order = sorted(range(len(cands)), key=lambda i: -cands[i]["mask"].sum())
    owner = np.full(shape, -1, dtype=np.int32)
    for i in order:
        owner[cands[i]["mask"]] = i
    kept, label_map = [], np.zeros(shape, dtype=np.uint8)
    total = shape[0] * shape[1]
    for i in order:
        own = owner == i
        if own.sum() < MIN_AREA * total or own.sum() < MIN_VISIBLE * cands[i]["mask"].sum():
            continue
        kept.append({**cands[i], "mask": own})
    kept.sort(key=lambda o: -o["mask"].sum())
    for idx, o in enumerate(kept[:250], start=1):
        label_map[o["mask"]] = idx
    return label_map, kept[:250]


def _suggestions(present: dict, age: int, config: dict) -> list[dict]:
    """Infant colour categories the room is missing (or very low on)."""
    out = []
    for cat in INFANT_CATEGORIES:
        if present.get(cat, 0) < 0.02:
            h = INFANT_HUES[cat]
            hex_ = lch_to_hex(82 if cat == "黃" else 52, 70, h)
            out.append({"hex": hex_, "name": cat, "category": cat})
    if age <= 1:  # research: newborns respond to red more than blue
        out = [s for s in out if s["category"] != "藍"]
    if age <= 3:
        out.insert(0, {"hex": "#111111", "name": "黑白對比", "pattern": True})
    return out


def analyze_room(rgb: np.ndarray, age: int, points: list[list[float]], config: dict,
                 wb: str = "none", card_box: list[float] | None = None) -> dict:
    """rgb: H×W×3 uint8 (orientation already applied). points: normalised [x, y] taps."""
    rgb = _resize(rgb)
    H, W = rgb.shape[:2]
    total = H * W
    rgb01, wb_info = white_balance(rgb.astype(np.float32) / 255.0, wb, card_box)

    # 1–2. propose and segment
    dets = [d for d in models.detect(rgb) if _keep_detection(d, total)]
    masks = models.segment_boxes(rgb, [d["box"] for d in dets])
    cands = [{**d, "source": "detected", "mask": m} for d, m in zip(dets, masks)]
    px_points = [[x * W, y * H] for x, y in points]
    for (x, y), m in zip(points, models.segment_points(rgb, px_points)):
        cands.append({"box": None, "label": "點選的物件", "label_en": "tapped", "score": 1.0,
                      "source": "tap", "mask": m})

    # 3. one owner per pixel
    label_map, objs = _resolve_overlaps(cands, (H, W))
    return _measure_room(rgb01, wb_info, label_map, objs, age, config)


def remeasure_room(rgb: np.ndarray, age: int, labels: bytes, objects: list[dict], config: dict,
                   wb: str = "none", card_box: list[float] | None = None) -> dict:
    """Use the edited, exclusive masks directly. IDs are 1-based, zero is background."""
    rgb = _resize(rgb)
    h, w = rgb.shape[:2]
    if len(labels) != h * w:
        raise ValueError("分區圖尺寸與照片不符")
    label_map = np.frombuffer(labels, dtype=np.uint8).reshape(h, w)
    counts = np.bincount(label_map.ravel(), minlength=len(objects) + 1)
    if len(counts) != len(objects) + 1 or np.any(counts[1:] < 20):
        raise ValueError("分區編號錯誤或範圍太小")
    rgb01, wb_info = white_balance(rgb.astype(np.float32) / 255.0, wb, card_box)
    return _measure_room(rgb01, wb_info, label_map, objects, age, config)


def _measure_room(rgb01, wb_info, label_map, objs, age, config):
    H, W = label_map.shape
    total = H * W

    # 4. per-object colour analysis
    lab = image_lab(rgb01)
    lin = to_linear(rgb01)
    objects = []
    for idx, o in enumerate(objs, start=1):
        mask = label_map == idx
        ys, xs = np.nonzero(mask)
        res = analyze_region(lab, lin, mask, config)
        label = o["label"]
        if o["source"] in ("manual", "merged"):
            shares = {}
            for c in res["colors"]:
                shares[c["name"]] = shares.get(c["name"], 0) + c["ratio"]
            main = max(shares, key=shares.get)
            label = "多色物件" if len(shares) > 1 and shares[main] <= 0.5 else main.removesuffix("色") + "色物品"
        objects.append({
            "id": idx, "label": label, "label_en": o["label_en"], "source": o["source"],
            "score": round(o["score"], 3),
            "bbox": [round(xs.min() / W, 4), round(ys.min() / H, 4),
                     round((xs.max() - xs.min() + 1) / W, 4), round((ys.max() - ys.min() + 1) / H, 4)],
            "centroid": [round(xs.mean() / W, 4), round(ys.mean() / H, 4)],
            **res,
        })

    # 5. room summary
    T = config["thresholds"]
    C_img = chroma(lab)
    obj_px = label_map > 0
    obj_area = float(obj_px.sum()) or 1.0
    counts = np.bincount(label_map.ravel())
    weights = {o["id"]: float(counts[o["id"]]) for o in objects}

    cat_share: dict[str, float] = {}
    palette_in = []
    for o in objects:
        for c in o["colors"]:
            w = weights[o["id"]] * c["ratio"] / obj_area
            palette_in.append((np.array(c["lab"]), w))
            if c["infant_category"]:
                cat_share[c["infant_category"]] = cat_share.get(c["infant_category"], 0) + w

    palette = []
    if palette_in:
        # weighted re-clustering of all object colours → room palette
        reps = np.repeat(np.array([p[0] for p in palette_in]),
                         np.maximum(1, np.round(np.array([p[1] for p in palette_in]) * 400)).astype(int), axis=0)
        for c in dominant_colors(reps, k=min(8, len(palette_in)), min_ratio=0.03):
            cc = float(chroma(c["lab"]))
            palette.append({"hex": lab_to_hex(c["lab"]), "name": color_name(c["lab"]),
                            "ratio": round(float(c["ratio"]), 4),
                            "chroma_level": chroma_level(cc, T["low_chroma"], T["vivid"]),
                            "infant_category": infant_category(c["lab"], T["infant_category_min_chroma"])})

    def stage_level(stage_id: str) -> str:
        if not objects:
            return "low"
        score = sum(weights[o["id"]] * LEVELS.index(o["visibility"][stage_id]) for o in objects) / obj_area
        return "high" if score >= 1.5 else "mid" if score >= 0.75 else "low"

    low_obj_area = sum(weights[o["id"]] for o in objects if "low_chroma" in o["conditions"])
    stage = stage_for(config, age)
    room = {
        "n_objects": len(objects),
        "object_coverage": round(obj_area / total if objects else 0.0, 4),
        "low_chroma_share_image": round(float((C_img < T["low_chroma"]).mean()), 4),
        "low_chroma_share_objects": round(low_obj_area / obj_area if objects else 0.0, 4),
        "vivid_share_objects": round(float((C_img[obj_px] >= T["vivid"]).mean()) if objects else 0.0, 4),
        "infant_categories": {k: round(v, 4) for k, v in sorted(cat_share.items(), key=lambda kv: -kv[1])},
        "palette": palette,
        "visibility": {s["id"]: stage_level(s["id"]) for s in config["stages"]},
        "level_counts": {lvl: sum(o["visibility"][stage["id"]] == lvl for o in objects) for lvl in LEVELS},
    }
    return {
        "width": W, "height": H,
        "label_map": _png_b64(label_map),
        "objects": objects,
        "room": room,
        "suggestions": _suggestions(cat_share, age, config),
        "white_balance": wb_info,
    }
