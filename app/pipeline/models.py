"""YOLO-World (open-vocabulary detection) and MobileSAM (promptable segmentation), loaded lazily
once per process. Ultralytics treats numpy images as BGR."""
import os
import threading
from pathlib import Path

import numpy as np

WEIGHTS_DIR = Path(os.environ.get("WEIGHTS_DIR", Path.home() / ".cache" / "weights"))

# English prompt → Chinese label shown in the app
VOCAB = {
    "sofa": "沙發", "chair": "椅子", "bed": "床", "crib": "嬰兒床", "table": "桌子", "cabinet": "櫃子",
    "shelf": "層架", "rug": "地毯", "play mat": "遊戲墊", "curtain": "窗簾", "pillow": "枕頭",
    "blanket": "毯子", "lamp": "燈", "storage basket": "收納籃", "high chair": "餐椅", "toy": "玩具",
    "stuffed animal": "絨毛玩具", "ball": "球", "toy blocks": "積木", "stacking rings": "疊疊樂",
    "book": "書", "doll": "娃娃", "toy car": "玩具車", "cup": "杯子", "bottle": "奶瓶／水瓶",
    "bag": "包包", "box": "盒子",
}
CLASSES = list(VOCAB)

_lock = threading.Lock()
_models: dict = {}


def _device() -> int | str:
    import torch
    return 0 if torch.cuda.is_available() else "cpu"


def _get():
    with _lock:
        if not _models:
            from ultralytics import SAM, YOLOWorld
            WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            world = YOLOWorld(str(WEIGHTS_DIR / "yolov8s-worldv2.pt"))
            world.set_classes(CLASSES)
            _models["world"] = world
            _models["sam"] = SAM(str(WEIGHTS_DIR / "mobile_sam.pt"))
            _models["device"] = _device()
        return _models


def enhance(rgb: np.ndarray) -> np.ndarray:
    """A copy with stronger local contrast and colour. For finding objects only, never for measuring them."""
    import cv2
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lo, hi = np.percentile(lab[::4, ::4, 0], (0.5, 99.5))  # washed-out photos use only part of the range
    stretch = np.clip((np.arange(256) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    lab[..., 0] = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8)).apply(cv2.LUT(lab[..., 0], stretch))
    lab[..., 1:] = np.clip((lab[..., 1:].astype(np.float32) - 128) * 1.8 + 128, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def box_iou(a: list[float], b: list[float]) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def merge_detections(a: list[dict], b: list[dict], max_det: int) -> list[dict]:
    """Both sets, best score first; of two boxes on the same thing the more confident one stays."""
    out = []
    for d in sorted(a + b, key=lambda d: -d["score"]):
        if all(box_iou(d["box"], k["box"]) < 0.5 for k in out):
            out.append(d)
    return out[:max_det]


def detect(rgb: np.ndarray, conf: float = 0.05, max_det: int = 20, enhanced: bool = True) -> list[dict]:
    """Returns [{box: [x1,y1,x2,y2] px, label, label_en, score}] sorted by score.

    Cream things in front of a cream wall are easily missed: with the shape unchanged, recall fell from
    74 % to 53 % (experiments/eval_detection_recolor.py). So the photo is searched twice, as it is and
    with enhanced contrast, which brings that back to 68 %.
    """
    m = _get()
    images = [rgb, enhance(rgb)] if enhanced else [rgb]
    with _lock:
        results = m["world"].predict([x[..., ::-1].copy() for x in images], conf=conf, iou=0.5, agnostic_nms=True,
                                     max_det=max_det, device=m["device"], verbose=False)
    found = []
    for r in results:
        ds = []
        for cls, score, box in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            en = CLASSES[int(cls)]
            ds.append({"box": [float(v) for v in box], "label": VOCAB[en], "label_en": en, "score": float(score)})
        found.append(ds)
    return merge_detections(found[0], found[1] if enhanced else [], max_det)


def segment_boxes(rgb: np.ndarray, boxes: list[list[float]]) -> list[np.ndarray]:
    if not boxes:
        return []
    m = _get()
    with _lock:
        r = m["sam"](rgb[..., ::-1].copy(), bboxes=boxes, device=m["device"], verbose=False)[0]
    return [mk.astype(bool) for mk in r.masks.data.cpu().numpy()]


def segment_points(rgb: np.ndarray, points: list[list[float]]) -> list[np.ndarray]:
    """One mask per positive point (each point is a separate object)."""
    m = _get()
    masks = []
    for x, y in points:
        with _lock:
            r = m["sam"](rgb[..., ::-1].copy(), points=[[x, y]], labels=[1], device=m["device"], verbose=False)[0]
        if r.masks is not None and len(r.masks.data):
            masks.append(r.masks.data[0].cpu().numpy().astype(bool))
    return masks
