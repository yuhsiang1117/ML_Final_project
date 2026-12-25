"""不重新訓練，只調整偵測設定，能不能少漏一點低彩度玩具？

照片依編號分成兩半：dev 用來選設定，test 只用來報告。代價看每張照片多出多少框和時間。
（Open Images 沒有標出照片裡的每一件東西，所以多出來的框不一定是錯的，但在 App 上會讓畫面變亂。）
用法同 eval_detection_chroma.py（要先跑過它，產生 measured.json）。
"""
import collections
import json
import time

import numpy as np
from PIL import Image
from skimage.color import lab2rgb, rgb2lab

from app.pipeline import models
from app.pipeline.room import _keep_detection, _resize

from .eval_detection_chroma import DATA, iou, recall_ci


def boost(rgb: np.ndarray) -> np.ndarray:
    """Stretch chroma and local contrast so pale things stand out (for detection only)."""
    import warnings
    from skimage.exposure import equalize_adapthist
    warnings.filterwarnings("ignore", message="Conversion from CIE-LAB")
    lab = rgb2lab(rgb)
    lab[..., 0] = equalize_adapthist(lab[..., 0] / 100, clip_limit=0.02) * 100
    lab[..., 1:] *= 1.8
    return (np.clip(lab2rgb(lab), 0, 1) * 255).astype(np.uint8)


def predict(rgb, conf=0.05, max_det=20, imgsz=640):
    r = models._get()["world"].predict(rgb[..., ::-1].copy(), conf=conf, iou=0.5, agnostic_nms=True, max_det=max_det,
                                       imgsz=imgsz, device=models._device(), verbose=False)[0]
    return [{"box": b, "score": s} for b, s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]


def union(a, b, max_det=20):
    """Both sets of boxes, dropping the weaker of two that overlap."""
    out = []
    for d in sorted(a + b, key=lambda d: -d["score"]):
        if all(iou(d["box"], k["box"]) < 0.5 for k in out):
            out.append(d)
    return out[:max_det]


VARIANTS = {
    "原本（640，conf 0.05）": lambda x: predict(x),
    "conf 0.03": lambda x: predict(x, conf=0.03),
    "conf 0.02，最多 30 框": lambda x: predict(x, conf=0.02, max_det=30),
    "解析度 960": lambda x: predict(x, imgsz=960),
    "增強後偵測": lambda x: predict(boost(x)),
    "原圖＋增強": lambda x: union(predict(x), predict(boost(x))),
    "上線版本（原圖＋快速增強）": lambda x: models.detect(x),
    "640＋960": lambda x: union(predict(x), predict(x, imgsz=960)),
}


def main() -> None:
    rows = json.loads((DATA / "measured.json").read_text())
    by = collections.defaultdict(list)
    for r in rows:
        by[r["image"]].append(r)
    imgs = {i: _resize(np.asarray(Image.open(DATA / "images" / f"{i}.jpg").convert("RGB"))) for i in by}
    split = lambda i: "dev" if int(i[-1], 16) % 2 == 0 else "test"
    predict(next(iter(imgs.values())))  # warm-up
    print(f"{'':24s}{'':5s}{'低彩度（<20）':20s}{'其他':20s}{'全部':20s}框／張  秒／張")
    for name, f in VARIANTS.items():
        res = {"dev": [], "test": []}
        nbox, t = collections.Counter(), time.time()
        for i, rgb in imgs.items():
            dets = [d["box"] for d in f(rgb) if _keep_detection(d, rgb.shape[0] * rgb.shape[1])]
            nbox[split(i)] += len(dets)
            res[split(i)] += [{**r, "hit": max((iou(r["box"], d) for d in dets), default=0) >= 0.5} for r in by[i]]
        sec = (time.time() - t) / len(imgs)
        for s in ("dev", "test"):
            n = sum(split(i) == s for i in imgs)
            print(f"{name:24s}{s:5s}{recall_ci([r for r in res[s] if r['chroma'] < 20]):20s}{recall_ci([r for r in res[s] if r['chroma'] >= 20]):20s}"
                  f"{recall_ci(res[s]):20s}{nbox[s] / n:4.1f}   {sec:.2f}")


if __name__ == "__main__":
    main()
