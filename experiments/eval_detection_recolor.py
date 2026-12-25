"""因果版本的漏找實驗：同一件玩具，只把顏色換成米色，偵測器還找得到嗎？

拿 Open Images 裡鮮豔（主要彩度 ≥ 40）的玩具，保留每個像素的亮度，只把色相和彩度換成米色
（C* 12、色相 85°），形狀、光影、背景都不變，所以找到率的差別只來自顏色。
  物品變米色：只換遮罩內的像素
  整張變米色：連背景一起換，明暗不變
  只降明暗對比：顏色不變，亮度往淺色壓縮成原本的 35%
  米色＋低對比：兩者都做，接近真正「奶油色房間」的照片
再看不同偵測設定能救回多少。用法同 eval_detection_settings.py。
"""
import collections
import json

import numpy as np
from PIL import Image
from skimage.color import lab2rgb, rgb2lab

from app.pipeline import models
from app.pipeline.room import _keep_detection, _resize

from .eval_detection_chroma import DATA, iou, recall_ci
from .eval_detection_settings import VARIANTS

BEIGE_C, BEIGE_H = 12.0, np.deg2rad(85)
SHOW = ("上線版本（原圖＋快速增強）", "原本（640，conf 0.05）", "conf 0.02，最多 30 框")


def beige(rgb: np.ndarray, mask=None) -> np.ndarray:
    lab = rgb2lab(rgb)
    m = np.ones(rgb.shape[:2], bool) if mask is None else mask
    lab[m, 1], lab[m, 2] = BEIGE_C * np.cos(BEIGE_H), BEIGE_C * np.sin(BEIGE_H)
    return (np.clip(lab2rgb(lab), 0, 1) * 255).astype(np.uint8)


def flat(rgb: np.ndarray, keep: float = 0.35) -> np.ndarray:
    """Pale and low in light/dark contrast, like cream things in front of a cream wall."""
    lab = rgb2lab(rgb)
    lab[..., 0] = np.clip(80 + keep * (lab[..., 0] - np.median(lab[..., 0])), 0, 100)
    return (np.clip(lab2rgb(lab), 0, 1) * 255).astype(np.uint8)


KINDS = ("原本鮮豔", "物品變米色", "整張變米色", "只降明暗對比", "米色＋低對比")


def main() -> None:
    by = collections.defaultdict(list)
    for r in json.loads((DATA / "measured.json").read_text()):
        if r["chroma"] >= 40:
            by[r["image"]].append(r)
    versions = {}
    for i, rows in by.items():
        x = _resize(np.asarray(Image.open(DATA / "images" / f"{i}.jpg").convert("RGB")))
        mask = np.any(models.segment_boxes(x, [r["box"] for r in rows]), axis=0)
        versions[i] = dict(zip(KINDS, (x, beige(x, mask), beige(x), flat(x), flat(beige(x)))))
    n = sum(map(len, by.values()))
    print(f"{n} 件鮮豔玩具，{len(by)} 張照片。每格是找到率和 95% 信賴區間；括號後是和同一設定下原圖的配對差\n")
    rng = np.random.default_rng(0)
    for name in SHOW:
        rows, nbox = {v: [] for v in KINDS}, collections.Counter()
        for i, vs in versions.items():
            for v, x in vs.items():
                dets = [d["box"] for d in VARIANTS[name](x) if _keep_detection(d, x.shape[0] * x.shape[1])]
                nbox[v] += len(dets)
                rows[v] += [{"image": i, "hit": max((iou(r["box"], d) for d in dets), default=0) >= 0.5} for r in by[i]]
        print(name)
        for v in KINDS:
            diff = collections.defaultdict(list)
            for a, b in zip(rows[v], rows[KINDS[0]]):
                diff[a["image"]].append(int(a["hit"]) - int(b["hit"]))
            s = np.array([[sum(d), len(d)] for d in diff.values()], float)
            b = [t[0] / t[1] for t in (s[rng.integers(0, len(s), len(s))].sum(0) for _ in range(2000))]
            print(f"  {v:8s} {recall_ci(rows[v]):18s} {s[:, 0].sum() / s[:, 1].sum():+.0%} [{np.percentile(b, 2.5):+.0%}, {np.percentile(b, 97.5):+.0%}]"
                  f"   {nbox[v] / len(by):.1f} 框／張")


if __name__ == "__main__":
    main()
