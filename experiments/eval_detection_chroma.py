"""淡色玩具是不是比較容易被漏找？用 Open Images 驗證集的玩具框評估 App 的物件偵測。

每個玩具：用標註框讓 MobileSAM 切出遮罩，照 App 的方法量主要彩度、亮度和與背景的色差；
偵測器（App 原本的設定：只看原圖一次）只要有一個框和標註 IoU ≥ 0.5，不論類別名稱，就算找到。
不計入：群組框（IsGroupOf）和小於畫面 0.3% 的物品（App 本來就會忽略）。
信賴區間以照片為單位做 bootstrap；迴歸同時放入大小、遮擋、同張照片的玩具數，避免把別的原因算到彩度頭上。

準備資料：python3 experiments/fetch_open_images_toys.py
用法：docker compose -f docker/compose.yaml exec api python -m experiments.eval_detection_chroma
"""
import collections
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from app.pipeline import models
from app.pipeline.analysis import analyze_region
from app.pipeline.models import box_iou as iou
from app.pipeline.color import image_lab, to_linear
from app.pipeline.config import load_config
from app.pipeline.room import MIN_AREA, _keep_detection, _resize

DATA = Path(__file__).resolve().parents[1] / "data" / "public" / "open_images_toys"
GROUPS = ("低彩度・淺色", "低彩度・深色", "中彩度", "高彩度")


def group(c: float, light: float) -> str:
    if c < 20:
        return GROUPS[0] if light >= 60 else GROUPS[1]
    return GROUPS[2] if c < 40 else GROUPS[3]


def load() -> dict[str, list[dict]]:
    by = collections.defaultdict(list)
    for b in csv.DictReader((DATA / "boxes.csv").open(encoding="utf-8")):
        by[b["ImageID"]].append(b)
    return by


def measure() -> list[dict]:
    """One row per toy: colour, context and the best IoU among the app's detections. Cached."""
    cache = DATA / "measured.json"
    if cache.exists():
        return json.loads(cache.read_text())
    cfg, out = load_config(), []
    for img, boxes in load().items():
        rgb = _resize(np.asarray(Image.open(DATA / "images" / f"{img}.jpg").convert("RGB")))
        H, W = rgb.shape[:2]
        gts = []
        for b in boxes:
            x1, x2, y1, y2 = float(b["XMin"]) * W, float(b["XMax"]) * W, float(b["YMin"]) * H, float(b["YMax"]) * H
            if b["IsGroupOf"] != "1" and (x2 - x1) * (y2 - y1) >= MIN_AREA * W * H:
                gts.append((b, [x1, y1, x2, y2]))
        if not gts:
            continue
        rgb01 = rgb.astype(np.float32) / 255
        lab, lin = image_lab(rgb01), to_linear(rgb01)
        dets = [d["box"] for d in models.detect(rgb, enhanced=False) if _keep_detection(d, H * W)]
        for (b, box), mask in zip(gts, models.segment_boxes(rgb, [g[1] for g in gts])):
            if mask.sum() < 50:
                continue
            f = analyze_region(lab, lin, mask, cfg)["features"]
            out.append({"image": img, "box": box, "size": [W, H], "chroma": f["chroma_main"], "delta_e": f.get("object_bg_delta_e"),
                        "light": float(np.median(lab[..., 0][mask])), "area": (box[2] - box[0]) * (box[3] - box[1]) / (W * H),
                        "occluded": b["IsOccluded"] == "1" or b["IsTruncated"] == "1", "n": len(gts),
                        "iou": max((iou(box, d) for d in dets), default=0.0)})
    cache.write_text(json.dumps(out))
    return out


def recall_ci(rows: list[dict], key="hit", rounds=2000) -> str:
    if not rows:
        return "–"
    by = collections.defaultdict(list)
    for r in rows:
        by[r["image"]].append(r[key])
    s = np.array([[sum(v), len(v)] for v in by.values()], float)
    rng = np.random.default_rng(0)
    b = [t[0] / t[1] for t in (s[rng.integers(0, len(s), len(s))].sum(0) for _ in range(rounds))]
    return f"{s[:, 0].sum() / s[:, 1].sum():.0%} [{np.percentile(b, 2.5):.0%}, {np.percentile(b, 97.5):.0%}]"


def main() -> None:
    from sklearn.linear_model import LogisticRegression
    rows = measure()
    for r in rows:
        r["hit"] = r["iou"] >= 0.5
        r["group"] = group(r["chroma"], r["light"])
    print(f"{len(rows)} 件玩具，{len({r['image'] for r in rows})} 張照片；整體找到 {recall_ci(rows)}\n")
    for g in GROUPS:
        x = [r for r in rows if r["group"] == g]
        print(f"{g:8s} {len(x):4d} 件  找到 {recall_ci(x)}  面積中位數 {np.median([r['area'] for r in x]):.0%}")
    print()
    for lo, hi, name in ((0, 15, "和背景很像（ΔE00 < 15）"), (15, 30, "15–30"), (30, 999, "差很多（≥ 30）")):
        x = [r for r in rows if r["delta_e"] is not None and lo <= r["delta_e"] < hi]
        print(f"{name:20s} {len(x):4d} 件  找到 {recall_ci(x)}")

    # Odds ratios with everything in one model; cluster bootstrap over photos
    use = [r for r in rows if r["delta_e"] is not None]
    names = ["主要彩度（每 +20）", "與背景色差（每 +10）", "亮度 L*（每 +20）", "面積加倍", "被遮擋或截斷", "同張玩具數加倍"]
    X = np.array([[r["chroma"] / 20, r["delta_e"] / 10, r["light"] / 20, np.log2(r["area"]), r["occluded"], np.log2(r["n"])] for r in use], float)
    y = np.array([r["hit"] for r in use])
    imgs = np.array([r["image"] for r in use])
    idx = {i: np.flatnonzero(imgs == i) for i in set(imgs)}
    fit = lambda s: LogisticRegression(C=1e6, max_iter=2000).fit(X[s], y[s]).coef_[0]
    base, rng, keys = fit(np.arange(len(y))), np.random.default_rng(0), sorted(idx)
    boot = np.array([fit(np.concatenate([idx[k] for k in rng.choice(keys, len(keys))])) for _ in range(500)])
    print("\n找到的勝算比（>1 代表比較容易被找到）")
    for j, n in enumerate(names):
        lo, hi = np.exp(np.percentile(boot[:, j], [2.5, 97.5]))
        print(f"  {n:14s} {np.exp(base[j]):.2f} [{lo:.2f}, {hi:.2f}]{'  *' if lo > 1 or hi < 1 else ''}")


if __name__ == "__main__":
    main()
