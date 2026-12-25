"""產生盲標用的縮圖表：每格是一件切割好的物品（背景變暗），只顯示編號，不顯示類別、量測值或任何演算法的輸出。

輸出 data/public/open_images_colors/sheets/：objects_*.jpg（全部物品，隨機順序）、repeat_*.jpg（隨機 60 件重標一次，看前後是否一致）、
team_*.jpg（團隊的 50 張不重複照片，用來和人工標註比較）；masks/ 是遮罩，order.json 是編號對照（標完才看）。
用法：docker compose -f docker/compose.yaml exec api python -m experiments.label_colors
"""
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.pipeline import models
from app.pipeline.room import _resize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/public/open_images_colors"
TOYS = ROOT / "data/public/open_images_toys"
TILE, COLS, ROWS = 300, 6, 4


def photo(i: str) -> Path:
    p = DATA / "images" / f"{i}.jpg"
    return p if p.exists() else TOYS / "images" / f"{i}.jpg"


def objects() -> list[dict]:
    return list(csv.DictReader((DATA / "boxes.csv").open(encoding="utf-8")))


def tile(rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    ys, xs = np.nonzero(mask)
    pad = int(.08 * max(np.ptp(xs), np.ptp(ys))) + 4
    y0, y1, x0, x1 = max(0, ys.min() - pad), ys.max() + pad, max(0, xs.min() - pad), xs.max() + pad
    dim = (rgb * .25 + 40).astype(np.uint8)
    return Image.fromarray(np.where(mask[..., None], rgb, dim)[y0:y1, x0:x1])


def sheets(tiles: list[Image.Image], name: str) -> None:
    font, n = ImageFont.load_default(22), COLS * ROWS
    for s in range(0, len(tiles), n):
        out = Image.new("RGB", (COLS * TILE, ROWS * (TILE + 26)), "#777777")
        d = ImageDraw.Draw(out)
        for k, t in enumerate(tiles[s:s + n]):
            t = t.copy()
            t.thumbnail((TILE - 6, TILE - 6))
            x, y = k % COLS * TILE, k // COLS * (TILE + 26)
            d.text((x + 4, y), str(s + k + 1), fill="white", font=font)
            out.paste(t, (x + 3, y + 26))
        out.save(DATA / "sheets" / f"{name}_{s // n + 1:02d}.jpg", quality=90)


def main() -> None:
    for d in ("sheets", "masks"):
        (DATA / d).mkdir(exist_ok=True)
    tiles = {}
    for b in objects():
        i = b["ImageID"]
        rgb = _resize(np.asarray(Image.open(photo(i)).convert("RGB")))
        H, W = rgb.shape[:2]
        box = [float(b["XMin"]) * W, float(b["YMin"]) * H, float(b["XMax"]) * W, float(b["YMax"]) * H]
        m = models.segment_boxes(rgb, [box])[0]
        if m.sum() < 400:
            print("skipped", i)
            continue
        cv2.imwrite(str(DATA / "masks" / f"{i}.png"), m.astype(np.uint8) * 255)
        tiles[i] = tile(rgb, m)
    rng = random.Random(1)
    order = sorted(tiles)
    rng.shuffle(order)
    repeat = rng.sample(order, 60)
    sheets([tiles[i] for i in order], "objects")
    sheets([tiles[i] for i in repeat], "repeat")

    from experiments.eda_labels import open_oriented
    seen, team = set(), []
    for r in json.loads((ROOT / "data/eda/features.json").read_text()):
        if r["dup_group"] not in seen:
            seen.add(r["dup_group"])
            team.append(r["file"])
    rng.shuffle(team)
    folder = next((ROOT / "data").glob("照片標註_*")) / "images"
    sheets([open_oriented(folder / f) for f in team], "team")
    (DATA / "order.json").write_text(json.dumps({"objects": order, "repeat": repeat, "team": team}))
    print(len(order), "objects", len(team), "team photos")


if __name__ == "__main__":
    main()
