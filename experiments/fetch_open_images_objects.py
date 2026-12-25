"""為色名分類挑選並下載 Open Images 驗證集的照片，每張照片只取一件物品，存到 data/public/open_images_colors/（不進版控）。

玩具沿用 fetch_open_images_toys.py 已下載的照片，另外從嬰幼兒與居家常見的類別抽樣。
抽樣只看類別、框的大小和遮擋，不看顏色，所以各顏色的比例沒有人為調整。
照片為 CC BY 2.0，作者與原始連結存在 images.csv；框為 CC BY 4.0。
用法：python3 experiments/fetch_open_images_objects.py
"""
import collections
import csv
import random
from concurrent.futures import ThreadPoolExecutor

from fetch_open_images_toys import BOXES, IMAGE, META, OUT as TOYS, rows, save
import urllib.request

OUT = TOYS.parent / "open_images_colors"
CLASSES = "https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv"
PER_CLASS = {"Teddy bear": 40, "Doll": 40, "Ball": 30, "Balloon": 30, "Infant bed": 30, "Pillow": 35, "Couch": 40, "Chair": 40, "Bed": 25,
             "Mug": 25, "Handbag": 25, "Backpack": 25, "Dress": 30, "Hat": 25, "Footwear": 25, "Towel": 20, "Lamp": 20, "Bottle": 20}


def usable(b: dict) -> bool:
    area = (float(b["XMax"]) - float(b["XMin"])) * (float(b["YMax"]) - float(b["YMin"]))
    return .03 <= area <= .8 and all(b[k] == "0" for k in ("IsOccluded", "IsTruncated", "IsGroupOf", "IsInside"))


def fetch(i: str) -> bool:
    dst = OUT / "images" / f"{i}.jpg"
    if not dst.exists():
        try:
            data = urllib.request.urlopen(IMAGE.format(i), timeout=60).read()
        except OSError:
            return False
        if data[:2] != b"\xff\xd8":
            return False
        dst.write_bytes(data)
    return True


def main() -> None:
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    with urllib.request.urlopen(CLASSES, timeout=60) as r:
        names = {m: n for m, n in csv.reader(r.read().decode().splitlines())}
    used, chosen, by = set(), [], collections.defaultdict(list)
    for b in csv.DictReader((TOYS / "boxes.csv").open(encoding="utf-8")):
        if usable(b):
            by[b["ImageID"]].append(b)
    for i in sorted(by):
        chosen.append({**rng.choice(by[i]), "Class": "Toy"})
        used.add(i)
    pool = collections.defaultdict(lambda: collections.defaultdict(list))
    for b in rows(BOXES):
        if names.get(b["LabelName"]) in PER_CLASS and usable(b):
            pool[names[b["LabelName"]]][b["ImageID"]].append(b)
    for c, n in PER_CLASS.items():
        ids = sorted(set(pool[c]) - used)
        for i in rng.sample(ids, min(n, len(ids))):
            chosen.append({**rng.choice(pool[c][i]), "Class": c})
            used.add(i)
        print(c, len(ids), "available")
    new = [b["ImageID"] for b in chosen if b["Class"] != "Toy"]
    with ThreadPoolExecutor(8) as ex:
        ok = dict(zip(new, ex.map(fetch, new)))
    chosen = [b for b in chosen if ok.get(b["ImageID"], True)]
    save(OUT / "boxes.csv", chosen)
    ids = {b["ImageID"] for b in chosen}
    save(OUT / "images.csv", [m for m in rows(META) if m["ImageID"] in ids])
    print(len(chosen), "objects,", sum(ok.values()), "new photos")


if __name__ == "__main__":
    main()
