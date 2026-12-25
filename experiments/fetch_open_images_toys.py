"""下載 Open Images 驗證集裡有「Toy」框的照片（約 308 張），存到 data/public/（不進版控）。

照片在 Open Images 標示為 CC BY 2.0，作者與原始連結存在 images.csv；標註為 CC BY 4.0。
用法：python3 experiments/fetch_open_images_toys.py
"""
import csv
import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "public" / "open_images_toys"
BOXES = "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv"
META = "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv"
IMAGE = "https://s3.amazonaws.com/open-images-dataset/validation/{}.jpg"
TOY = "/m/0138tl"


def rows(url: str) -> list[dict]:
    with urllib.request.urlopen(url, timeout=300) as r:
        return list(csv.DictReader(io.TextIOWrapper(r, encoding="utf-8")))


def save(path: Path, data: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def fetch(i: str) -> bool:
    dst = OUT / "images" / f"{i}.jpg"
    if dst.exists():
        return True
    try:
        data = urllib.request.urlopen(IMAGE.format(i), timeout=60).read()
    except OSError:
        return False
    if data[:2] != b"\xff\xd8":  # not a JPEG
        return False
    dst.write_bytes(data)
    return True


def main() -> None:
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    boxes = [b for b in rows(BOXES) if b["LabelName"] == TOY]
    ids = {b["ImageID"] for b in boxes}
    save(OUT / "boxes.csv", boxes)
    save(OUT / "images.csv", [m for m in rows(META) if m["ImageID"] in ids])
    with ThreadPoolExecutor(8) as ex:
        ok = sum(ex.map(fetch, sorted(ids)))
    print(f"{len(boxes)} boxes, {ok}/{len(ids)} images → {OUT}")


if __name__ == "__main__":
    main()
