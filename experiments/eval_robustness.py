"""黃光與門檻敏感度：拍照光線或判斷門檻改變時，分析結果會不會跟著變（PLAN §7「色彩校正」）。

兩個實驗都直接呼叫 app 的分析函式（app/pipeline），不需要 GPU 與模型權重。

1. 黃光：把同一個場景模擬成不同色溫的光，比較不校正、gray world、shades-of-gray 與灰卡。
   參考答案是同一個場景在亮度相同的中性光下的結果，所以差異只來自光的顏色。看三件事：
     * 物件平均顏色的 ΔE00（中位數、第 95 百分位）
     * 明顯程度（明顯／普通／不太明顯）改變的比例，以「物件 × 0–12 個月的 6 個階段」計算
     * 「低彩度」提醒改變的比例
2. 門檻：把明顯程度的門檻與低彩度門檻各自調整 ±10–30%，看有多少結果會改變。

照片來源：
  * 預設用合成場景：25 件玩具 × 3 種房間，物件遮罩與真正的顏色都已知。玩具配色是人工挑的，
    所以比例只能用來比較各方法，不能當成實際使用時的錯誤率。
  * --photos 改用真實照片。重複的影像只留一張，並附上以照片為單位的 95% bootstrap 信賴區間。
    這時的參考答案是原照片，但原照片本身可能已經偏色，gray world 與 shades-of-gray 把它修正
    也會被算成誤差，所以這兩種方法的數字會偏差。

色溫指手機自動白平衡之後還留在照片上的色偏，不是燈泡標示的色溫。

用法：
  docker compose -f docker/compose.yaml run --rm api python experiments/eval_robustness.py
  docker compose -f docker/compose.yaml run --rm api python experiments/eval_robustness.py \\
      --photos "data/照片標註_<id>_<timestamp>/images"
結果寫到 data/eval/（不進版控）。
"""
import argparse
import csv
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from app.pipeline.analysis import LEVELS, analyze_region, babyview_params  # noqa: E402
from app.pipeline.color import (chroma_level, delta_e00, from_linear, image_lab,  # noqa: E402
                                relative_luminance, to_linear)
from app.pipeline.config import load_config  # noqa: E402
from app.pipeline.whitebalance import METHODS, white_balance  # noqa: E402

MAX_AGE = 12                                   # app 的月齡滑桿只到 12 個月
LIGHTS = {"中性光": None, "5000 K": 5000, "4000 K": 4000, "3000 K": 3000}
METHOD_NAMES = dict(zip(METHODS, ["不校正", "gray world", "shades-of-gray", "灰卡"]))
CHROMA_NAMES = {"low": "低彩度", "mid": "中彩度", "high": "高彩度"}
SCALES = [0.7, 0.8, 0.9, 1.1, 1.2, 1.3]
# app.pipeline.analysis.stage_visibility 寫死的門檻，那邊改了這裡要跟著改（tests/test_eval_robustness.py 會檢查）
CUTS = {"chroma_high": 25, "chroma_mid": 8, "min_area": 0.2, "contrast_high": 3, "contrast_mid": 1.8}
CUT_NAMES = {"chroma_high": "彩度：明顯", "chroma_mid": "彩度：普通", "min_area": "顏色面積比例",
             "contrast_high": "明暗對比：明顯", "contrast_mid": "明暗對比：普通", "low_chroma": "低彩度提醒"}

# ---------------------------------------------------------------- 合成場景
W, H = 320, 240
CENTER, RADIUS, FLOOR_Y = (160, 130), 60, 144
CARD_BOX = [0.02, 0.03, 0.12, 0.17]            # 灰卡在左上角，不會碰到物件與它的外圍環帶
CARD_LINEAR = 0.18                             # 18% 灰卡

ROOMS = {  # 牆、地板、兩側的大型物件
    "白色房間": ((240, 240, 238), (205, 204, 202), []),
    "米色房間": ((229, 220, 205), (196, 175, 146), [(214, 196, 170), (226, 214, 196)]),
    "彩色房間": ((240, 240, 238), (70, 130, 180), [(214, 40, 57), (246, 204, 20)]),
}
_BEIGE, _RED, _BLUE = (226, 214, 196), (214, 40, 57), (27, 108, 168)
TOYS = [  # 名稱、主色、點綴色、點綴面積；鮮豔色與前四種米色取自 make_samples.py，其餘自訂
    ("奶油白", (240, 238, 232)), ("淺米", (226, 222, 214)), ("灰米", (202, 198, 190)), ("深灰米", (190, 186, 178)),
    ("米色", _BEIGE), ("駝色", (214, 196, 170)), ("木色", (196, 164, 132)),
    ("淡粉", (244, 194, 200)), ("淡藍", (176, 206, 228)), ("淡黃", (248, 232, 176)),
    ("淡綠", (190, 220, 190)), ("淡紫", (206, 190, 222)),
    ("紅", _RED), ("橙", (244, 160, 20)), ("黃", (246, 204, 20)), ("綠", (43, 168, 74)),
    ("藍", _BLUE), ("紫", (122, 60, 170)),
    ("白", (245, 245, 245)), ("灰", (128, 128, 128)), ("黑", (40, 40, 42)),
    ("米色＋紅 15%", _BEIGE, _RED, 0.15), ("米色＋紅 25%", _BEIGE, _RED, 0.25),
    ("米色＋藍 15%", _BEIGE, _BLUE, 0.15), ("米色＋藍 25%", _BEIGE, _BLUE, 0.25),
]


def synthetic_scenes() -> list[dict]:
    """圓形玩具放在房間中央。lin 是中性光下的線性 RGB。"""
    yy, xx = np.mgrid[:H, :W]
    cx, cy = CENTER
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= RADIUS ** 2
    shade = np.interp(yy, [cy - RADIUS, cy + RADIUS], [1.0, 0.75])[mask][:, None]   # 上亮下暗
    noise = np.random.default_rng(0).normal(0, 3, (H, W, 3))
    out = []
    for room, (wall, floor, sides) in ROOMS.items():
        bg = np.empty((H, W, 3))
        bg[:FLOOR_Y], bg[FLOOR_Y:] = wall, floor
        for side, x in zip(sides, (0, W - 55)):
            bg[90:210, x:x + 55] = side
        for name, main, *rest in TOYS:
            img = bg.copy()
            img[mask] = main
            if rest:
                accent, share = rest
                stripe = np.abs(yy - cy)
                img[mask & (stripe <= np.quantile(stripe[mask], share))] = accent
            lin = to_linear(np.clip(img + noise, 0, 255) / 255)
            lin[mask] *= shade
            out.append({"name": name, "room": room, "lin": lin, "mask": mask})
    return out


# ---------------------------------------------------------------- 真實照片
def photo_scenes(folder: Path, mask_dir: Path | None) -> list[dict]:
    """沒有遮罩時把畫面中央 50% 當成物件（與 eda_labels.py、eval_colorname.py 相同）。"""
    from PIL import Image
    from eda_labels import open_oriented
    from eval_colorname import dup_groups, region_lab

    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not paths:
        raise SystemExit(f"{folder} 裡沒有照片")
    _, first = np.unique(dup_groups([region_lab(p, None) for p in paths]), return_index=True)
    out = []
    for p in (paths[i] for i in sorted(first)):
        im = open_oriented(p)
        im.thumbnail((400, 400))
        h, w = im.height, im.width
        mask = np.zeros((h, w), bool)
        mask_path = mask_dir / f"{p.stem}.png" if mask_dir else None
        if mask_path and mask_path.exists():
            mask = np.asarray(Image.open(mask_path).convert("L").resize(im.size, Image.NEAREST)) > 127
        if mask.sum() < 50:
            mask = np.zeros((h, w), bool)
            mask[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = True
        out.append({"name": p.name, "room": "", "lin": to_linear(np.asarray(im) / 255.0), "mask": mask})
    print(f"照片 {len(paths)} 張，去除重複後 {len(out)} 張\n")
    return out


# ---------------------------------------------------------------- 光線
def light_gains(kelvin: float | None) -> np.ndarray:
    """黑體光在線性 sRGB 三個通道的增益，以 6500 K 為中性；最亮的通道是 1，避免模擬出過曝。"""
    if kelvin is None:
        return np.ones(3)

    def linear_rgb(k):  # Kim et al. (2002) 的普朗克軌跡近似式，適用 1667–25000 K
        t = 1000 / k
        if k <= 4000:
            x = np.polyval([-0.2661239, -0.2343589, 0.8776956, 0.179910], t)
            y = np.polyval([-1.1063814, -1.34811020, 2.18555832, -0.20219683] if k <= 2222 else
                           [-0.9549476, -1.37418593, 2.09137015, -0.16748867], x)
        else:
            x = np.polyval([-3.0258469, 2.1070379, 0.2226347, 0.240390], t)
            y = np.polyval([3.0817580, -5.87338670, 3.75112997, -0.37001483], x)
        xyz_to_rgb = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
        return xyz_to_rgb @ np.array([x / y, 1.0, (1 - x - y) / y])

    g = np.maximum(linear_rgb(kelvin) / linear_rgb(6500), 0)
    return g / g.max()


def take_photo(lin: np.ndarray, gains) -> np.ndarray:
    """在某個光源下拍成 8-bit sRGB 照片（0–1）。"""
    return np.round(np.clip(from_linear(lin * gains), 0, 1) * 255).astype(np.float32) / 255


def add_card(lin: np.ndarray) -> np.ndarray:
    h, w = lin.shape[:2]
    x1, y1, x2, y2 = CARD_BOX
    out = lin.copy()
    out[int(y1 * h):int(np.ceil(y2 * h)), int(x1 * w):int(np.ceil(x2 * w))] = CARD_LINEAR
    return out


# ---------------------------------------------------------------- 實驗
def analyze(rgb01: np.ndarray, mask: np.ndarray, config: dict) -> dict:
    lab = image_lab(rgb01)
    return {**analyze_region(lab, to_linear(rgb01), mask, config), "mean_lab": lab[mask].mean(axis=0)}


def lighting_rows(scene: dict, stages: list[dict], config: dict) -> list[dict]:
    """一個場景在每種光線、每種校正方法下，和參考答案的差異。"""
    rows, lin, mask = [], scene["lin"], scene["mask"]
    for light, kelvin in LIGHTS.items():
        gains = light_gains(kelvin)
        ref = analyze(take_photo(lin, relative_luminance(gains)), mask, config)
        plain, with_card = take_photo(lin, gains), take_photo(add_card(lin), gains)
        for method in METHODS:
            photo, box = (with_card, CARD_BOX) if method == "gray_card" else (plain, None)
            res = analyze(white_balance(photo, method, box)[0], mask, config)
            shift = [LEVELS.index(res["visibility"][s["id"]]) - LEVELS.index(ref["visibility"][s["id"]])
                     for s in stages]
            c_ref, c = ref["features"]["chroma_main"], res["features"]["chroma_main"]
            T = config["thresholds"]
            rows.append({
                "name": scene["name"], "room": scene["room"], "light": light, "method": method,
                "group": CHROMA_NAMES[chroma_level(c_ref, T["low_chroma"], T["vivid"])],
                "delta_e": delta_e00(ref["mean_lab"], res["mean_lab"]), "chroma_ref": c_ref, "chroma": c,
                "up": sum(d > 0 for d in shift) / len(stages), "down": sum(d < 0 for d in shift) / len(stages),
                "reminder_changed": int(("low_chroma" in ref["conditions"]) != ("low_chroma" in res["conditions"])),
            })
    return rows


def run_lighting(scenes: list[dict], stages: list[dict], config: dict) -> list[dict]:
    """場景之間互不相關，所以平行處理。每個程序只用一條執行緒，才不會互相搶 CPU。"""
    workers = max(1, min(4, (os.cpu_count() or 1) - 1))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=threadpool_limits, initargs=(1,)) as pool:
        return [r for rows in pool.map(partial(lighting_rows, stages=stages, config=config), scenes) for r in rows]


def visibility(stage: dict, colors: list[dict], cr: float, table: list[dict], cuts: dict = CUTS) -> str:
    """和 app.pipeline.analysis.stage_visibility 相同的規則，但門檻可以調整。"""
    p = babyview_params(table, stage["min"])
    eff = [np.hypot(c["lab"][1] * p["a_scale"], c["lab"][2] * p["b_scale"]) - p["chroma_threshold"] for c in colors]
    area = lambda thr: sum(c["ratio"] for c, e in zip(colors, eff) if e >= thr)
    cr_eff = 1 + (cr - 1) * p["contrast"]
    by_chroma = 2 if area(cuts["chroma_high"]) >= cuts["min_area"] else \
        1 if area(cuts["chroma_mid"]) >= cuts["min_area"] else 0
    by_lum = 2 if cr_eff >= cuts["contrast_high"] else 1 if cr_eff >= cuts["contrast_mid"] else 0
    return LEVELS[max(by_chroma, by_lum)]


def threshold_changes(scenes: list[dict], stages: list[dict], config: dict) -> dict[str, np.ndarray]:
    """每個門檻 → 物件 × 調整幅度的陣列，值是該物件有多少比例的結果改變。"""
    refs = [analyze(take_photo(s["lin"], 1.0), s["mask"], config) for s in scenes]
    levels = lambda r, cuts: [visibility(s, r["colors"], r["features"]["contrast_ratio"], config["babyview"], cuts)
                              for s in stages]
    base = [levels(r, CUTS) for r in refs]
    out = {k: np.array([[np.mean([a != b for a, b in zip(b0, levels(r, {**CUTS, k: v * f}))]) for f in SCALES]
                        for r, b0 in zip(refs, base)]) for k, v in CUTS.items()}
    low = config["thresholds"]["low_chroma"]
    C = np.array([r["features"]["chroma_main"] for r in refs])
    out["low_chroma"] = np.array([[(c < low) != (c < low * f) for f in SCALES] for c in C], float)
    return out


# ---------------------------------------------------------------- 輸出
def ci95(values, n: int = 2000) -> list[float]:
    v = np.asarray(values, float)
    means = v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))].mean(axis=1)
    return [float(np.percentile(means, q)) for q in (2.5, 97.5)]


def summarize(rows: list[dict], with_ci: bool) -> dict:
    de = [r["delta_e"] for r in rows]
    changed = [r["up"] + r["down"] for r in rows]
    out = {"n": len(rows), "delta_e_median": float(np.median(de)), "delta_e_p95": float(np.percentile(de, 95)),
           "changed": float(np.mean(changed)), "up": float(np.mean([r["up"] for r in rows])),
           "down": float(np.mean([r["down"] for r in rows])),
           "reminder_changed": float(np.mean([r["reminder_changed"] for r in rows]))}
    if with_ci:
        out["changed_ci95"] = ci95(changed)
    return out


def table(header: list[str], body: list[list[str]]) -> None:
    for line in [header, ["---"] * len(header), *body]:
        print("| " + " | ".join(line) + " |")
    print()


def pct(v: float, ci: list[float] | None = None) -> str:
    return f"{v:.0%}" + (f" [{ci[0]:.0%}, {ci[1]:.0%}]" if ci else "")


def report_lighting(rows: list[dict], with_ci: bool) -> list[dict]:
    pick = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]
    out = [{"light": lt, "method": m, **summarize(pick(light=lt, method=m), with_ci)} for lt in LIGHTS for m in METHODS]
    print("### 1. 黃光與白平衡\n")
    table(["光線", "校正", "ΔE00 中位數", "ΔE00 第 95 百分位", "等級改變", "變明顯", "變不明顯", "低彩度提醒改變"],
          [[s["light"], METHOD_NAMES[s["method"]], f"{s['delta_e_median']:.1f}", f"{s['delta_e_p95']:.1f}",
            pct(s["changed"], s.get("changed_ci95")), pct(s["up"]), pct(s["down"]), pct(s["reminder_changed"])]
           for s in out])
    for key, title in [("group", "原本的彩度"), ("room", "房間")]:
        values = [v for v in ([*CHROMA_NAMES.values()] if key == "group" else ROOMS) if pick(**{key: v})]
        if not values:
            continue
        print(f"依{title}分開看等級改變的比例：\n")
        table(["光線", title, "場景數", *METHOD_NAMES.values()],
              [[lt, v, str(len(pick(light=lt, method="none", **{key: v}))),
                *(pct(summarize(pick(light=lt, method=m, **{key: v}), False)["changed"]) for m in METHODS)]
               for lt in LIGHTS for v in values if pick(light=lt, **{key: v})])
    return out


def report_thresholds(changes: dict[str, np.ndarray], config: dict, with_ci: bool) -> dict:
    defaults = {**CUTS, "low_chroma": config["thresholds"]["low_chroma"]}
    out = {k: {"default": defaults[k], "changed": dict(zip(map(str, SCALES), a.mean(axis=0).tolist())),
               **({"changed_ci95": {str(f): ci95(a[:, i]) for i, f in enumerate(SCALES)}} if with_ci else {})}
           for k, a in changes.items()}
    print("### 2. 門檻敏感度（結果改變的比例）\n")
    table(["門檻", "目前的值", *(f"{f - 1:+.0%}" for f in SCALES)],
          [[CUT_NAMES[k], str(v["default"]), *(pct(p) for p in v["changed"].values())] for k, v in out.items()])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=Path, help="真實照片的資料夾；不給就用合成場景")
    ap.add_argument("--masks", type=Path, help="物件遮罩的資料夾，檔名是 <照片主檔名>.png")
    ap.add_argument("--out", type=Path, default=Path("data/eval"))
    args = ap.parse_args()

    config = load_config()
    stages = [s for s in config["stages"] if s["min"] <= MAX_AGE]
    source = "photos" if args.photos else "synthetic"
    scenes = photo_scenes(args.photos, args.masks) if args.photos else synthetic_scenes()

    rows = run_lighting(scenes, stages, config)
    lighting = report_lighting(rows, with_ci=bool(args.photos))
    thresholds = report_thresholds(threshold_changes(scenes, stages, config), config, with_ci=bool(args.photos))

    args.out.mkdir(parents=True, exist_ok=True)
    base = args.out / f"robustness_{source}"
    result = {"source": source, "n_scenes": len(scenes), "stages": [s["id"] for s in stages],
              "light_gains": {k: light_gains(v).round(4).tolist() for k, v in LIGHTS.items()},
              "lighting": lighting, "thresholds": thresholds}
    base.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(base.with_suffix(".csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"寫入 {base}.json 與 {base}.csv")


if __name__ == "__main__":
    main()
