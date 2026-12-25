"""色名分類：固定色相區間規則與學習模型的比較（PLAN §4.4、§6「色名分類」）。

任務：輸入一張照片，預測標註者給它的色名集合（幼教系的 14 類多標籤）。

三種方法取同一塊像素，差別只在分類器：
  * rule   – 用 k-means 取區域內的主色，每個主色以 app.pipeline.color.color_name_rule 命名
             （app 原本用的規則），不需要訓練。
  * logreg – 每個顏色各一個 logistic regression，特徵是區域的 LCh 直方圖。
  * knn    – k 最近鄰，在標準化後的直方圖上算歐氏距離，多標籤輸出。

評估方式：
  * GroupKFold(5)，重複影像分在同一組（33 組重新匯出的複本，見 docs/app-design-analysis.md §3.2），
    測試照片的複本不會出現在訓練集。
  * 指標有各色 F1、macro-F1（只算正例數 ≥ --min-support 的顏色）、micro-F1、平均 Jaccard；
    95% 信賴區間以重複群組為單位做 bootstrap，不以單張照片抽樣。

目前還沒有遮罩，取色範圍是畫面中央 50%（與 eda_labels.py 相同）。用 --masks 指定一個放
<照片主檔名>.png 二值遮罩的資料夾，就會改用分割後的像素。

用法（在容器內執行）：
  docker compose -f docker/compose.yaml run --rm api \
      python experiments/eval_colorname.py "data/照片標註_<id>_<timestamp>"
結果寫到 data/eval/（不進版控）。
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import rgb2lab
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from app.pipeline.color import color_name_rule  # noqa: E402
from eda_labels import open_oriented  # noqa: E402

COLORS = ["白", "灰", "黑", "米色", "棕", "紅", "粉紅", "橙", "黃", "綠", "藍", "紫", "其他"]
HUE_BINS = 12          # 30° each
ACHROMATIC_C = 8       # pixels below this chroma go to the lightness histogram instead
L_BINS = (0, 30, 60, 85, 101)
K = 4                  # dominant colours for the rule
MIN_SHARE = 0.10       # a dominant colour must cover ≥10% of the region to be named


# ---------------------------------------------------------------- features
def region_lab(path: Path, mask_dir: Path | None) -> np.ndarray:
    im = open_oriented(path)
    im.thumbnail((400, 400))
    a = np.asarray(im) / 255.0
    if mask_dir is not None and (mask_dir / f"{path.stem}.png").exists():
        m = Image.open(mask_dir / f"{path.stem}.png").convert("L").resize(im.size, Image.NEAREST)
        sel = np.asarray(m) > 127
        if sel.sum() >= 50:
            return rgb2lab(a)[sel]
    h, w = a.shape[:2]
    return rgb2lab(a[h // 4: 3 * h // 4, w // 4: 3 * w // 4]).reshape(-1, 3)


def lch_histogram(lab: np.ndarray) -> np.ndarray:
    """Fractions of pixels: 12 hue bins × {low, high chroma} for chromatic pixels, 4 L bins for achromatic."""
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    C = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a)) % 360
    chrom = C >= ACHROMATIC_C
    hb = (h[chrom] // (360 / HUE_BINS)).astype(int)
    hi = C[chrom] >= 25
    hue_lo = np.bincount(hb[~hi], minlength=HUE_BINS)
    hue_hi = np.bincount(hb[hi], minlength=HUE_BINS)
    light = np.histogram(L[~chrom], bins=L_BINS)[0]
    # mean lightness per hue bin separates red/pink, orange/brown, yellow/beige
    hue_L = np.array([L[chrom][hb == i].mean() / 100 if (hb == i).any() else 0 for i in range(HUE_BINS)])
    n = len(lab)
    return np.concatenate([hue_lo / n, hue_hi / n, light / n, hue_L,
                           [C.mean() / 100, np.percentile(C, 90) / 100, L.mean() / 100]])


def rule_names(lab: np.ndarray) -> set[str]:
    km = KMeans(K, n_init=3, random_state=0).fit(lab[::3])
    share = np.bincount(km.labels_, minlength=K) / len(km.labels_)
    return {color_name_rule(c) for c, s in zip(km.cluster_centers_, share) if s >= MIN_SHARE}


def dup_groups(labs: list[np.ndarray]) -> np.ndarray:
    """Same rounded pixel statistics → same image (re-exported copies differ in sha256 only)."""
    keys = {}
    out = []
    for lab in labs:
        C = np.hypot(lab[:, 1], lab[:, 2])
        k = (round(float(C.mean()), 1), round(float(np.percentile(C, 90)), 1), round(float(lab[:, 0].mean()), 1))
        out.append(keys.setdefault(k, len(keys)))
    return np.array(out)


# ---------------------------------------------------------------- models
def fit_predict(kind: str, Xtr, Ytr, Xte) -> np.ndarray:
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    P = np.zeros((len(Xte), Ytr.shape[1]), int)
    if kind == "knn":
        k = min(5, len(Xtr))
        nn = KNeighborsClassifier(k, weights="distance").fit(Xtr, Ytr)
        return np.asarray(nn.predict(Xte)).reshape(len(Xte), -1)
    for j in range(Ytr.shape[1]):
        pos = Ytr[:, j].sum()
        if pos < 2 or pos == len(Ytr):   # too few positives to fit: predict the majority
            P[:, j] = int(pos == len(Ytr))
            continue
        clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000).fit(Xtr, Ytr[:, j])
        P[:, j] = clf.predict(Xte)
    return P


# ---------------------------------------------------------------- metrics
def scores(Y, P, cols) -> dict:
    jac = [(y & p).sum() / max((y | p).sum(), 1) for y, p in zip(Y.astype(bool), P.astype(bool))]
    return {
        "macro_f1": float(f1_score(Y[:, cols], P[:, cols], average="macro", zero_division=0)),
        "micro_f1": float(f1_score(Y, P, average="micro", zero_division=0)),
        "jaccard": float(np.mean(jac)),
        "exact": float(np.mean((Y == P).all(1))),
    }


def bootstrap(Y, P, groups, cols, n=2000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_of = {g: np.flatnonzero(groups == g) for g in ug}
    draws = collections.defaultdict(list)
    for _ in range(n):
        idx = np.concatenate([idx_of[g] for g in rng.choice(ug, len(ug))])
        for k, v in scores(Y[idx], P[idx], cols).items():
            draws[k].append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path, help="folder with labels.csv and images/")
    ap.add_argument("--masks", type=Path, help="optional folder of <stem>.png object masks")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-support", type=int, default=5, help="colours counted in macro-F1")
    ap.add_argument("--out", type=Path, default=Path("data/eval"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(open(args.dataset / "labels.csv", encoding="utf-8-sig")))
    labs = [region_lab(args.dataset / "images" / r["照片檔名"], args.masks) for r in rows]
    Y = np.array([[c in r["顏色"].split(";") for c in COLORS] for r in rows], int)
    X = np.array([lch_histogram(lab) for lab in labs])
    groups = dup_groups(labs)
    support = Y.sum(0)
    cols = [j for j, s in enumerate(support) if s >= args.min_support]
    print(f"photos {len(rows)}, distinct images {len(np.unique(groups))}, features {X.shape[1]}")
    print("support:", ", ".join(f"{c} {s}" for c, s in zip(COLORS, support)))
    print("macro-F1 over:", " ".join(COLORS[j] for j in cols))

    preds = {"rule": np.array([[c in rule_names(lab) for c in COLORS] for lab in labs], int)}
    folds = min(args.folds, len(np.unique(groups)))
    for kind in ["logreg", "knn"]:
        P = np.zeros_like(Y)
        for tr, te in GroupKFold(folds).split(X, Y, groups):
            P[te] = fit_predict(kind, X[tr], Y[tr], X[te])
        preds[kind] = P

    result = {"n_photos": len(rows), "n_groups": int(len(np.unique(groups))), "region": "mask" if args.masks else "centre50",
              "support": dict(zip(COLORS, support.tolist())), "macro_cols": [COLORS[j] for j in cols], "methods": {}}
    print(f"\n{'method':7s} {'macro-F1':>18s} {'micro-F1':>18s} {'Jaccard':>18s} {'exact':>6s}")
    for name, P in preds.items():
        s, ci = scores(Y, P, cols), bootstrap(Y, P, groups, cols)
        per = f1_score(Y, P, average=None, zero_division=0)
        result["methods"][name] = {**s, "ci95": ci, "per_color_f1": dict(zip(COLORS, map(float, per)))}
        fmt = lambda k: f"{s[k]:.2f} [{ci[k][0]:.2f},{ci[k][1]:.2f}]"
        print(f"{name:7s} {fmt('macro_f1'):>18s} {fmt('micro_f1'):>18s} {fmt('jaccard'):>18s} {s['exact']:6.2f}")

    print("\nper-colour F1:")
    print("       " + " ".join(f"{c:>4s}" for c in COLORS))
    for name in preds:
        pf = result["methods"][name]["per_color_f1"]
        print(f"{name:7s}" + " ".join(f"{pf[c]:5.2f}" for c in COLORS))

    out = args.out / f"colorname_{result['region']}.json"
    json.dump(result, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
