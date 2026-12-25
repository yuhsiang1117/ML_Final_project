"""用較多資料重做色名分類（eval_colorname.py 的放大版）：550 件 Open Images 物品，每張照片一件。

標註：experiments/color_labels.csv，由 AI 助理（Claude）看切割後的縮圖標的，標的時候看不到量測值和演算法輸出；
      不是人工標註。它和團隊標註的一致程度見 (0)。
(0) 標註品質：同一批物品標兩次的一致性；盲標團隊 50 張照片，和人工標註比較。
(1) 5 折交叉驗證，取遮罩內的像素（和 App 相同）。方法和超參數沿用 eval_colorname.py，另加預設值的 random forest，沒有調參。
(2) 學習曲線：訓練資料從 40 到 440 件，看分數會不會再上升。
(3) 外部測試：用 550 件訓練，在團隊 50 張照片上測試，答案是人工標註。
信賴區間以照片為單位 bootstrap；和規則的差距用同一組重抽樣計算（配對）。

用法：docker compose -f docker/compose.yaml exec api python -m experiments.eval_colorname_large   （先跑 fetch_open_images_objects.py、label_colors.py）
"""
import csv
import json
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.color import rgb2lab
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold

from app.pipeline.room import _resize
from .eda_labels import open_oriented  # noqa: F401  (same loader as eval_colorname)
from .eval_colorname import COLORS, fit_predict, lch_histogram, region_lab, rule_names, scores
from .label_colors import DATA, ROOT, photo

warnings.filterwarnings("ignore")
METHODS = ("rule", "logreg", "knn", "forest")
SIZES = (40, 80, 160, 320, 440)
MIN_SUPPORT = 10


def onehot(names) -> list[int]:
    return [int(c in names) for c in COLORS]


def predict(kind: str, Xtr, Ytr, Xte) -> np.ndarray:
    if kind != "forest":
        return fit_predict(kind, Xtr, Ytr, Xte)
    P = np.zeros((len(Xte), Ytr.shape[1]), int)
    for j in range(Ytr.shape[1]):
        if 2 <= Ytr[:, j].sum() < len(Ytr):
            P[:, j] = RandomForestClassifier(300, class_weight="balanced_subsample", min_samples_leaf=3, random_state=0,
                                             n_jobs=-1).fit(Xtr, Ytr[:, j]).predict(Xte)
    return P


def summary(Y, preds: dict, cols, rounds=2000) -> dict:
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(Y), len(Y)) for _ in range(rounds)]
    boot = {k: {m: [] for m in ("macro_f1", "micro_f1", "jaccard", "exact")} for k in preds}
    for d in draws:
        for k, P in preds.items():
            for m, v in scores(Y[d], P[d], cols).items():
                boot[k][m].append(v)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {}
    for k, P in preds.items():
        out[k] = {**scores(Y, P, cols), "ci95": {m: q(v) for m, v in boot[k].items()},
                  "minus_rule": {m: [scores(Y, P, cols)[m] - scores(Y, preds["rule"], cols)[m], *q(np.subtract(boot[k][m], boot["rule"][m]))]
                                 for m in boot[k]},
                  "per_color_f1": dict(zip(COLORS, map(float, f1_score(Y, P, average=None, zero_division=0))))}
    return out


def show(title: str, res: dict) -> None:
    print(f"\n{title}")
    for k, r in res.items():
        c, d = r["ci95"], r["minus_rule"]["macro_f1"]
        print(f"  {k:7s} macro-F1 {r['macro_f1']:.2f} [{c['macro_f1'][0]:.2f},{c['macro_f1'][1]:.2f}]  micro-F1 {r['micro_f1']:.2f} "
              f"[{c['micro_f1'][0]:.2f},{c['micro_f1'][1]:.2f}]  Jaccard {r['jaccard']:.2f}  exact {r['exact']:.2f}   vs rule {d[0]:+.2f} [{d[1]:+.2f},{d[2]:+.2f}]")
    print("          " + " ".join(f"{c:>4s}" for c in COLORS))
    for k, r in res.items():
        print(f"  {k:7s} " + " ".join(f"{r['per_color_f1'][c]:5.2f}" for c in COLORS))


def main() -> None:
    rows = list(csv.DictReader((ROOT / "experiments/color_labels.csv").open(encoding="utf-8")))
    labs = []
    for r in rows:
        rgb = _resize(np.asarray(Image.open(photo(r["ImageID"])).convert("RGB")))
        m = cv2.imread(str(DATA / "masks" / f"{r['ImageID']}.png"), 0) > 127
        px = rgb[m]
        if len(px) > 20000:
            px = px[np.random.default_rng(0).choice(len(px), 20000, replace=False)]
        labs.append(rgb2lab(px[None] / 255.0)[0])
    X = np.array([lch_histogram(v) for v in labs])
    Y = np.array([onehot(r["colors"].split(";")) for r in rows])
    rule = np.array([onehot(rule_names(v)) for v in labs])
    support = Y.sum(0)
    cols = [j for j, s in enumerate(support) if s >= MIN_SUPPORT]
    out = {"n": len(rows), "support": dict(zip(COLORS, support.tolist())), "macro_cols": [COLORS[j] for j in cols]}

    f1 = lambda A, B: float(f1_score(A, B, average="micro", zero_division=0))
    jac = lambda A, B: float(np.mean([(a & b).sum() / max((a | b).sum(), 1) for a, b in zip(A.astype(bool), B.astype(bool))]))
    team = {}
    for r in json.loads((ROOT / "data/eda/features.json").read_text()):
        team.setdefault(r["dup_group"], r)
    team = list(team.values())
    blind = json.loads((ROOT / "data/eval/team_blind_labels.json").read_text())
    Yt, Yb = np.array([onehot(t["colors"]) for t in team]), np.array([onehot(blind[t["file"]]) for t in team])
    rep = [i for i, r in enumerate(rows) if r["colors_repeat"]]
    Yr = np.array([onehot(rows[i]["colors_repeat"].split(";")) for i in rep])
    out["labels"] = {"repeat": {"n": len(rep), "exact": float((Y[rep] == Yr).all(1).mean()), "jaccard": jac(Y[rep], Yr)},
                     "vs_team": {"n": len(team), "exact": float((Yt == Yb).all(1).mean()), "jaccard": jac(Yt, Yb), "micro_f1": f1(Yt, Yb),
                                 "precision": float((Yt & Yb).sum() / Yb.sum()), "recall": float((Yt & Yb).sum() / Yt.sum())}}
    print("(0) 標註品質", json.dumps(out["labels"], indent=1))

    preds = {k: rule if k == "rule" else np.zeros_like(Y) for k in METHODS}
    folds = list(KFold(5, shuffle=True, random_state=0).split(X))
    for k in METHODS[1:]:
        for tr, te in folds:
            preds[k][te] = predict(k, X[tr], Y[tr], X[te])
    out["cv"] = summary(Y, preds, cols)
    show(f"(1) 交叉驗證，{len(rows)} 件", out["cv"])

    out["curve"] = {}
    for k in METHODS[1:]:
        out["curve"][k] = []
        for n in SIZES:
            vals = []
            for seed in range(3 if k == "forest" else 10):
                P, rng = np.zeros_like(Y), np.random.default_rng(seed)
                for tr, te in folds:
                    sub = rng.permutation(tr)[:n]
                    P[te] = predict(k, X[sub], Y[sub], X[te])
                vals.append(scores(Y, P, cols)["macro_f1"])
            out["curve"][k].append([n, float(np.mean(vals)), float(np.std(vals))])
        print("(2)", k, [(n, round(m, 3), round(s, 3)) for n, m, s in out["curve"][k]])

    folder = next((ROOT / "data").glob("照片標註_*")) / "images"
    tl = [region_lab(folder / t["file"], None) for t in team]
    Xt = np.array([lch_histogram(v) for v in tl])
    tcols = [j for j, s in enumerate(Yt.sum(0)) if s >= 5]
    tp = {k: np.array([onehot(rule_names(v)) for v in tl]) if k == "rule" else predict(k, X, Y, Xt) for k in METHODS}
    out["external"] = {"macro_cols": [COLORS[j] for j in tcols], "methods": summary(Yt, tp, tcols)}
    show(f"(3) 外部測試，團隊 {len(team)} 張（人工標註），macro 只算 {' '.join(out['external']['macro_cols'])}", out["external"]["methods"])
    (ROOT / "data/eval/colorname_large.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
