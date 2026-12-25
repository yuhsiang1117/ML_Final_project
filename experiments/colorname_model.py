"""App 使用的色名模型：logistic regression，輸入一個 CIELAB 顏色（k-means 找到的主色），輸出 12 個色名之一。

標註只有「整件物品有哪些顏色」，沒有寫是哪一塊，所以用 EM 訓練：
  E：在這件物品被標註的色名裡，依目前的模型估計每塊主色屬於哪一個（第一輪用代表色的距離）；
  M：用這些權重（乘上面積，並加重少見的顏色）重新訓練 multinomial logistic regression。
標註來自 experiments/color_labels.csv，由 AI 助理（Claude）標的，不是人工標註。

評估：和 eval_colorname_large.py 相同的 5 折與指標；規則和模型命名同一組主色（App 的 dominant_colors），占 10% 以上的才計入。
      外部測試是團隊人工標註的 50 張照片，沒有參與訓練。
用法：docker compose -f docker/compose.yaml exec -T api python -m experiments.colorname_model            評估，寫 data/eval/colorname_app.json
      docker compose -f docker/compose.yaml exec -T api python -m experiments.colorname_model --train    用全部 550 件訓練，寫 web/data/color_names.json
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker process
import argparse
import csv
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.color import rgb2lab
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
warnings.filterwarnings("ignore")
from app.pipeline.analysis import dominant_colors  # noqa: E402
from app.pipeline.color import color_features, color_name_rule  # noqa: E402
from app.pipeline.room import _resize  # noqa: E402
from experiments.eval_colorname import COLORS, lch_histogram, region_lab, scores  # noqa: E402

DATA = ROOT / "data/public/open_images_colors"
TOYS = ROOT / "data/public/open_images_toys"
OUT = ROOT / "web/data/color_names.json"
NAMES = COLORS[:12]          # every name except 其他
MIN_SHARE, MIN_SUPPORT = 0.10, 10
SIZES = (40, 80, 160, 320, 440)
WORKERS = min(14, os.cpu_count() or 1)
# rough Lab of each name, only used to start EM
START = np.array([(95, 0, 3), (55, 0, 0), (12, 0, 0), (82, 3, 14), (38, 14, 22), (45, 62, 38), (75, 30, 5), (65, 42, 60),
                  (82, 2, 72), (50, -38, 25), (45, 2, -40), (38, 45, -45)], float)


def onehot(names) -> list[int]:
    return [int(c in names) for c in COLORS]


def load_object(row: dict) -> dict:
    p = DATA / "images" / f"{row['ImageID']}.jpg"
    rgb = _resize(np.asarray(Image.open(p if p.exists() else TOYS / "images" / p.name).convert("RGB")))
    m = cv2.imread(str(DATA / "masks" / f"{row['ImageID']}.png"), 0) > 127
    inner = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)  # as in analyze_region
    lab = rgb2lab(rgb / 255.0)
    v = lab[m]
    if len(v) > 20000:
        v = v[np.random.default_rng(0).choice(len(v), 20000, replace=False)]
    return {"hist": lch_histogram(v), "colors": dominant_colors(lab[inner if inner.sum() >= 50 else m]), "Y": onehot(row["colors"].split(";"))}


def load_team(row: dict) -> dict:
    v = region_lab(Path(row["path"]), None)
    return {"hist": lch_histogram(v), "colors": dominant_colors(v), "Y": onehot(row["colors"])}


def fit(rows: list[dict], rounds: int = 8) -> dict:
    lab = np.array([c["lab"] for r in rows for c in r["colors"]])
    share = np.array([c["ratio"] for r in rows for c in r["colors"]])
    allowed = np.array([r["Y"][:12] for r in rows for _ in r["colors"]], float)
    keep = allowed.sum(1) > 0
    lab, share, allowed = lab[keep], share[keep], allowed[keep]
    X = np.array([color_features(v) for v in lab])
    sc = StandardScaler().fit(X)
    Z, n = sc.transform(X), len(X)
    P = np.exp(-np.linalg.norm((lab[:, None] - START) * [0.6, 1, 1], axis=2) / 12)
    for _ in range(rounds):
        R = (P + 1e-9) * allowed
        R /= R.sum(1, keepdims=True)
        W = R * share[:, None]
        mass = W.sum(0)
        W = W * np.sqrt(mass.sum() / 12 / np.maximum(mass, 1e-6))
        i, j = np.nonzero(R > 1e-3)
        m = LogisticRegression(C=1.0, max_iter=500).fit(Z[i], j, sample_weight=W[i, j] * n / W.sum())
        P = np.zeros((n, 12))
        P[:, m.classes_] = m.predict_proba(Z)
    # fold the scaler into the weights: score = features · coef + intercept
    return {"names": [NAMES[k] for k in m.classes_], "coef": m.coef_ / sc.scale_,
            "intercept": m.intercept_ - (m.coef_ / sc.scale_) @ sc.mean_}


def name(model: dict, lab) -> str:
    return model["names"][int(np.argmax(model["coef"] @ color_features(lab) + model["intercept"]))]


def named(rows, namer, min_share=MIN_SHARE) -> np.ndarray:
    return np.array([onehot({namer(c["lab"]) for c in r["colors"] if c["ratio"] >= min_share}) for r in rows])


def whole_object(train, test) -> np.ndarray:
    """The set classifier of eval_colorname_large.py, for the paired comparison."""
    from experiments.eval_colorname import fit_predict
    H = lambda rows: np.array([r["hist"] for r in rows])
    return fit_predict("logreg", H(train), np.array([r["Y"] for r in train]), H(test))


def one_fold(job) -> np.ndarray:
    train, test = job
    m = fit(train)
    return named(test, lambda v: name(m, v))


def compare(Y, preds: dict, cols, rounds=2000) -> dict:
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(Y), len(Y)) for _ in range(rounds)]
    boot = {k: np.array([scores(Y[d], P[d], cols)["macro_f1"] for d in draws]) for k, P in preds.items()}
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    full = {k: scores(Y, P, cols) for k, P in preds.items()}
    return {k: {**full[k], "ci95": q(boot[k]),
                "app_minus_this": [full["app"]["macro_f1"] - full[k]["macro_f1"], *q(boot["app"] - boot[k])],
                "per_color_f1": dict(zip(COLORS, map(float, f1_score(Y, P, average=None, zero_division=0))))} for k, P in preds.items()}


def show(title: str, res: dict) -> None:
    print("\n" + title)
    for k, r in res.items():
        d = r["app_minus_this"]
        print(f"  {k:13s} macro-F1 {r['macro_f1']:.3f} [{r['ci95'][0]:.2f},{r['ci95'][1]:.2f}]  micro {r['micro_f1']:.2f}  Jaccard {r['jaccard']:.2f}  "
              f"exact {r['exact']:.2f}   app − this {d[0]:+.2f} [{d[1]:+.2f},{d[2]:+.2f}]")
        print("                " + " ".join(f"{c}{v:.2f}" for c, v in r["per_color_f1"].items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    args = ap.parse_args()
    rows = list(csv.DictReader((ROOT / "experiments/color_labels.csv").open(encoding="utf-8")))
    with ProcessPoolExecutor(WORKERS) as pool:
        objs = list(pool.map(load_object, rows, chunksize=8))
        if args.train:
            m = fit(objs)
            OUT.write_text(json.dumps({
                "_note": "色名模型的權重，由 experiments/colorname_model.py --train 產生，請勿手改。分數 = 特徵 · coef + intercept，取最大者。",
                "trained_on": f"{len(objs)} 件 Open Images 物品（AI 標註，experiments/color_labels.csv）",
                "names": m["names"], "coef": np.round(m["coef"], 5).tolist(), "intercept": np.round(m["intercept"], 5).tolist(),
            }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            return print("wrote", OUT)
        team, folder = {}, next((ROOT / "data").glob("照片標註_*")) / "images"
        for r in json.loads((ROOT / "data/eda/features.json").read_text()):
            team.setdefault(r["dup_group"], {**r, "path": str(folder / r["file"])})
        team = list(pool.map(load_team, team.values()))

        Y, Yt = np.array([o["Y"] for o in objs]), np.array([t["Y"] for t in team])
        cols, tcols = [j for j, s in enumerate(Y.sum(0)) if s >= MIN_SUPPORT], [j for j, s in enumerate(Yt.sum(0)) if s >= 5]
        folds = list(KFold(5, shuffle=True, random_state=0).split(objs))
        pick = lambda idx: [objs[i] for i in idx]
        app, whole = np.zeros_like(Y), np.zeros_like(Y)
        for (tr, te), P in zip(folds, pool.map(one_fold, [(pick(tr), pick(te)) for tr, te in folds])):
            app[te], whole[te] = P, whole_object(pick(tr), pick(te))
        out = {"n": len(objs), "cv": compare(Y, {"rule": named(objs, color_name_rule), "whole_object": whole, "app": app}, cols)}
        show(f"5 折交叉驗證，{len(objs)} 件", out["cv"])
        m = fit(objs)
        out["external"] = compare(Yt, {"rule": named(team, color_name_rule), "whole_object": whole_object(objs, team),
                                       "app": named(team, lambda v: name(m, v))}, tcols)
        show(f"外部測試，團隊 {len(team)} 張（人工標註）", out["external"])

        jobs, seeds = [], 10
        for n in SIZES:
            for seed in range(seeds):
                rng = np.random.default_rng(seed)
                jobs += [(pick(rng.permutation(tr)[:n]), pick(te)) for tr, te in folds]
        done, out["curve"] = iter(pool.map(one_fold, jobs, chunksize=2)), []
        for n in SIZES:
            vals = []
            for _ in range(seeds):
                P = np.zeros_like(Y)
                for _, te in folds:
                    P[te] = next(done)
                vals.append(scores(Y, P, cols)["macro_f1"])
            out["curve"].append([n, float(np.mean(vals)), float(np.std(vals))])
        print("學習曲線", [(n, round(a, 3)) for n, a, _ in out["curve"]])
    (ROOT / "data/eval/colorname_app.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
