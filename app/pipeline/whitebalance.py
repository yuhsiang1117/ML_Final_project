import json

import numpy as np

from .color import from_linear, relative_luminance, to_linear

METHODS = ("none", "gray_world", "shades_of_gray", "gray_card")


class WhiteBalanceError(ValueError):
    pass


def parse_box(text: str) -> list[float] | None:
    if not text:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in json.loads(text))
    except (ValueError, TypeError) as e:
        raise WhiteBalanceError("灰卡框格式錯誤") from e
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise WhiteBalanceError("灰卡框必須介於 0 與 1 之間")
    return [x1, y1, x2, y2]


def _illuminant(lin: np.ndarray, method: str, card_box: list[float] | None) -> np.ndarray:
    if method == "gray_card":
        if card_box is None:
            raise WhiteBalanceError("使用灰卡校正時需要框出灰卡")
        H, W = lin.shape[:2]
        x1, y1, x2, y2 = card_box
        px = lin[int(y1 * H):int(np.ceil(y2 * H)), int(x1 * W):int(np.ceil(x2 * W))].reshape(-1, 3)
        if np.median(px.max(axis=1)) >= 0.98:
            raise WhiteBalanceError("灰卡過曝，請降低亮度後重拍")
        return np.median(px, axis=0)
    px = lin.reshape(-1, 3)
    ok = (px.max(axis=1) < 0.98) & (px.max(axis=1) > 0.02)
    px = px[ok] if ok.any() else px
    p = 1.0 if method == "gray_world" else 6.0
    return np.mean(px.astype(np.float64) ** p, axis=0) ** (1 / p)


def white_balance(rgb01: np.ndarray, method: str = "none",
                  card_box: list[float] | None = None) -> tuple[np.ndarray, dict]:
    if method not in METHODS:
        raise WhiteBalanceError(f"未知的白平衡方法：{method}")
    if method == "none":
        return rgb01, {"method": method, "gains": [1.0, 1.0, 1.0]}
    lin = to_linear(rgb01)
    e = np.maximum(_illuminant(lin, method, card_box), 1e-6)
    gains = np.clip(relative_luminance(e) / e, 0.25, 4.0)
    out = from_linear(np.clip(lin * gains, 0.0, 1.0)).astype(np.float32)
    return out, {"method": method, "gains": [round(float(g), 4) for g in gains]}
