"""Colour science helpers (mirrors web/js/color.js so browser demo and server agree)."""
import math

import numpy as np
from skimage.color import deltaE_ciede2000, lab2rgb, rgb2lab


def to_linear(rgb01: np.ndarray) -> np.ndarray:
    """sRGB (0–1) → linear RGB."""
    return np.where(rgb01 <= 0.04045, rgb01 / 12.92, ((rgb01 + 0.055) / 1.055) ** 2.4)


def from_linear(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, None)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def image_lab(rgb01: np.ndarray) -> np.ndarray:
    """sRGB image (0–1) → CIELAB (D65)."""
    return rgb2lab(rgb01)


def chroma(lab) -> np.ndarray | float:
    lab = np.asarray(lab, dtype=float)
    return np.hypot(lab[..., 1], lab[..., 2])


def hue(lab) -> np.ndarray | float:
    lab = np.asarray(lab, dtype=float)
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360


def delta_e00(lab1, lab2) -> float:
    return float(deltaE_ciede2000(np.asarray(lab1, float), np.asarray(lab2, float)))


def lab_to_hex(lab) -> str:
    rgb = np.clip(lab2rgb(np.asarray(lab, float).reshape(1, 1, 3)), 0, 1).reshape(3)
    return "#" + "".join(f"{int(round(v * 255)):02X}" for v in rgb)


def lch_to_hex(L: float, C: float, h_deg: float) -> str:
    """LCh → hex, reducing chroma until the colour fits in sRGB."""
    h = math.radians(h_deg)
    for c in np.arange(C, -0.1, -2):
        lab = np.array([[[L, c * math.cos(h), c * math.sin(h)]]])
        rgb = lab2rgb(lab).reshape(3)
        # lab2rgb clips, so check the round trip
        if deltaE_ciede2000(rgb2lab(rgb.reshape(1, 1, 3)).reshape(3), lab.reshape(3)) < 1.0:
            return lab_to_hex(lab.reshape(3))
    return lab_to_hex([L, 0, 0])


def color_name(lab) -> str:
    """Name in the client's 14-class label set (same rules as color.js)."""
    L, a, b = (float(v) for v in lab)
    C, h = math.hypot(a, b), math.degrees(math.atan2(b, a)) % 360
    if C < 6:
        return "白" if L > 85 else "灰" if L > 30 else "黑"
    if C < 20 and 50 <= h < 100 and L >= 60:
        return "米色"
    if 20 <= h < 80 and L < 58 and C < 45:
        return "棕"
    if h >= 345 or h < 40:
        return "粉紅" if L > 65 else "紅"
    if h < 78:
        return "橙"
    if h < 110:
        return "黃"
    if h < 200:
        return "綠"
    if h < 290:
        return "藍"
    return "粉紅" if L > 65 and C < 40 else "紫"


INFANT_CATEGORIES = ["紅", "黃", "綠", "藍", "紫"]
INFANT_HUES = {"紅": 35, "黃": 95, "綠": 150, "藍": 270, "紫": 320}


def infant_category(lab, min_chroma: float = 20) -> str | None:
    """Skelton et al. (2022): infants group colours into blue, red, yellow, green, purple."""
    _, a, b = (float(v) for v in lab)
    if math.hypot(a, b) < min_chroma:
        return None
    h = math.degrees(math.atan2(b, a)) % 360
    if h >= 345 or h < 50:
        return "紅"
    if 78 <= h < 110:
        return "黃"
    if 110 <= h < 200:
        return "綠"
    if 200 <= h < 290:
        return "藍"
    if h >= 290:
        return "紫"
    return None


def is_blue(lab) -> bool:
    return 200 <= float(hue(lab)) < 290


def is_yellow(lab) -> bool:
    return 78 <= float(hue(lab)) < 110


def chroma_level(C: float, low: float, vivid: float) -> str:
    return "low" if C < low else "mid" if C < vivid else "high"


def relative_luminance(lin_rgb_mean) -> float:
    r, g, b = lin_rgb_mean
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(l1: float, l2: float) -> float:
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)
