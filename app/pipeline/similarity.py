"""CIELAB colour-similarity matching and observation-record analytics.

Pure Python (standard library `math` only) so it runs identically in unit tests
without GPU/numpy and matches `web/js/color.js`'s CIEDE2000 implementation.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

INFANT_CATEGORIES = ("紅", "黃", "綠", "藍", "紫")
CHROMA_LABELS = {"low": "低彩度", "mid": "中彩度", "high": "高彩度"}


def delta_e00(lab1: list[float] | tuple[float, float, float],
              lab2: list[float] | tuple[float, float, float]) -> float:
    """CIEDE2000 colour difference (Sharma, Wu & Dalal 2005)."""
    L1, a1, b1 = float(lab1[0]), float(lab1[1]), float(lab1[2])
    L2, a2, b2 = float(lab2[0]), float(lab2[1]), float(lab2[2])

    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    Cb = (C1 + C2) / 2.0
    Cb7 = Cb ** 7
    G = 0.5 * (1.0 - math.sqrt(Cb7 / (Cb7 + 25.0 ** 7))) if Cb7 > 0 else 0.0

    ap1, ap2 = (1.0 + G) * a1, (1.0 + G) * a2
    Cp1, Cp2 = math.hypot(ap1, b1), math.hypot(ap2, b2)

    def _hp(b: float, ap: float) -> float:
        return 0.0 if (b == 0.0 and ap == 0.0) else (math.degrees(math.atan2(b, ap)) + 360.0) % 360.0

    hp1, hp2 = _hp(b1, ap1), _hp(b2, ap2)
    dL = L2 - L1
    dC = Cp2 - Cp1

    if Cp1 * Cp2 == 0.0:
        dh = 0.0
    else:
        dh = hp2 - hp1
        if dh > 180.0:
            dh -= 360.0
        elif dh < -180.0:
            dh += 360.0

    dH = 2.0 * math.sqrt(Cp1 * Cp2) * math.sin(math.radians(dh / 2.0))
    Lb = (L1 + L2) / 2.0
    Cpb = (Cp1 + Cp2) / 2.0

    if Cp1 * Cp2 == 0.0:
        hb = hp1 + hp2
    elif abs(hp1 - hp2) <= 180.0:
        hb = (hp1 + hp2) / 2.0
    else:
        hb = (hp1 + hp2 + 360.0) / 2.0 if (hp1 + hp2) < 360.0 else (hp1 + hp2 - 360.0) / 2.0

    T = (
        1.0
        - 0.17 * math.cos(math.radians(hb - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * hb))
        + 0.32 * math.cos(math.radians(3.0 * hb + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * hb - 63.0))
    )
    d_theta = 30.0 * math.exp(-(((hb - 275.0) / 25.0) ** 2))
    Cpb7 = Cpb ** 7
    Rc = 2.0 * math.sqrt(Cpb7 / (Cpb7 + 25.0 ** 7)) if Cpb7 > 0 else 0.0
    Sl = 1.0 + (0.015 * (Lb - 50.0) ** 2) / math.sqrt(20.0 + (Lb - 50.0) ** 2)
    Sc = 1.0 + 0.045 * Cpb
    Sh = 1.0 + 0.015 * Cpb * T
    Rt = -math.sin(math.radians(2.0 * d_theta)) * Rc

    return math.sqrt((dL / Sl) ** 2 + (dC / Sc) ** 2 + (dH / Sh) ** 2 + Rt * (dC / Sc) * (dH / Sh))


def _valid_colors(colors: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out = []
    for c in colors or []:
        if not isinstance(c, dict):
            continue
        lab = c.get("lab")
        if isinstance(lab, (list, tuple)) and len(lab) == 3:
            w = float(c.get("ratio", 0.0) or 0.0)
            out.append({**c, "lab": [float(v) for v in lab], "ratio": max(0.0, w)})
    total = sum(c["ratio"] for c in out)
    if total > 0:
        for c in out:
            c["_w"] = c["ratio"] / total
    elif out:
        for c in out:
            c["_w"] = 1.0 / len(out)
    return out


def color_distance(colors_a: list[dict[str, Any]], colors_b: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Symmetric weighted minimum CIEDE2000 distance between two dominant-colour palettes."""
    A = _valid_colors(colors_a)
    B = _valid_colors(colors_b)
    if not A or not B:
        return None

    best_pair_de = float("inf")
    best_pair_weight = 0.0
    best_pair_name = ""

    d_ab = 0.0
    for ca in A:
        min_de = float("inf")
        for cb in B:
            de = delta_e00(ca["lab"], cb["lab"])
            if de < min_de:
                min_de = de
            if de < best_pair_de:
                best_pair_de = de
                best_pair_weight = min(ca["_w"], cb["_w"])
                best_pair_name = cb.get("name") or ca.get("name") or ""
        d_ab += ca["_w"] * min_de

    d_ba = 0.0
    for cb in B:
        min_de = min(delta_e00(cb["lab"], ca["lab"]) for ca in A)
        d_ba += cb["_w"] * min_de

    weighted_de = 0.5 * (d_ab + d_ba)
    similarity = max(0.0, min(1.0, 1.0 - weighted_de / 35.0))

    cats_a = {c.get("infant_category") for c in A if c.get("infant_category")}
    cats_b = {c.get("infant_category") for c in B if c.get("infant_category")}
    shared_cats = [cat for cat in INFANT_CATEGORIES if cat in (cats_a & cats_b)]

    names_a = {c.get("name") for c in A if c.get("name")}
    names_b = {c.get("name") for c in B if c.get("name")}
    shared_names = sorted(names_a & names_b)

    if weighted_de <= 12.0:
        reason = f"顏色非常接近（ΔE00 {weighted_de:.1f}）"
    elif shared_cats:
        reason = f"都是「{'、'.join(shared_cats)}」色系（ΔE00 {weighted_de:.1f}）"
    elif shared_names:
        reason = f"都有「{'、'.join(shared_names[:2])}」（ΔE00 {weighted_de:.1f}）"
    elif best_pair_name and best_pair_de <= 16.0:
        reason = f"主色「{best_pair_name}」很像（ΔE00 {best_pair_de:.1f}）"
    else:
        reason = f"整體配色相近（ΔE00 {weighted_de:.1f}）"

    return {
        "weighted_de": round(weighted_de, 2),
        "best_pair_de": round(best_pair_de, 2),
        "best_pair_weight": round(best_pair_weight, 3),
        "similarity": round(similarity, 3),
        "shared_categories": shared_cats,
        "shared_names": shared_names,
        "reason": reason,
    }


def find_similar_records(
    colors: list[dict[str, Any]],
    records: list[dict[str, Any]],
    limit: int = 5,
    max_de: float = 24.0,
    exclude_id: str | None = None,
) -> list[dict[str, Any]]:
    """Return past observation records with similar CIELAB colours, ranked by similarity."""
    scored: list[tuple[float, str, dict[str, Any]]] = []
    for rec in records:
        if exclude_id and rec.get("id") == exclude_id:
            continue
        rec_colors = (rec.get("analysis") or {}).get("colors") or []
        dist = color_distance(colors, rec_colors)
        if not dist:
            continue
        is_match = dist["weighted_de"] <= max_de or (
            dist["best_pair_de"] <= 16.0 and dist["best_pair_weight"] >= 0.20
        )
        if not is_match:
            continue
        # Boost slightly when the primary colour matches closely even on multi-colour toys.
        effective_sim = max(dist["similarity"], round(max(0.0, 1.0 - dist["best_pair_de"] / 30.0) * 0.85, 3))
        match_info = {**dist, "similarity": effective_sim}
        scored.append((effective_sim, rec.get("created_at", ""), {**rec, "match": match_info}))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:max(1, min(20, limit))]]


def _chroma_band(chroma_main: float | None) -> str:
    if chroma_main is None:
        return "mid"
    if chroma_main < 20.0:
        return "low"
    if chroma_main < 40.0:
        return "mid"
    return "high"


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate baby reaction patterns across colours, chroma bands, item categories and ages."""
    total = len(records)
    sentiment_counts = {"positive": 0, "neutral": 0, "negative": 0}
    cat_stats: dict[str, list[int]] = {c: [0, 0] for c in INFANT_CATEGORIES}
    chroma_stats: dict[str, list[int]] = {"high": [0, 0], "mid": [0, 0], "low": [0, 0]}
    item_cat_stats: dict[str, list[int]] = {}
    stage_stats: dict[str, list[Any]] = {}
    reaction_counter: Counter[str] = Counter()

    for rec in records:
        sent = rec.get("sentiment") or "neutral"
        if sent not in sentiment_counts:
            sent = "neutral"
        sentiment_counts[sent] += 1
        is_pos = 1 if sent == "positive" else 0

        for tag in rec.get("reactions") or []:
            reaction_counter[tag] += 1

        analysis = rec.get("analysis") or {}
        colors = analysis.get("colors") or []
        seen_cats = {c.get("infant_category") for c in colors if c.get("infant_category") in cat_stats}
        for c in seen_cats:
            cat_stats[c][0] += 1
            cat_stats[c][1] += is_pos

        band = _chroma_band(analysis.get("chroma_main"))
        chroma_stats[band][0] += 1
        chroma_stats[band][1] += is_pos

        item_cat = rec.get("category") or "未分類"
        if item_cat not in item_cat_stats:
            item_cat_stats[item_cat] = [0, 0]
        item_cat_stats[item_cat][0] += 1
        item_cat_stats[item_cat][1] += is_pos

        st_id = rec.get("stage_id") or f"{rec.get('age_months', 0)}m"
        st_label = rec.get("stage_label") or f"{rec.get('age_months', 0)} 個月"
        if st_id not in stage_stats:
            stage_stats[st_id] = [st_label, 0, 0]
        stage_stats[st_id][1] += 1
        stage_stats[st_id][2] += is_pos

    def _rate(pos: int, cnt: int) -> float:
        return round(pos / cnt, 3) if cnt else 0.0

    by_infant_category = [
        {"category": c, "count": cnt, "positive_count": pos, "positive_rate": _rate(pos, cnt)}
        for c, (cnt, pos) in cat_stats.items()
        if cnt > 0
    ]
    by_infant_category.sort(key=lambda x: (-x["positive_rate"], -x["count"]))

    by_chroma = [
        {"level": lvl, "label": CHROMA_LABELS[lvl], "count": cnt, "positive_count": pos, "positive_rate": _rate(pos, cnt)}
        for lvl in ("high", "mid", "low")
        for cnt, pos in [chroma_stats[lvl]]
        if cnt > 0
    ]

    by_item_category = [
        {"category": cat, "count": cnt, "positive_count": pos, "positive_rate": _rate(pos, cnt)}
        for cat, (cnt, pos) in item_cat_stats.items()
    ]
    by_item_category.sort(key=lambda x: (-x["count"], -x["positive_rate"]))

    by_stage = [
        {"stage_id": st_id, "stage_label": label, "count": cnt, "positive_count": pos, "positive_rate": _rate(pos, cnt)}
        for st_id, (label, cnt, pos) in stage_stats.items()
    ]

    top_reactions = [{"reaction": r, "count": cnt} for r, cnt in reaction_counter.most_common(6)]

    highlights: list[str] = []
    if total == 0:
        highlights.append("目前還沒有紀錄，多拍幾次並記下寶寶的反應，這裡就會幫你整理出他喜歡的顏色。")
    else:
        pos_pct = round(sentiment_counts["positive"] / total * 100)
        highlights.append(f"目前已經記了 {total} 筆，其中有 {sentiment_counts['positive']} 次（{pos_pct}%）寶寶看起來很感興趣。")
        if by_infant_category:
            top_c = by_infant_category[0]
            highlights.append(
                f"目前看來，寶寶對「{top_c['category']}」色系最有興趣（{top_c['positive_count']}/{top_c['count']} 次，{round(top_c['positive_rate'] * 100)}%）。"
            )
        high_c = next((x for x in by_chroma if x["level"] == "high"), None)
        low_c = next((x for x in by_chroma if x["level"] == "low"), None)
        if high_c and low_c:
            highlights.append(
                f"鮮豔（高彩度）的東西讓寶寶感興趣的比例是 {round(high_c['positive_rate'] * 100)}%（{high_c['count']} 次），淡色／米色（低彩度）則是 {round(low_c['positive_rate'] * 100)}%（{low_c['count']} 次）。"
            )
        if top_reactions:
            highlights.append(f"寶寶最常出現的反應是「{top_reactions[0]['reaction']}」（{top_reactions[0]['count']} 次）。")

    return {
        "total": total,
        "sentiment_counts": sentiment_counts,
        "by_infant_category": by_infant_category,
        "by_chroma": by_chroma,
        "by_item_category": by_item_category,
        "by_stage": by_stage,
        "top_reactions": top_reactions,
        "highlights": highlights,
    }
