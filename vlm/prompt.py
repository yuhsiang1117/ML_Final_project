"""Prompt construction and response parsing (pure Python, no model dependencies — unit-testable).

Principle: colour judgments come from the server's CIELAB measurements, not from the VLM.
The model sees the photo only to understand layout and objects, and must ground its advice
in the measured facts and the research notes we pass in.
"""
import json
import re

MAX_OBJECTS = 30
MAX_RULES = 8
MAX_TEXT = 300

SYSTEM = (
    "你是協助家長佈置嬰幼兒環境的助理，專長是色彩與嬰幼兒視覺發展。\n"
    "已知事實：嬰幼兒較容易注意到高彩度（鮮豔）、大面積、對比明顯的顏色；低彩度（淡、灰、米色）的顏色對嬰幼兒較不容易察覺。\n"
    "規則：\n"
    "1. 物品顏色是否鮮豔、是否為低彩度，一律以提供的「量測結果」為準；不要自行從照片判斷彩度。\n"
    "2. 建議必須照「建議方向」寫，不要提出相反的建議；絕對不要建議增加或保留低彩度物品來幫助辨色。\n"
    "3. 照片用來理解房間配置與物品位置，讓建議具體（放在哪裡、旁邊是什麼）。\n"
    "4. 只能根據提供的量測結果與研究資料，不要編造研究或數據。\n"
    "5. 不要做醫療或發展診斷，不要說低彩度會造成傷害；用溫和、具體、可執行的語氣。\n"
    "6. 提到物品時使用量測結果中的編號，例如「#2 盒子」，並把編號放進 objects。\n"
    "7. 使用繁體中文。只輸出一個 JSON 物件，不要有其他文字。"
)

# Suggestions that contradict the research (recommend adding / keeping low-chroma items) are dropped.
_CONTRADICTION = re.compile(r"(增加|引入|添加|加入|保持|保留|使用|利用|多放|選擇|選用|準備|提供|購買|買)[^。，,；]{0,8}(低彩度|淡色|米色|灰色|莫蘭迪)"
                            r"|低彩度[^。，,；]{0,10}(更容易|較容易|有助|幫助)")

OUTPUT_SPEC = (
    '輸出格式（JSON）：{"summary": "一句話總結這個房間對孩子的色彩狀況", '
    '"suggestions": [{"title": "簡短標題", "detail": "具體做法（放在哪裡、換成什麼顏色、為什麼）", "objects": [物品編號]}], '
    '"activities": [{"title": "遊戲名稱", "detail": "怎麼玩、適合這個年齡的原因"}]}\n'
    "請給 3 條 suggestions 與 1–2 個 activities。"
    "activities 必須符合孩子目前年齡的能力（參考「這個階段的視覺特點」與「適合的互動」），"
    "例如幾個月大的嬰兒適合近距離注視與追視，還不適合配對或命名顏色。"
)

_OBJ_REF = re.compile(r"#\s*(\d{1,3})")


def _object_refs(s: dict) -> list[int]:
    """Object ids the model listed, or (if it left `objects` empty) the #N mentions in its text."""
    ids = [int(_num(i)) for i in (s.get("objects") or []) if _num(i, -1) >= 0]
    if not ids:
        ids = [int(m) for m in _OBJ_REF.findall(f"{s.get('title', '')} {s.get('detail', '')}")]
    return list(dict.fromkeys(ids))[:10]


def _s(v, limit: int = MAX_TEXT) -> str:
    """Untrusted text from the client → plain, length-capped string."""
    return str(v if v is not None else "").replace("\n", " ").strip()[:limit]


def _num(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def sanitize_context(ctx: dict) -> dict:
    """Keep only the fields we expect, with capped sizes (the context comes from the browser)."""
    if not isinstance(ctx, dict):
        raise ValueError("context must be an object")
    stage = ctx.get("stage") or {}
    room = ctx.get("room") or {}
    out = {
        "age": _s(ctx.get("age"), 40),
        "stage": {k: _s(stage.get(k), 200) for k in ("label", "title", "summary", "example")},
        "room": {
            "level": _s(room.get("level"), 20),
            "low_chroma_share": round(_num(room.get("low_chroma_share")), 2),
            "categories_present": [_s(c, 4) for c in (room.get("categories_present") or [])][:5],
            "categories_missing": [_s(c, 4) for c in (room.get("categories_missing") or [])][:5],
            "palette": [_s(p, 30) for p in (room.get("palette") or [])][:8],
        },
        "objects": [],
        "rules": [],
    }
    for o in (ctx.get("objects") or [])[:MAX_OBJECTS]:
        if not isinstance(o, dict):
            continue
        out["objects"].append({
            "id": int(_num(o.get("id"))),
            "label": _s(o.get("label"), 30),
            "level": _s(o.get("level"), 20),
            "colors": [_s(c, 30) for c in (o.get("colors") or [])][:5],
            "notes": [_s(n, 60) for n in (o.get("notes") or [])][:6],
        })
    for r in (ctx.get("rules") or [])[:MAX_RULES]:
        if isinstance(r, dict):
            out["rules"].append({"title": _s(r.get("title"), 60), "text": _s(r.get("text")), "source": _s(r.get("source"), 60)})
    return out


LOW_NOTES = ("低彩度／接近灰白", "與背景是相近的低彩度顏色")
BLEND_NOTES = ("與背景顏色相近", "與背景是相近的低彩度顏色")


def advice_directions(ctx: dict) -> list[str]:
    """What to recommend is decided here from the measurements; the model only words it concretely."""
    room, out = ctx["room"], []
    low = [o for o in ctx["objects"] if any(n in o["notes"] for n in LOW_NOTES)]
    blend = [o for o in ctx["objects"] if any(n in o["notes"] for n in BLEND_NOTES) and o not in low]
    vivid = [o for o in ctx["objects"] if o["level"] == "明顯"]
    ref = lambda objs: "、".join(f"#{o['id']} {o['label']}" for o in objs[:4])
    if low:
        out.append(f"{ref(low)} 是低彩度：建議換成或旁邊搭配高彩度、對比明顯的物品（說明放在哪裡）。")
    if blend:
        out.append(f"{ref(blend)} 和周圍顏色太接近：建議換位置或在旁邊放對比色，讓它從背景中跳出來。")
    if room["categories_missing"]:
        out.append(f"房間缺少寶寶色類「{'、'.join(room['categories_missing'])}」：建議用具體的玩具或布品補上（例如布書、球、毯子），並說明放在照片中的哪個位置。")
    if vivid:
        out.append(f"{ref(vivid)} 已經很明顯：建議善用它，例如放在孩子看得到的近處。")
    if not out:
        out.append("房間色彩已經不錯：建議維持多樣的高彩度顏色，並定期替換位置。")
    return out


def build_user_prompt(ctx: dict) -> str:
    """ctx must already be sanitized."""
    st, room = ctx["stage"], ctx["room"]
    lines = [
        f"孩子年齡：{ctx['age']}（{st['label']}：{st['title']}）",
        f"這個階段的視覺特點：{st['summary']}",
        *([f"這個階段適合的互動（研究資料的生活舉例）：{st['example']}"] if st.get("example") else []),
        "",
        "【量測結果】（由程式在 CIELAB 色彩空間量測，請以此為準）",
        f"- 對這個年齡，房間整體：{room['level']}",
        f"- 低彩度物品佔物品面積：約 {round(room['low_chroma_share'] * 100)}%",
        f"- 已有的寶寶色類（紅黃綠藍紫）：{'、'.join(room['categories_present']) or '無'}",
        f"- 缺少的寶寶色類：{'、'.join(room['categories_missing']) or '無'}",
        f"- 房間色盤：{'、'.join(room['palette']) or '無'}",
        "- 物品：",
    ]
    for o in ctx["objects"]:
        notes = f"；狀況：{'、'.join(o['notes'])}" if o["notes"] else ""
        lines.append(f"  #{o['id']} {o['label']}：{o['level']}；顏色：{'、'.join(o['colors']) or '未知'}{notes}")
    if not ctx["objects"]:
        lines.append("  （沒有偵測到物品）")
    if ctx["rules"]:
        lines += ["", "【研究資料重點】（幼教系整理）"]
        lines += [f"- {r['title']}：{r['text']}（{r['source']}）" for r in ctx["rules"]]
    lines += ["", "【建議方向】（已由程式根據量測結果判斷，請依序把每一點寫成具體建議）"]
    lines += [f"{i}. {d}" for i, d in enumerate(advice_directions(ctx), start=1)]
    lines += ["", "請看照片中的房間配置，依照上面的建議方向，給家長具體可執行的佈置建議。", OUTPUT_SPEC]
    return "\n".join(lines)


_TOO_ADVANCED_FOR_INFANTS = re.compile(r"配對|命名|說出|分類|認識顏色名稱|叫出")


def filter_for_age(result: dict, ctx: dict) -> dict:
    """Research: colour matching starts at 1–2 years and naming around 3 — drop such games for infants."""
    if "個月" not in ctx["stage"].get("label", ""):
        return result
    acts = result.get("activities") or []
    kept = [a for a in acts if not _TOO_ADVANCED_FOR_INFANTS.search(f"{a['title']} {a['detail']}")]
    return {**result, "activities": kept, "dropped": result.get("dropped", 0) + len(acts) - len(kept)}


def _contradicts(s: dict) -> bool:
    return bool(_CONTRADICTION.search(f"{s.get('title', '')} {s.get('detail', '')}"))


def parse_response(text: str) -> dict:
    """Extract the JSON answer; fall back to plain text if the model did not follow the format."""
    text = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for c in candidates:
        try:
            data = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            suggestions = [
                {"title": _s(s.get("title"), 80), "detail": _s(s.get("detail"), 600), "objects": _object_refs(s)}
                for s in (data.get("suggestions") or []) if isinstance(s, dict)][:6]
            activities = [
                {"title": _s(a.get("title"), 80), "detail": _s(a.get("detail"), 600)}
                for a in (data.get("activities") or []) if isinstance(a, dict)][:4]
            kept_s = [s for s in suggestions if not _contradicts(s)]
            kept_a = [a for a in activities if not _contradicts(a)]
            return {
                "summary": _s(data.get("summary"), 500),
                "suggestions": kept_s,
                "activities": kept_a,
                "dropped": len(suggestions) - len(kept_s) + len(activities) - len(kept_a),
                "format_ok": True,
            }
    return {"summary": _s(text, 2000), "suggestions": [], "activities": [], "dropped": 0, "format_ok": False}


# ───────────────────────── single-object explanatory text ─────────────────────────

MAX_SIMILAR_RECORDS = 3

SYSTEM_OBJECT = (
    "你是協助家長理解嬰幼兒色彩視覺的助理。\n"
    "任務：把程式的 CIELAB 色彩量測結果與幼教系規則，轉譯成家長容易讀懂的白話解說與互動建議。\n"
    "規則：\n"
    "1. 彩度高低與明顯程度一律以提供的「量測結果」為準，不要自行推翻量測結果。\n"
    "2. 絕對不要建議增加或保留低彩度物品來幫助辨色。\n"
    "3. 若有提供「相似顏色的過往觀察紀錄」，請自然地連結寶寶過去的反應，幫助家長看出偏好與變化。\n"
    "4. 不要做醫療或發展診斷，不要說低彩度會傷害發展；語氣溫和具體。\n"
    "5. 互動建議必須符合孩子目前年齡的能力（幾個月大的嬰兒適合近距離注視與追視，不適合配對或命名顏色）。\n"
    "6. 使用繁體中文。只輸出一個 JSON 物件，不要有其他文字。"
)

OBJECT_OUTPUT_SPEC = (
    '輸出格式（JSON）：{"summary": "一句話白話總結這件物品對孩子目前的視覺效果", '
    '"explanation": "2–3 句說明為什麼規則這樣判斷（結合量測結果與研究出處；若有相似色過往紀錄也一併串連）", '
    '"tips": ["具體可執行的搭配或擺放建議（1–2 條）"], '
    '"activity": {"title": "適合這個年齡的互動方式", "detail": "具體怎麼跟孩子互動"}}'
)


def sanitize_object_context(ctx: dict) -> dict:
    """Sanitize untrusted single-object analysis + similar-record context from the browser."""
    if not isinstance(ctx, dict):
        raise ValueError("context must be an object")
    stage = ctx.get("stage") or {}
    item = ctx.get("item") or {}
    out = {
        "age": _s(ctx.get("age"), 40),
        "stage": {k: _s(stage.get(k), 200) for k in ("label", "title", "summary", "example")},
        "item": {
            "name": _s(item.get("name"), 60),
            "category": _s(item.get("category"), 30),
            "level": _s(item.get("level"), 20),
            "chroma_main": round(_num(item.get("chroma_main")), 1),
            "colors": [_s(c, 30) for c in (item.get("colors") or [])][:5],
            "conditions": [_s(c, 60) for c in (item.get("conditions") or [])][:6],
        },
        "rules": [],
        "similar_records": [],
    }
    for r in (ctx.get("rules") or [])[:MAX_RULES]:
        if isinstance(r, dict):
            out["rules"].append({
                "title": _s(r.get("title"), 60),
                "text": _s(r.get("text")),
                "source": _s(r.get("source"), 60),
            })
    for rec in (ctx.get("similar_records") or [])[:MAX_SIMILAR_RECORDS]:
        if isinstance(rec, dict):
            out["similar_records"].append({
                "category": _s(rec.get("category"), 30),
                "name": _s(rec.get("name"), 50),
                "age": _s(rec.get("age"), 24),
                "reactions": [_s(t, 24) for t in (rec.get("reactions") or [])][:5],
                "note": _s(rec.get("note"), 200),
                "reason": _s(rec.get("reason"), 80),
            })
    return out


def build_object_prompt(ctx: dict) -> str:
    """Build prompt for single-object explanatory text (ctx must already be sanitized)."""
    st, item = ctx["stage"], ctx["item"]
    title_parts = [p for p in (item["category"], item["name"]) if p]
    item_title = "／".join(title_parts) if title_parts else "這件物品"
    lines = [
        f"孩子年齡：{ctx['age']}（{st['label']}：{st['title']}）",
        f"這個階段的視覺特點：{st['summary']}",
        *([f"適合的互動舉例：{st['example']}"] if st.get("example") else []),
        "",
        "【單件量測結果】（CIELAB 色彩空間量測，請以此為準）",
        f"- 物品：{item_title}",
        f"- 對這個年齡的明顯程度：{item['level']}（主要彩度 {item['chroma_main']}）",
        f"- 主要顏色：{'、'.join(item['colors']) or '未知'}",
        f"- 偵測條件：{'、'.join(item['conditions']) or '無特殊提醒條件'}",
    ]
    if ctx["rules"]:
        lines += ["", "【觸發的研究規則】"]
        lines += [f"- {r['title']}：{r['text']}（{r['source']}）" for r in ctx["rules"]]
    if ctx["similar_records"]:
        lines += ["", "【相似顏色的過往觀察紀錄】（家長先前實際觀察到的寶寶反應）"]
        for rec in ctx["similar_records"]:
            rx = "、".join(rec["reactions"])
            body = rec["note"] or rx or "有紀錄"
            lines.append(
                f"- [分類：{rec['category'] or '未分類'}] [年齡：{rec['age']}] "
                f"{rec['name']}：{body}（{rec['reason']}）"
            )
    lines += ["", "請根據以上量測結果、規則與過往觀察紀錄，寫出家長容易懂的解說與互動建議。", OBJECT_OUTPUT_SPEC]
    return "\n".join(lines)


def parse_object_response(text: str) -> dict:
    """Parse single-object LLM explanation JSON with contradiction filtering."""
    text = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for c in candidates:
        try:
            data = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            raw_tips = [_s(t, 300) for t in (data.get("tips") or []) if _s(t, 300)][:4]
            kept_tips = [t for t in raw_tips if not _CONTRADICTION.search(t)]
            act = data.get("activity") if isinstance(data.get("activity"), dict) else None
            activity = None
            dropped = len(raw_tips) - len(kept_tips)
            if act:
                a_obj = {"title": _s(act.get("title"), 80), "detail": _s(act.get("detail"), 400)}
                if a_obj["title"] or a_obj["detail"]:
                    if _contradicts(a_obj):
                        dropped += 1
                    else:
                        activity = a_obj
            return {
                "summary": _s(data.get("summary"), 300),
                "explanation": _s(data.get("explanation"), 800),
                "tips": kept_tips,
                "activity": activity,
                "dropped": dropped,
                "format_ok": True,
            }
    return {"summary": _s(text, 1200), "explanation": "", "tips": [], "activity": None, "dropped": 0, "format_ok": False}


def filter_object_for_age(result: dict, ctx: dict) -> dict:
    """Drop overly advanced colour-naming/matching activities for infants (< 12m)."""
    if "個月" not in ctx["stage"].get("label", ""):
        return result
    act = result.get("activity")
    if act and _TOO_ADVANCED_FOR_INFANTS.search(f"{act.get('title', '')} {act.get('detail', '')}"):
        return {**result, "activity": None, "dropped": result.get("dropped", 0) + 1}
    return result
