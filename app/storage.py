"""SQLite persistence for parent observation records.

Records are only saved when the parent explicitly chooses to store an observation.
Database defaults to `data/records.db` (ignored by git and Docker build context) and
can be overridden with the `RECORDS_DB_PATH` environment variable.
"""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "records.db"
MAX_THUMBNAIL_LEN = 250_000
VALID_SENTIMENTS = {"positive", "neutral", "negative"}

_POSITIVE_HINTS = ("主動伸手", "持續注視", "微笑", "興奮", "抓握", "反覆把玩", "喜歡", "專注")
_NEGATIVE_HINTS = ("轉頭", "避開", "推開", "抗拒", "哭", "不喜歡")


class RecordValidationError(ValueError):
    """Raised when incoming observation record data is invalid."""


def _resolve_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env = os.environ.get("RECORDS_DB_PATH")
    return Path(env) if env else DEFAULT_DB_PATH


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = _resolve_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path | None = None) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS records (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                name TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT '',
                age_months INTEGER NOT NULL DEFAULT 6,
                stage_id TEXT NOT NULL DEFAULT '',
                stage_label TEXT NOT NULL DEFAULT '',
                reactions_json TEXT NOT NULL DEFAULT '[]',
                sentiment TEXT NOT NULL DEFAULT 'neutral',
                note TEXT NOT NULL DEFAULT '',
                thumbnail TEXT NOT NULL DEFAULT '',
                analysis_json TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_records_created ON records(created_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_records_category ON records(category)")


def _clean_text(val: Any, max_len: int) -> str:
    if val is None:
        return ""
    return str(val).strip()[:max_len]


def _clean_reactions(val: Any) -> list[str]:
    if not isinstance(val, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in val[:12]:
        s = _clean_text(item, 40)
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def infer_sentiment(reactions: list[str], note: str = "", explicit: str | None = None) -> str:
    if explicit in VALID_SENTIMENTS:
        return str(explicit)
    joined = " ".join(reactions) + " " + (note or "")
    pos = any(k in joined for k in _POSITIVE_HINTS)
    neg = any(k in joined for k in _NEGATIVE_HINTS)
    if pos and not neg:
        return "positive"
    if neg and not pos:
        return "negative"
    return "neutral"


def _clean_colors(colors: Any) -> list[dict[str, Any]]:
    if not isinstance(colors, list):
        return []
    out: list[dict[str, Any]] = []
    for c in colors[:10]:
        if not isinstance(c, dict):
            continue
        lab = c.get("lab")
        if not isinstance(lab, list) or len(lab) != 3:
            continue
        try:
            lab_clean = [round(float(v), 2) for v in lab]
            ratio = round(max(0.0, min(1.0, float(c.get("ratio", 0.0)))), 4)
        except (TypeError, ValueError):
            continue
        out.append({
            "hex": _clean_text(c.get("hex"), 16),
            "name": _clean_text(c.get("name"), 20),
            "ratio": ratio,
            "lab": lab_clean,
            "chroma_level": _clean_text(c.get("chroma_level"), 16),
            "infant_category": _clean_text(c.get("infant_category"), 8) or None,
        })
    return out


def _clean_analysis(val: Any) -> dict[str, Any]:
    if not isinstance(val, dict):
        return {"colors": [], "conditions": []}
    out: dict[str, Any] = {
        "visibility_level": _clean_text(val.get("visibility_level"), 16),
        "conditions": [_clean_text(x, 40) for x in (val.get("conditions") or [])[:12] if _clean_text(x, 40)],
        "colors": _clean_colors(val.get("colors")),
    }
    for num_key in ("chroma_main", "chroma_mean", "object_bg_delta_e", "contrast_ratio"):
        if num_key in val and val[num_key] is not None:
            try:
                out[num_key] = round(float(val[num_key]), 3)
            except (TypeError, ValueError):
                pass
    return out


def _clean_thumbnail(val: Any) -> str:
    s = _clean_text(val, MAX_THUMBNAIL_LEN)
    if s and not s.startswith("data:image/"):
        return ""
    return s


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "name": row["name"],
        "category": row["category"],
        "age_months": row["age_months"],
        "stage_id": row["stage_id"],
        "stage_label": row["stage_label"],
        "reactions": json.loads(row["reactions_json"] or "[]"),
        "sentiment": row["sentiment"],
        "note": row["note"],
        "thumbnail": row["thumbnail"],
        "analysis": json.loads(row["analysis_json"] or "{}"),
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def create_record(payload: dict[str, Any], db_path: str | Path | None = None) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise RecordValidationError("紀錄格式錯誤")
    init_db(db_path)

    name = _clean_text(payload.get("name"), 80)
    category = _clean_text(payload.get("category"), 40) or "未分類"
    note = _clean_text(payload.get("note"), 1000)
    reactions = _clean_reactions(payload.get("reactions"))
    if not (name or note or reactions):
        raise RecordValidationError("請至少填寫物件名稱、寶寶反應或觀察筆記其中一項")

    try:
        age_months = max(0, min(60, int(payload.get("age_months", 6))))
    except (TypeError, ValueError) as e:
        raise RecordValidationError("age_months 格式錯誤") from e

    stage_id = _clean_text(payload.get("stage_id"), 24)
    stage_label = _clean_text(payload.get("stage_label"), 40)
    sentiment = infer_sentiment(reactions, note, payload.get("sentiment"))
    thumbnail = _clean_thumbnail(payload.get("thumbnail"))
    analysis = _clean_analysis(payload.get("analysis"))

    now = _now_iso()
    rec_id = f"rec_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO records (
                id, created_at, updated_at, name, category, age_months,
                stage_id, stage_label, reactions_json, sentiment, note, thumbnail, analysis_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec_id, now, now, name, category, age_months,
                stage_id, stage_label, json.dumps(reactions, ensure_ascii=False),
                sentiment, note, thumbnail, json.dumps(analysis, ensure_ascii=False),
            ),
        )
        row = conn.execute("SELECT * FROM records WHERE id = ?", (rec_id,)).fetchone()
    return _row_to_dict(row)


def get_record(record_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
    return _row_to_dict(row) if row else None


def list_records(
    category: str | None = None,
    q: str | None = None,
    age_min: int | None = None,
    age_max: int | None = None,
    limit: int = 200,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []
    if category:
        clauses.append("category = ?")
        params.append(category.strip())
    if q:
        like = f"%{q.strip()}%"
        clauses.append("(name LIKE ? OR note LIKE ? OR category LIKE ? OR reactions_json LIKE ?)")
        params.extend([like, like, like, like])
    if age_min is not None:
        clauses.append("age_months >= ?")
        params.append(int(age_min))
    if age_max is not None:
        clauses.append("age_months <= ?")
        params.append(int(age_max))

    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    lim = max(1, min(500, int(limit)))
    sql = f"SELECT * FROM records {where} ORDER BY created_at DESC LIMIT ?"
    params.append(lim)
    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def update_record(record_id: str, patch: dict[str, Any], db_path: str | Path | None = None) -> dict[str, Any] | None:
    if not isinstance(patch, dict):
        raise RecordValidationError("更新格式錯誤")
    existing = get_record(record_id, db_path=db_path)
    if not existing:
        return None

    name = _clean_text(patch["name"], 80) if "name" in patch else existing["name"]
    category = (_clean_text(patch["category"], 40) or "未分類") if "category" in patch else existing["category"]
    note = _clean_text(patch["note"], 1000) if "note" in patch else existing["note"]
    reactions = _clean_reactions(patch["reactions"]) if "reactions" in patch else existing["reactions"]
    if "age_months" in patch:
        try:
            age_months = max(0, min(60, int(patch["age_months"])))
        except (TypeError, ValueError) as e:
            raise RecordValidationError("age_months 格式錯誤") from e
    else:
        age_months = existing["age_months"]
    stage_id = _clean_text(patch["stage_id"], 24) if "stage_id" in patch else existing["stage_id"]
    stage_label = _clean_text(patch["stage_label"], 40) if "stage_label" in patch else existing["stage_label"]
    explicit_sentiment = patch.get("sentiment") if "sentiment" in patch else None
    sentiment = infer_sentiment(reactions, note, explicit_sentiment)
    updated_at = _now_iso()

    with _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE records
               SET updated_at = ?, name = ?, category = ?, age_months = ?,
                   stage_id = ?, stage_label = ?, reactions_json = ?, sentiment = ?, note = ?
             WHERE id = ?
            """,
            (
                updated_at, name, category, age_months, stage_id, stage_label,
                json.dumps(reactions, ensure_ascii=False), sentiment, note, record_id,
            ),
        )
        row = conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
    return _row_to_dict(row) if row else None


def delete_record(record_id: str, db_path: str | Path | None = None) -> bool:
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM records WHERE id = ?", (record_id,))
    return cur.rowcount > 0
