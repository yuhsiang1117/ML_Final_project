"""Splits the education team's research notes (docs/project背景.md) into passages for retrieval.

Pure Python, no model dependencies. The document is the single source: edit it and the index
rebuilds itself (see rag.Retriever). Splitting follows its structure instead of a fixed length:
a section's bullets stay together up to MAX_CHARS, each quote block and each table row is its own
passage, and every passage carries its heading and the age range it is about.
"""
import re
from dataclasses import dataclass, field

MAX_CHARS = 260

# Left out of the index on purpose. Matched against the heading path.
EXCLUDE = (
    "專題主題",          # project pitch: says low chroma is "very negative", which the literature does not support (PLAN §2)
    "五個視覺發展階段",  # table from a commercial blog; its 20/25 acuity at 6 months contradicts §5 (0.1)
    "參考資料",
)

# Figures the project has flagged as unverified (stages.json `_gaps`); shown with the passage.
CAVEATS = {"視力數值": "1 歲約 0.5 的原始出處還在確認中"}

# Everyday words → the term the notes use. Added to the search query and explained to the model.
GLOSSARY = (
    (re.compile(r"米色|奶油色|奶茶色|莫蘭迪|大地色|淡色|灰灰|淡淡|粉嫩|\bbeige\b|\bpastel|\bpale\b|\bmuted\b|\bneutral", re.I), "低彩度 顏色",
     "問題裡的米色、奶油色、莫蘭迪色等淡色，就是資料裡說的「低彩度」"),
    (re.compile(r"鮮豔|鮮艷|亮色|\bbright|\bvivid|\bcolou?rful", re.I), "高彩度 鮮豔色彩", "問題裡的鮮豔、亮色，就是資料裡說的「高彩度」"),
    (re.compile(r"繪本|圖畫書|故事書|\bbooks?\b|\bpictures?\b", re.I), "書頁 圖片 圖像", "問題裡的繪本、圖畫書，資料裡寫成「書頁」或「圖片」"),
)

# Works cited in the text → (label, link listed in the document's references)
WORKS = {
    "Skelton": ("Skelton et al., 2022", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9314692/"),
    "Maule": ("Maule et al., 2023", "https://doi.org/10.1146/annurev-psych-032720-040512"),
    "Newman": ("Newman et al., 2026", "https://doi.org/10.1016/j.jecp.2026.106472"),
    "Franklin & Davies": ("Franklin & Davies, 2004", None),
}


@dataclass
class Passage:
    id: str
    section: str
    title: str
    text: str
    age: tuple[float, float] | None = None  # months, inclusive
    caveat: str = ""
    works: list[tuple[str, str | None]] = field(default_factory=list)
    rule: str = ""  # for the per-age reminders: which condition it is about (one reminder per age band)

    @property
    def search_text(self) -> str:
        return f"{self.section}\n{self.title}\n{self.text}"

    @property
    def source(self) -> str:
        return "、".join(w[0] for w in self.works) or "幼教系整理"


_NUM = r"(\d+(?:\.\d+)?)"
_RANGE = re.compile(_NUM + r"\s*(?:～|~|–|-|至|到)\s*" + _NUM + r"\s*(個月|歲|月)")
_BIRTH = re.compile(r"出生\s*(?:～|~|–|-|至|到)\s*" + _NUM + r"\s*個月")
_ONE = re.compile(_NUM + r"\s*(個多月|個月|歲半|歲|months?\b|month-old|years?\b|year-old)", re.I)
_CJK_NUM = {"一": "1", "二": "2", "兩": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8",
            "九": "9", "十": "10", "十一": "11", "十二": "12"}
_CJK_AGE = re.compile(r"(十一|十二|[一二兩三四五六七八九十])\s*(?=個多?月|歲)")


def parse_age(text: str) -> tuple[float, float] | None:
    """The age (months) a heading or question talks about, or None."""
    text = _CJK_AGE.sub(lambda m: _CJK_NUM[m.group(1)], text)
    if m := _BIRTH.search(text):
        return 0, float(m.group(1))
    if m := _RANGE.search(text):
        k = 12 if m.group(3) == "歲" else 1
        return float(m.group(1)) * k, float(m.group(2)) * k
    if m := _ONE.search(text):
        n, unit = float(m.group(1)), m.group(2).lower()
        if unit.startswith("year") or unit.startswith("歲"):
            n = n * 12 + (6 if unit == "歲半" else 0)
            return n, n + (0 if unit == "歲半" else 11)
        return n, n
    if re.search(r"新生兒|剛出生|newborn", text, re.I):
        return 0, 1
    return None


def _plain(s: str) -> str:
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"[*_`]{1,3}", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _works(text: str) -> list[tuple[str, str | None]]:
    return [w for key, w in WORKS.items() if key in text]


def _split(items: list[str]) -> list[str]:
    """Pack bullets into passages of at most MAX_CHARS (a single long bullet stays whole)."""
    out, cur = [], ""
    for it in items:
        if cur and len(cur) + len(it) > MAX_CHARS:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n{it}" if cur else it
    return out + [cur] if cur else out


def load_passages(markdown: str) -> list[Passage]:
    out: list[Passage] = []
    path: dict[int, str] = {}
    bullets: list[str] = []
    quote: list[str] = []
    table: list[list[str]] = []

    def add(title: str, text: str, rule: str = "") -> None:
        full = " / ".join(path[k] for k in sorted(path))
        if not full or any(x in full for x in EXCLUDE):  # `not full`: the preamble before the first heading
            return
        caveat = next((c for k, c in CAVEATS.items() if k in title), "")
        section = path[min(path)] if path else ""
        out.append(Passage(f"p{len(out) + 1}", section, title, text, parse_age(title), caveat, _works(text), rule))

    def title() -> str:
        return path[max(path)] if path else ""

    def close_block() -> None:
        """A blank line or a heading ends a quote block or a table."""
        if quote:
            add(f"{title()}：{quote[0]}" if len(quote) > 1 else title(), "\n".join(quote[1:] or quote))
            quote.clear()
        if len(table) > 2:
            head, rows = table[0], table[2:]
            if head[0] == "年齡" and len(head) == 2:
                add("視力數值", "；".join(f"{a}：{b}" for a, b in rows))
            elif head[0] == "年齡":  # app reminders: age | detected | text
                for a, cond, text in rows:
                    add(f"{a}看到「{cond}」", text, rule=re.split(r"[／、]", cond)[0])
            elif len(head) == 3:  # ability | what it is | when
                for name, desc, when in rows:
                    add(name, f"{name}：{desc}。發展時間：{when}。")
        table.clear()

    def close_section() -> None:
        close_block()
        for part in _split(bullets):
            add(title(), part)
        bullets.clear()

    for raw in markdown.splitlines():
        line = raw.strip()
        if m := re.match(r"(#{2,4})\s+(.*)", line):
            close_section()
            level = len(m.group(1))
            path = {k: v for k, v in path.items() if k < level}
            path[level] = re.sub(r"^(?:（\d+）|\d+\.)\s*", "", _plain(m.group(2)))  # "（3）2～3 個月…" → "2～3 個月…"
        elif not line or line.startswith("# "):
            close_block()
        elif line.startswith(">"):
            if body := _plain(re.sub(r"^>\s*(?:-\s*)?", "", line)):
                quote.append(body)
        elif line.startswith("|"):
            table.append([_plain(c) for c in line.strip("|").split("|")])
        else:
            bullets.append(_plain(re.sub(r"^-\s+", "", line)))
    close_section()
    return out
