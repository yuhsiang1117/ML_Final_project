"""Retrieval over the research passages: keyword (BM25) + semantic (embedding) + age, fused by rank.

  BM25       – character bigrams for Chinese, whole words for Latin text; no tokenizer needed.
  embedding  – a small sentence encoder on the CPU, so it never competes with the VLM for the GPU.
  age        – demotes passages about another age. Strong when the question names an age, weak when it
               only comes from the app's setting (parents also ask about later ages).

Parents say 米色 or "beige" where the research says 低彩度, so corpus.GLOSSARY adds the research term.

The three rankings are merged with reciprocal rank fusion. If the encoder cannot be loaded
(e.g. offline on first start) retrieval keeps working with keywords and age only.
experiments/eval_rag.py compares the variants and the encoders.
"""
import math
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .corpus import GLOSSARY, Passage, load_passages, parse_age

CORPUS = Path(os.environ.get("RAG_CORPUS", Path(__file__).resolve().parents[1] / "docs" / "project背景.md"))
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
RRF_K = 60
TOP_K = 8  # passages are short (about 100 characters), so the model can be given a few extra
# A sentence this close to the question is shown first even if the small model overlooked it. On the dev
# questions every sentence above 0.70 was a right one, and the closest off-topic question reached 0.63.
SURE_SENTENCE = 0.70
AGE_PENALTY = {"question": 0.5, "setting": 0.15}  # share of the score lost when the age is 6+ months off

# How each encoder family wants its inputs: (query prefix, passage prefix, pooling)
_BGE_ZH_QUERY = "为这个句子生成表示以用于检索相关文章："


def _recipe(name: str) -> tuple[str, str, str]:
    n = name.lower()
    if "e5" in n:
        return "query: ", "passage: ", "mean"
    if "bge" in n and "zh" in n:
        return _BGE_ZH_QUERY, "", "cls"
    return "", "", "cls"


def tokens(text: str) -> list[str]:
    text = text.lower()
    out = re.findall(r"[a-z]{2,}|\d+", text)
    for run in re.findall(r"[一-鿿]+", text):
        out += [run[i:i + 2] for i in range(len(run) - 1)] or [run]
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.tf = [Counter(tokens(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.tf], float)
        df = Counter(t for c in self.tf for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.norm = k1 * (1 - b + b * self.len / self.len.mean())
        self.k1 = k1

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tf))
        for t in set(tokens(query)):
            if t in self.idf:
                f = np.array([c[t] for c in self.tf], float)
                out += self.idf[t] * f * (self.k1 + 1) / (f + self.norm)
        return out


class Encoder:
    """Sentence embeddings with plain transformers (no extra dependency), on the CPU."""

    def __init__(self, name: str = EMBED_MODEL):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.name, self.torch = name, torch
        self.q_prefix, self.p_prefix, self.pool = _recipe(name)
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()
        self._lock = threading.Lock()

    def __call__(self, texts: list[str], query: bool = False) -> np.ndarray:
        prefix = self.q_prefix if query else self.p_prefix
        torch, out = self.torch, []
        with self._lock, torch.inference_mode():
            for i in range(0, len(texts), 16):
                b = self.tok([prefix + t for t in texts[i:i + 16]], padding=True, truncation=True,
                             max_length=512, return_tensors="pt")
                h = self.model(**b).last_hidden_state
                if self.pool == "mean":
                    m = b["attention_mask"].unsqueeze(-1)
                    v = (h * m).sum(1) / m.sum(1)
                else:
                    v = h[:, 0]
                out.append(torch.nn.functional.normalize(v, dim=-1).float().numpy())
        return np.concatenate(out)


def expand(question: str) -> str:
    return " ".join([question, *(term for pat, term, _ in GLOSSARY if pat.search(question))])


def age_gap(p: Passage, age: tuple[float, float] | None) -> float:
    """Months between the passage's age range and `age`; 0 when they meet or one of them has no age."""
    if age is None or p.age is None:
        return 0.0
    return max(p.age[0] - age[1], age[0] - p.age[1], 0.0)


class Retriever:
    def __init__(self, passages: list[Passage], encoder=None):
        self.passages = passages
        self.bm25 = BM25([p.search_text for p in passages])
        self.encoder = encoder
        self.vecs = encoder([p.search_text for p in passages]) if encoder else None

    def sure_sentence(self, question: str, sentences: list[str]) -> int | None:
        """Index of a sentence that clearly answers the question, or None."""
        if self.encoder is None or not sentences:
            return None
        sim = self.encoder(sentences) @ self.encoder([question], query=True)[0]
        best = int(sim.argmax())
        return best if sim[best] >= SURE_SENTENCE else None

    def search(self, question: str, age_months: float | None = None, k: int = TOP_K,
               use=("bm25", "dense", "age", "expand")) -> list[dict]:
        """Top-k passages: [{passage, score, dense}] (dense = cosine similarity, None without an encoder)."""
        n = len(self.passages)
        fused = np.zeros(n)
        dense = None
        query = expand(question) if "expand" in use else question

        def add_ranking(scores: np.ndarray, weight: float = 1.0) -> None:
            rank = np.empty(n)
            rank[np.argsort(-scores, kind="stable")] = np.arange(n)
            fused[:] += np.where(scores > 0, weight / (RRF_K + 1 + rank), 0)

        if self.encoder is not None:
            dense = self.vecs @ self.encoder([query], query=True)[0]
        if "bm25" in use:
            add_ranking(self.bm25.scores(query))
        if "dense" in use and dense is not None:
            add_ranking(dense)
        if "age" in use:
            asked = parse_age(question)
            age = asked or (None if age_months is None else (age_months, age_months))
            w = AGE_PENALTY["question" if asked else "setting"]
            gaps = np.array([age_gap(p, age) for p in self.passages])
            fused *= 1 - w * np.minimum(gaps / 6, 1)
            if age:  # of the reminders about one condition, only those for the closest age apply
                for rule in {p.rule for p in self.passages if p.rule}:
                    rows = [i for i, p in enumerate(self.passages) if p.rule == rule]
                    fused[[i for i in rows if gaps[i] > min(gaps[rows])]] = 0
        order = np.argsort(-fused, kind="stable")[:k]
        return [{"passage": self.passages[i], "score": float(fused[i]),
                 "dense": None if dense is None else float(dense[i])} for i in order if fused[i] > 0]


class Index:
    """Lazily built retriever that follows edits to the corpus file."""

    def __init__(self, path: Path = CORPUS, model: str = EMBED_MODEL):
        self.path, self.model = Path(path), model
        self.encoder = None
        self.encoder_error: str | None = None
        self._retry_at = 0.0
        self._retriever: Retriever | None = None
        self._mtime = 0.0
        self._lock = threading.Lock()

    def get(self) -> Retriever:
        with self._lock:
            if self.encoder is None and self.model and time.time() >= self._retry_at:
                try:
                    self.encoder, self.encoder_error = Encoder(self.model), None
                    self._retriever = None  # rebuild with embeddings
                except Exception as e:  # noqa: BLE001 — keyword search still works; shown in /health
                    self.encoder_error = f"{type(e).__name__}: {e}"[:200]
                    self._retry_at = time.time() + 300
            mtime = self.path.stat().st_mtime
            if self._retriever is None or mtime != self._mtime:
                self._retriever = Retriever(load_passages(self.path.read_text(encoding="utf-8")), self.encoder)
                self._mtime = mtime
            return self._retriever

    def status(self) -> dict:
        r = self._retriever
        return {"ready": r is not None, "passages": len(r.passages) if r else 0,
                "embed_model": self.model if self.encoder else None, "error": self.encoder_error}
