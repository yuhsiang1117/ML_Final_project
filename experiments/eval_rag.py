"""育兒問答的檢索評估：比較關鍵字、語意、月齡三種線索，以及不同的 embedding 模型。

題目在 experiments/rag_questions.json：dev 用來調參數，test 只用來報告。
指標：recall@k（前 k 段有沒有找到正確段落）、MRR@8，95% 信賴區間以題目為單位 bootstrap。
沒有答案的題目另外看：最高語意相似度能不能把它們和有答案的題目分開（ROC AUC）。

用法（在 vlm 映像裡執行，掛入整個專案；模型會下載到共用快取）：
  docker compose -f docker/compose.yaml run --rm --no-deps -v "$PWD:/repo:ro" -w /repo \
      -e CUDA_VISIBLE_DEVICES= vlm python -m experiments.eval_rag [模型名稱 ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from vlm.corpus import load_passages
from vlm.rag import CORPUS, Encoder, Retriever

QUESTIONS = json.loads(Path(__file__).with_name("rag_questions.json").read_text(encoding="utf-8"))["questions"]
DEFAULT_MODELS = ["BAAI/bge-small-zh-v1.5", "intfloat/multilingual-e5-small", "BAAI/bge-m3"]
VARIANTS = {"BM25": ("bm25",), "語意": ("dense",), "BM25+語意": ("bm25", "dense"), "BM25+語意+月齡": ("bm25", "dense", "age"),
            "BM25+語意+月齡+詞彙": ("bm25", "dense", "age", "expand")}


def is_gold(p, gold) -> bool:
    return any(g in p.title or g in p.text for g in gold)


def first_hit(r: Retriever, q: dict, use) -> int | None:
    for i, h in enumerate(r.search(q["q"], q["age"], k=8, use=use)):
        if is_gold(h["passage"], q["gold"]):
            return i
    return None


def ci(x: np.ndarray, rng) -> str:
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return f"{x.mean():.2f} [{np.percentile(b, 2.5):.2f},{np.percentile(b, 97.5):.2f}]"


def report(name: str, r: Retriever, use, split: str) -> None:
    qs = [q for q in QUESTIONS if q["gold"] and q["split"] == split]
    ranks = [first_hit(r, q, use) for q in qs]
    cols = [np.array([x is not None and x < k for x in ranks], float) for k in (1, 3, 5, 8)]
    cols.append(np.array([0 if x is None else 1 / (x + 1) for x in ranks]))
    rng = np.random.default_rng(0)
    print(f"{name:34s} {split:4s} " + "  ".join(ci(c, rng) for c in cols))


def auc(pos, neg) -> float:
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def main() -> None:
    passages = load_passages(CORPUS.read_text(encoding="utf-8"))
    for q in QUESTIONS:  # a typo in a gold fragment would silently count as a miss
        for g in q["gold"]:
            assert any(is_gold(p, [g]) for p in passages), f"no passage matches gold {g!r} of {q['q']!r}"
    print(f"{len(passages)} passages, {len(QUESTIONS)} questions "
          f"({sum(bool(q['gold']) for q in QUESTIONS)} answerable)\n")
    print(f"{'':34s} {'':4s} {'recall@1':16s}  {'recall@3':16s}  {'recall@5':16s}  {'recall@8':16s}  MRR@8")
    base = Retriever(passages)
    for split in ("dev", "test"):
        report("BM25", base, ("bm25",), split)
    for model in sys.argv[1:] or DEFAULT_MODELS:
        t = time.time()
        enc = Encoder(model)
        r = Retriever(passages, enc)
        built = time.time() - t
        t = time.time()
        enc(["寶寶 3 個月，米色床圍需要換嗎？"], query=True)
        print(f"\n# {model}  (load+index {built:.1f}s, one query {1000 * (time.time() - t):.0f} ms, "
              f"{sum(p.numel() for p in enc.model.parameters()) / 1e6:.0f}M params)")
        for name, use in VARIANTS.items():
            if "dense" in use:
                for split in ("dev", "test"):
                    report(name, r, use, split)
        for split in ("dev", "test"):
            top = {True: [], False: []}
            for q in (q for q in QUESTIONS if q["split"] == split):
                top[bool(q["gold"])].append(max(h["dense"] for h in r.search(q["q"], q["age"])))
            print(f"no-answer separation {split}: AUC {auc(top[True], top[False]):.2f}  "
                  f"answerable min {min(top[True]):.2f}  unanswerable max {max(top[False]):.2f}")
        for q in QUESTIONS:
            if q["gold"] and q["split"] == "dev" and first_hit(r, q, VARIANTS["BM25+語意+月齡+詞彙"]) is None:
                print("  dev miss:", q["q"])


if __name__ == "__main__":
    main()
