"""忠實度檢查的評估：NLI 模型能不能分辨「段落支持這句話」和「段落沒這樣說或說的相反」。

分數是「段落 → 句子」的蘊含機率。門檻只看 dev 選，test 只用來報告。
用法同 eval_rag.py：... vlm python -m experiments.eval_faithfulness [模型名稱 ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from vlm.corpus import load_passages
from vlm.rag import CORPUS

PAIRS = json.loads(Path(__file__).with_name("faithfulness_pairs.json").read_text(encoding="utf-8"))["pairs"]
MODELS = ["MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7", "MoritzLaurer/bge-m3-zeroshot-v2.0"]


def main() -> None:
    passages = load_passages(CORPUS.read_text(encoding="utf-8"))
    src = [next(p for p in passages if x["src"] in f"{p.title}\n{p.text}") for x in PAIRS]
    ok = np.array([x["ok"] for x in PAIRS])
    dev = np.array([x["split"] == "dev" for x in PAIRS])
    for name in sys.argv[1:] or MODELS:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name).eval()
        ent = next(i for i, l in model.config.id2label.items() if l.lower().startswith("entail"))
        t = time.time()
        with torch.inference_mode():
            b = tok([f"{p.title}。{p.text}" for p in src], [x["text"] for x in PAIRS], padding=True, truncation=True, max_length=512, return_tensors="pt")
            s = model(**b).logits.softmax(-1)[:, int(ent)].float().numpy()
        ms = 1000 * (time.time() - t) / len(PAIRS)
        cand = np.unique(np.round(s[dev], 3))
        # prefer dropping a good sentence over showing a wrong one: fewest false passes first
        thr = min(cand, key=lambda c: (2 * np.sum((s[dev] >= c) & ~ok[dev]) + np.sum((s[dev] < c) & ok[dev]), c))
        print(f"\n# {name}  {ms:.0f} ms/pair on CPU, dev threshold {thr:.2f}")
        for part, m in (("dev", dev), ("test", ~dev)):
            keep = s >= thr
            auc = np.mean([(a > c) + .5 * (a == c) for a in s[m & ok] for c in s[m & ~ok]])
            print(f"  {part:4s} AUC {auc:.2f} | supported kept {np.sum(keep & ok & m)}/{np.sum(ok & m)} | unsupported blocked {np.sum(~keep & ~ok & m)}/{np.sum(~ok & m)}")
        for x, v in zip(PAIRS, s):
            if (v >= thr) != x["ok"]:
                print(f"    {'WRONGLY SHOWN' if v >= thr else 'wrongly dropped'} {v:.2f} [{x['split']}] {x['text']}")


if __name__ == "__main__":
    main()
