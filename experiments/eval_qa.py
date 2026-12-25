"""育兒問答的整體評估：對執行中的服務提問，看該回答的有沒有引用正確段落、不該回答的有沒有拒答。

題目同 eval_rag.py（experiments/rag_questions.json），dev 用來調整，test 只用來報告。
一次會送出 48 個請求。只對 VLM_MODE=local 的服務執行：agy 模式會用掉 Google 帳號一大半的每週額度。
用法（服務啟動後，在主機上執行）：python3 -m experiments.eval_qa [http://127.0.0.1:8080]
"""
import json
import sys
import urllib.request
from pathlib import Path

QUESTIONS = json.loads(Path(__file__).with_name("rag_questions.json").read_text(encoding="utf-8"))["questions"]


def ask(base: str, q: dict) -> dict:
    body = json.dumps({"question": q["q"], "age_months": q["age"]}).encode()
    req = urllib.request.Request(base + "/api/advice/ask", data=body, headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))


def main() -> None:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
    if json.load(urllib.request.urlopen(base + "/api/advice/health"))["external"] and "--use-quota" not in sys.argv:
        sys.exit("這個服務是 agy 模式，評估會用掉 Google 帳號的每週額度。確定要跑請加 --use-quota。")
    for split in ("dev", "test"):
        n = {"ans": 0, "answered": 0, "first": 0, "any": 0, "cited": 0, "right": 0, "none": 0, "refused": 0}
        secs, misses = [], []
        for q in (q for q in QUESTIONS if q["split"] == split):
            r = ask(base, q)
            secs.append(r["elapsed_s"])
            if not q["gold"]:
                n["none"] += 1
                n["refused"] += not r["answerable"]
                if r["answerable"]:
                    misses.append(f"該拒答卻回答：{q['q']} → {r['points'][0]['text'][:40]}")
                continue
            n["ans"] += 1
            n["answered"] += r["answerable"]
            hit = [any(g in s["title"] or g in s["text"] for g in q["gold"]) for s in r["sources"]]
            n["first"] += bool(hit and hit[0])
            n["any"] += any(hit)
            n["cited"] += len(hit)
            n["right"] += sum(hit)
            if not any(hit):
                misses.append(f"{'引用不到正確段落' if hit else '沒有回答'}：{q['q']}")
        print(f"\n[{split}] 有答案 {n['ans']} 題：回答 {n['answered']}，第一個引用正確 {n['first']}，任一引用正確 {n['any']}；"
              f"引用段落中正確的 {n['right']}/{n['cited']}")
        print(f"       沒答案 {n['none']} 題：正確拒答 {n['refused']}；每題 {sorted(secs)[len(secs) // 2]:.1f} 秒（中位數）")
        if split == "dev" or "--all" in sys.argv:
            print("\n".join("       - " + m for m in misses))


if __name__ == "__main__":
    main()
