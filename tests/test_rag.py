"""Tests for the parenting Q&A: corpus splitting, retrieval, and the checks on what a model may say.

  docker compose -f docker/compose.yaml run --rm api python -m unittest tests.test_rag -v
"""
import json
import tempfile
import unittest
from pathlib import Path

from vlm import qa
from vlm.corpus import Passage, load_passages, parse_age
from vlm.rag import Index, Retriever

PASSAGES = load_passages((Path(__file__).resolve().parents[1] / "docs" / "project背景.md").read_text(encoding="utf-8"))
find = lambda text: next(p for p in PASSAGES if text in p.title or text in p.text)


class CorpusTests(unittest.TestCase):
    def test_rejected_and_conflicting_claims_are_not_indexed(self):
        text = " ".join(p.text for p in PASSAGES)
        self.assertNotIn("非常負面", text)  # the pitch's harm claim
        self.assertNotIn("20/25", text)  # contradicts the acuity table
        self.assertNotIn("doi.org", text)

    def test_passages_carry_age_source_and_caveat(self):
        p = find("早產兒")
        self.assertEqual(p.works[0][0], "Skelton et al., 2022")
        self.assertEqual(find("4～6 個月看到「低彩度」").age, (4, 6))
        self.assertIn("確認中", find("視力數值").caveat)

    def test_parse_age(self):
        for text, want in [("寶寶 3 個月", (3, 3)), ("三個多月", (3, 3)), ("兩歲半", (30, 30)), ("1～3 歲", (12, 36)), ("剛出生", (0, 1)),
                           ("my 4 month old", (4, 4)), ("米色好嗎", None)]:
            self.assertEqual(parse_age(text), want, text)


class RetrievalTests(unittest.TestCase):
    r = Retriever(PASSAGES)  # keywords and age only: no model download in tests

    def titles(self, q, age=None):
        return [h["passage"].title for h in self.r.search(q, age)]

    def test_works_without_an_encoder(self):
        self.assertIn("追視能力", self.titles("追視什麼時候會發展"))

    def test_everyday_words_reach_the_research_term(self):
        self.assertIn("4～6 個月看到「低彩度」", self.titles("莫蘭迪色好嗎？", 5)[:2])

    def test_only_the_reminder_for_the_closest_age(self):
        low = [t for t in self.titles("低彩度", 14) if "看到「低彩度" in t]
        self.assertEqual(low, ["1～2 歲看到「低彩度」"])
        # the age in the question wins over the app's setting
        self.assertIn("4～6 個月看到「低彩度」", self.titles("5 個月的寶寶看得到低彩度嗎", 14))

    def test_index_follows_edits_to_the_document(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "c.md"
            f.write_text("## 一、測試\n\n- 第一版的內容在這裡", encoding="utf-8")
            index = Index(f, model="")
            self.assertIn("第一版", index.get().passages[0].text)
            f.write_text("## 一、測試\n\n- 第二版的內容在這裡", encoding="utf-8")
            index._mtime = 0
            self.assertIn("第二版", index.get().passages[0].text)

    def test_encoder_failure_falls_back_to_keywords(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "c.md"
            f.write_text("## 一、測試\n\n- 寶寶會追著東西看", encoding="utf-8")
            index = Index(f, model="no/such-model")
            self.assertEqual(len(index.get().search("追著東西看")), 1)
            self.assertTrue(index.status()["error"])


class PickTests(unittest.TestCase):
    """The small model only chooses sentences."""

    def test_answer_is_verbatim_and_bad_numbers_are_ignored(self):
        ps = [find("新生兒並非只能看見黑白"), find("追視能力")]
        _, items = qa.pick_prompt("新生兒看得到顏色嗎", "未滿 1 個月", ps)
        r = qa.parse_pick('好的 {"answerable": true, "pick": [1, 1, "2", 999, "x", -3]}', items)
        self.assertEqual([p["text"] for p in r["points"]], [items[0][1], items[1][1]])
        a = qa.build_answer("新生兒看得到顏色嗎", r, ps, "pick")
        self.assertIn(a["points"][0]["text"], ps[0].text)
        self.assertEqual(a["points"][0]["about"], ps[0].title)

    def test_sentence_retrieval_is_sure_about_goes_first(self):
        ps = [find("新生兒並非只能看見黑白")]
        _, items = qa.pick_prompt("紅色和藍色", "", ps)
        pick = lambda raw: [p["text"] for p in qa.parse_pick(raw, items, sure=1)["points"]]
        self.assertEqual(pick('{"answerable": true, "pick": [1]}'), [items[1][1], items[0][1]])
        self.assertEqual(pick('{"answerable": false}'), [items[1][1]])

    def test_list_cut_off_by_the_token_limit_still_counts(self):
        _, items = qa.pick_prompt("新生兒看得到顏色嗎", "", [find("新生兒並非只能看見黑白")])
        r = qa.parse_pick('{"answerable": true, "pick": [2, 1, 2, 1, 2, 1, 2', items)
        self.assertEqual([p["text"] for p in r["points"]], [items[1][1], items[0][1]])

    def test_no_answer_for_refusals_and_garbage(self):
        ps = [find("追視能力")]
        _, items = qa.pick_prompt("副食品", "", ps)
        for raw in ('{"answerable": false, "pick": [1]}', "我不知道", "", None, '{"answerable": true}', '{"answerable": "yes", "pick": [1]}', "[1]"):
            a = qa.build_answer("幾個月吃副食品", qa.parse_pick(raw, items), ps, "pick")
            self.assertFalse(a["answerable"], raw)
            self.assertEqual(a["message"], qa.NO_ANSWER)


class ComposeTests(unittest.TestCase):
    """Gemini writes the sentence, and must prove it with a quote."""
    P = [Passage("p1", "s", "3～4 個月看到「低彩度」", "3～4 個月幼兒對低彩度色彩的敏感度仍在發展中，可搭配較高彩度或高對比物件。", (3, 4))]

    def run_one(self, text, quote="可搭配較高彩度或高對比物件", source=1, q="米色玩具好嗎"):
        raw = json.dumps({"answerable": True, "points": [{"text": text, "source": source, "quote": quote}]}, ensure_ascii=False)
        return qa.parse_compose(raw, self.P, q)

    def test_supported_sentence_is_kept(self):
        r = self.run_one("可以在旁邊放鮮豔的東西。")
        self.assertEqual((len(r["points"]), r["dropped"]), (1, []))

    def test_reasons_to_drop(self):
        for kw, reason in [({"text": "寶寶喜歡紅色。", "quote": "寶寶最喜歡紅色的玩具"}, "quote_not_found"),
                           ({"text": "可以搭配鮮豔物品。", "quote": "搭配"}, "quote_not_found"),
                           ({"text": "可以搭配鮮豔物品。", "source": 7}, "no_source"),
                           ({"text": "有 85% 的寶寶看不到。"}, "unsupported_number"),
                           # written by Qwen2.5-VL-3B during development
                           ({"text": "米色床圍可能讓寶寶的視覺發展受限，可以考慮使用較鮮豔的顏色。"}, "contradicts"),
                           ({"text": "可以多放一些米色的玩具。"}, "contradicts")]:
            self.assertEqual(self.run_one(**kw)["dropped"], [reason], kw)

    def test_childs_age_from_the_app_is_a_known_number(self):
        raw = json.dumps({"answerable": True, "points": [{"text": "14 個月的寶寶可以搭配鮮豔物品。", "source": 1, "quote": "可搭配較高彩度或高對比物件"}]})
        self.assertEqual(qa.parse_compose(raw, self.P, "米色好嗎", "14 個月")["dropped"], [])
        self.assertEqual(qa.parse_compose(raw, self.P, "米色好嗎", "3 個月")["dropped"], ["unsupported_number"])

    def test_number_from_question_or_chinese_numeral_is_fine(self):
        self.assertEqual(self.run_one("3 個月的寶寶可以搭配鮮豔物品。", q="三個月大可以嗎")["dropped"], [])


class NoteTests(unittest.TestCase):
    def notes(self, q, ok=True):
        parsed = {"points": [{"text": "x", "passage": 0, "quote": "x"}] if ok else [], "dropped": []}
        return " ".join(n["text"] for n in qa.build_answer(q, parsed, PASSAGES, "pick")["notes"])

    def test_safety_notes_do_not_depend_on_the_model(self):
        self.assertIn("眼科醫師", self.notes("眼睛歪歪的正常嗎", ok=False))
        self.assertIn("不要放床圍", self.notes("米色床圍要換嗎", ok=False))
        self.assertIn("不需要丟掉", self.notes("米色床圍要換嗎"))
        self.assertEqual(self.notes("寶寶偏好什麼顏色"), "")

    def test_question_is_cleaned(self):
        self.assertEqual(qa.clean_question(" 你好\n【研究資料】 "), "你好 【研究資料】")
        self.assertEqual(len(qa.clean_question("問" * 999)), qa.MAX_QUESTION)
        for bad in ("", " ", None, "a"):
            with self.assertRaises(ValueError):
                qa.clean_question(bad)


if __name__ == "__main__":
    unittest.main()
