"""Tests for observation-record SQLite storage and CIELAB colour-similarity matching.

Pure Python (no GPU or numpy required):
  python3 -m unittest tests.test_records -v
"""
import tempfile
import unittest
from pathlib import Path

from app import storage
from app.pipeline.similarity import color_distance, delta_e00, find_similar_records, summarize_records

RED_COLORS = [
    {"hex": "#D7263D", "name": "紅", "ratio": 0.8, "lab": [48.5, 67.2, 31.8], "chroma_level": "high", "infant_category": "紅"},
    {"hex": "#F4C20D", "name": "黃", "ratio": 0.2, "lab": [81.2, 5.4, 79.1], "chroma_level": "high", "infant_category": "黃"},
]
NEAR_RED_COLORS = [
    {"hex": "#C83B24", "name": "紅", "ratio": 0.9, "lab": [46.0, 59.0, 38.0], "chroma_level": "high", "infant_category": "紅"},
]
BEIGE_COLORS = [
    {"hex": "#DCCDB4", "name": "米色", "ratio": 0.9, "lab": [83.1, 2.4, 14.1], "chroma_level": "low", "infant_category": None},
]


class StorageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "test_records.db"

    def tearDown(self):
        self._tmp.cleanup()

    def test_crud_and_filtering(self):
        rec1 = storage.create_record({
            "name": "紅色木頭積木",
            "category": "建構玩具",
            "age_months": 6,
            "stage_id": "6-12m",
            "stage_label": "6–12 個月",
            "reactions": ["主動伸手", "持續注視"],
            "note": "寶寶看到紅色積木會主動伸手，並持續注視它一段時間。",
            "analysis": {"visibility_level": "high", "chroma_main": 72.0, "colors": RED_COLORS, "conditions": ["vivid"]},
        }, db_path=self.db)
        self.assertEqual(rec1["sentiment"], "positive")
        self.assertEqual(rec1["category"], "建構玩具")

        rec2 = storage.create_record({
            "name": "米色小熊",
            "category": "扮演玩具",
            "age_months": 5,
            "reactions": ["沒有特別注意"],
            "note": "放在床邊看了一眼就轉頭。",
            "analysis": {"visibility_level": "low", "chroma_main": 14.2, "colors": BEIGE_COLORS, "conditions": ["low_chroma"]},
        }, db_path=self.db)
        self.assertEqual(rec2["sentiment"], "negative")

        all_items = storage.list_records(db_path=self.db)
        self.assertEqual(len(all_items), 2)

        by_cat = storage.list_records(category="建構玩具", db_path=self.db)
        self.assertEqual([r["id"] for r in by_cat], [rec1["id"]])

        by_q = storage.list_records(q="積木", db_path=self.db)
        self.assertEqual([r["id"] for r in by_q], [rec1["id"]])

        updated = storage.update_record(rec1["id"], {"category": "感官玩具", "name": "紅色大積木"}, db_path=self.db)
        self.assertEqual(updated["category"], "感官玩具")
        self.assertEqual(updated["name"], "紅色大積木")

        self.assertTrue(storage.delete_record(rec2["id"], db_path=self.db))
        self.assertFalse(storage.delete_record(rec2["id"], db_path=self.db))
        self.assertEqual(len(storage.list_records(db_path=self.db)), 1)

    def test_validation_rejects_empty_record(self):
        with self.assertRaises(storage.RecordValidationError):
            storage.create_record({"category": "繪本"}, db_path=self.db)


class SimilarityAndInsightsTests(unittest.TestCase):
    def test_delta_e00_zero_and_positive(self):
        self.assertAlmostEqual(delta_e00([50, 20, 30], [50, 20, 30]), 0.0, places=6)
        self.assertGreater(delta_e00([48.5, 67.2, 31.8], [83.1, 2.4, 14.1]), 30.0)

    def test_find_similar_ranks_red_above_beige(self):
        records = [
            {
                "id": "r_beige", "created_at": "2026-12-18T10:00:00Z", "name": "米色小熊",
                "category": "扮演玩具", "age_months": 6, "sentiment": "neutral",
                "reactions": ["短暫看一眼"], "note": "不太明顯",
                "analysis": {"chroma_main": 14.2, "colors": BEIGE_COLORS},
            },
            {
                "id": "r_red", "created_at": "2026-12-18T11:00:00Z", "name": "紅色積木",
                "category": "建構玩具", "age_months": 6, "sentiment": "positive",
                "reactions": ["主動伸手", "持續注視"], "note": "會主動伸手",
                "analysis": {"chroma_main": 72.0, "colors": RED_COLORS},
            },
        ]
        matches = find_similar_records(NEAR_RED_COLORS, records, limit=5)
        self.assertEqual([m["id"] for m in matches], ["r_red"])
        self.assertIn("紅", matches[0]["match"]["shared_categories"])
        self.assertGreater(matches[0]["match"]["similarity"], 0.5)

    def test_color_distance_handles_empty(self):
        self.assertIsNone(color_distance([], RED_COLORS))

    def test_summarize_records_stats(self):
        records = [
            {
                "id": "1", "category": "建構玩具", "age_months": 6, "stage_id": "6-12m", "stage_label": "6–12 個月",
                "sentiment": "positive", "reactions": ["主動伸手", "持續注視"],
                "analysis": {"chroma_main": 72.0, "colors": RED_COLORS},
            },
            {
                "id": "2", "category": "扮演玩具", "age_months": 6, "stage_id": "6-12m", "stage_label": "6–12 個月",
                "sentiment": "neutral", "reactions": ["短暫看一眼"],
                "analysis": {"chroma_main": 14.0, "colors": BEIGE_COLORS},
            },
        ]
        summary = summarize_records(records)
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["sentiment_counts"]["positive"], 1)
        self.assertEqual(summary["by_infant_category"][0]["category"], "紅")
        self.assertEqual(summary["by_infant_category"][0]["positive_rate"], 1.0)
        self.assertEqual(len(summary["by_chroma"]), 2)
        self.assertTrue(any("高彩度" in h for h in summary["highlights"]))


if __name__ == "__main__":
    unittest.main()
