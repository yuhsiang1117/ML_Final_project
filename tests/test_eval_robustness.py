"""experiments/eval_robustness.py 的測試（不需要 GPU 與模型權重）。

  docker compose -f docker/compose.yaml run --rm api python -m unittest tests.test_eval_robustness -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import eval_robustness as er  # noqa: E402
from app.pipeline.analysis import stage_visibility  # noqa: E402
from app.pipeline.config import load_config  # noqa: E402

CONFIG = load_config()
STAGES = [s for s in CONFIG["stages"] if s["min"] <= er.MAX_AGE]


class VisibilityTests(unittest.TestCase):
    def test_default_cuts_match_the_app(self):
        """實驗腳本複製了一份明顯程度的規則，app 改門檻時這個測試會失敗。"""
        rng = np.random.default_rng(0)
        for _ in range(300):
            n = rng.integers(1, 5)
            colors = [{"lab": [rng.uniform(20, 95), *rng.uniform(-60, 60, 2) * rng.uniform(0, 1)], "ratio": r}
                      for r in rng.dirichlet(np.ones(n))]
            cr = rng.uniform(1, 6)
            for s in CONFIG["stages"]:
                self.assertEqual(er.visibility(s, colors, cr, CONFIG["babyview"]),
                                 stage_visibility(s, colors, cr, CONFIG["babyview"]))


class LightTests(unittest.TestCase):
    def test_warmer_light_is_more_yellow(self):
        np.testing.assert_allclose(er.light_gains(6500), 1, atol=1e-6)
        last = 1.0
        for k in (5000, 4000, 3000):
            r, g, b = er.light_gains(k)
            self.assertEqual(r, 1)
            self.assertTrue(r > g > b > 0)
            self.assertLess(b, last)
            last = b


class LightingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scene = next(s for s in er.synthetic_scenes() if s["room"] == "米色房間" and s["name"] == "米色")
        cls.rows = {(r["light"], r["method"]): r for r in er.lighting_rows(scene, STAGES, CONFIG)}

    def test_neutral_light_without_correction_is_the_reference(self):
        r = self.rows["中性光", "none"]
        self.assertEqual((r["delta_e"], r["up"], r["down"], r["reminder_changed"]), (0, 0, 0, 0))

    def test_gray_card_undoes_the_cast(self):
        for light in ("5000 K", "4000 K", "3000 K"):
            self.assertGreater(self.rows[light, "none"]["delta_e"], 5, light)
            self.assertLess(self.rows[light, "gray_card"]["delta_e"], 1.5, light)

    def test_gray_world_washes_out_a_beige_room_even_in_neutral_light(self):
        r = self.rows["中性光", "gray_world"]
        self.assertLess(r["chroma"], r["chroma_ref"] / 2)


if __name__ == "__main__":
    unittest.main()
