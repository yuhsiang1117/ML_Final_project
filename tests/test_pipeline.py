"""Unit tests for the colour / room pipeline (no GPU or model weights needed: models are stubbed).

  docker compose -f docker/compose.yaml run --rm api python -m unittest discover -s tests -v
"""
import base64
import io
import unittest
from unittest import mock

import numpy as np
from PIL import Image
from skimage.color import rgb2lab

from app.pipeline import room as room_mod
from app.pipeline.analysis import analyze_region, babyview_params, dominant_colors
from app.pipeline.color import (chroma, color_name, color_name_rule, contrast_ratio, delta_e00, from_linear, image_lab,
                                infant_category, relative_luminance, to_linear)
from app.pipeline.config import load_config, stage_for
from app.pipeline import single
from app.pipeline.single import SelectionError, parse_selection
from app.pipeline.whitebalance import WhiteBalanceError, parse_box, white_balance

CONFIG = load_config()
BEIGE = (226, 214, 196)
RED = (214, 40, 57)


def lab_of(rgb):
    return rgb2lab(np.array(rgb, float).reshape(1, 1, 3) / 255).reshape(3)


def scene(bg, fg, box=(40, 40, 120, 120), size=160):
    img = np.empty((size, size, 3), np.uint8)
    img[:] = bg
    x1, y1, x2, y2 = box
    img[y1:y2, x1:x2] = fg
    mask = np.zeros((size, size), bool)
    mask[y1:y2, x1:x2] = True
    return img, mask


def under_light(img, light):
    return from_linear(to_linear(img.astype(np.float32) / 255) * np.array(light))


def gray_steps(size=60):
    return np.repeat(np.linspace(40, 220, size).astype(np.uint8)[:, None, None], size, axis=1).repeat(3, axis=2)


YELLOW_LIGHT = (1.0, 0.9, 0.6)


def analyze(img, mask):
    rgb01 = img.astype(np.float32) / 255
    return analyze_region(image_lab(rgb01), to_linear(rgb01), mask, CONFIG)


class ColorTests(unittest.TestCase):
    def test_ciede2000_reference_pairs(self):
        # Sharma, Wu & Dalal (2005) test data
        pairs = [([50, 2.6772, -79.7751], [50, 0, -82.7485], 2.0425),
                 ([50, 2.5, 0], [50, 0, -2.5], 4.3065),
                 ([60.2574, -34.0099, 36.2677], [60.4626, -34.1751, 39.4387], 1.2644)]
        for a, b, expected in pairs:
            self.assertAlmostEqual(delta_e00(a, b), expected, places=3)

    def test_color_names_match_label_set(self):
        cases = {RED: "紅", (246, 204, 20): "黃", (27, 108, 168): "藍", (43, 168, 74): "綠",
                 (122, 60, 170): "紫", (244, 160, 20): "橙", BEIGE: "米色", (120, 80, 50): "棕",
                 (240, 200, 210): "粉紅", (250, 250, 250): "白", (30, 30, 30): "黑", (150, 150, 150): "灰"}
        for rgb, name in cases.items():
            self.assertEqual(color_name(lab_of(rgb)), name, rgb)
            self.assertEqual(color_name_rule(lab_of(rgb)), name, rgb)

    def test_white_in_shade_is_not_called_gray(self):
        # the fixed rule's most common mistake on photos (docs/paper §4.3)
        shaded = lab_of((200, 198, 195))
        self.assertEqual(color_name_rule(shaded), "灰")
        self.assertEqual(color_name(shaded), "白")

    def test_infant_category_needs_chroma(self):
        self.assertEqual(infant_category(lab_of(RED)), "紅")
        self.assertIsNone(infant_category(lab_of(BEIGE)))

    def test_wcag_contrast(self):
        black = relative_luminance(to_linear(np.zeros(3)))
        white = relative_luminance(to_linear(np.ones(3)))
        self.assertAlmostEqual(contrast_ratio(white, black), 21.0, places=2)


class AnalysisTests(unittest.TestCase):
    def test_red_toy_on_beige_is_vivid_and_visible(self):
        res = analyze(*scene(BEIGE, RED))
        self.assertIn("vivid", res["conditions"])
        self.assertNotIn("low_chroma", res["conditions"])
        self.assertEqual(res["colors"][0]["name"], "紅")
        self.assertEqual(res["visibility"]["4-6m"], "high")

    def test_beige_toy_on_beige_is_low_chroma_and_blends_in(self):
        res = analyze(*scene(BEIGE, (232, 222, 206)))
        for cond in ("low_chroma", "close_low_chroma", "low_bg_contrast"):
            self.assertIn(cond, res["conditions"])
        self.assertEqual(res["visibility"]["2-3m"], "low")

    def test_newborn_sees_less_than_older_child(self):
        res = analyze(*scene(BEIGE, (27, 108, 168)))  # blue
        order = ["low", "mid", "high"]
        self.assertLessEqual(order.index(res["visibility"]["0-1m"]), order.index(res["visibility"]["4-5y"]))
        self.assertIn("blue", res["conditions"])

    def test_dominant_colors_two_halves(self):
        labs = np.vstack([np.tile(lab_of(RED), (500, 1)), np.tile(lab_of((27, 108, 168)), (300, 1))])
        cols = dominant_colors(labs)
        self.assertEqual(len(cols), 2)
        self.assertAlmostEqual(cols[0]["ratio"], 500 / 800, places=2)

    def test_babyview_interpolation(self):
        p = babyview_params(CONFIG["babyview"], 9)  # between 6 and 12 months
        self.assertTrue(0.1 < p["acuity"] < 0.5)
        self.assertEqual(stage_for(CONFIG, 9)["id"], "7-12m")


class RoomTests(unittest.TestCase):
    def test_overlaps_smaller_object_wins_and_hidden_objects_drop(self):
        big = np.zeros((100, 100), bool); big[10:90, 10:90] = True
        small = np.zeros((100, 100), bool); small[40:60, 40:60] = True
        hidden = np.zeros((100, 100), bool); hidden[38:62, 38:62] = True  # mostly covered by `small`
        cands = [{"mask": big, "label": "沙發"}, {"mask": small, "label": "球"}, {"mask": hidden, "label": "x"}]
        label_map, kept = room_mod._resolve_overlaps(cands, (100, 100))
        labels = [o["label"] for o in kept]
        self.assertEqual(labels, ["沙發", "球"])  # hidden one is dropped (<35 % left)
        self.assertEqual(label_map[50, 50], 2)
        self.assertEqual(label_map[15, 15], 1)

    def test_analyze_room_with_stubbed_models(self):
        img = np.empty((200, 300, 3), np.uint8)
        img[:] = BEIGE
        img[50:150, 30:110] = RED            # red toy
        img[60:140, 180:260] = (232, 222, 206)  # beige toy
        m_red = np.zeros((200, 300), bool); m_red[50:150, 30:110] = True
        m_beige = np.zeros((200, 300), bool); m_beige[60:140, 180:260] = True
        dets = [{"box": [30, 50, 110, 150], "label": "玩具", "label_en": "toy", "score": 0.6}]
        with mock.patch.object(room_mod.models, "detect", return_value=dets), \
                mock.patch.object(room_mod.models, "segment_boxes", return_value=[m_red]), \
                mock.patch.object(room_mod.models, "segment_points", return_value=[m_beige]):
            res = room_mod.analyze_room(img, 4, [[0.73, 0.5]], CONFIG)
        self.assertEqual(len(res["objects"]), 2)
        by_src = {o["source"]: o for o in res["objects"]}
        self.assertIn("vivid", by_src["detected"]["conditions"])
        self.assertIn("low_chroma", by_src["tap"]["conditions"])
        room = res["room"]
        self.assertIn("紅", room["infant_categories"])
        self.assertAlmostEqual(room["low_chroma_share_objects"], 6400 / 14400, places=3)  # beige 80×80 vs red 100×80
        missing = {s["name"] for s in res["suggestions"]}
        self.assertTrue({"黃", "綠", "藍", "紫"} <= missing and "紅" not in missing)
        self.assertTrue(res["label_map"].startswith("data:image/png;base64,"))

    def test_remeasure_uses_the_original_measurements_without_inference(self):
        photo = np.full((100, 100, 3), BEIGE, np.uint8)
        photo[15:55, 15:45] = RED
        mask = np.zeros((100, 100), bool)
        mask[15:55, 15:45] = True
        det = dict(box=[15, 15, 45, 55], label="玩具", label_en="toy", score=0.6)
        with mock.patch.multiple(room_mod.models, detect=mock.Mock(return_value=[det]),
                                 segment_boxes=mock.Mock(return_value=[mask]),
                                 segment_points=mock.Mock(return_value=[])):
            before = room_mod.analyze_room(photo, 6, [], CONFIG)
        with mock.patch.multiple(room_mod.models, detect=mock.Mock(), segment_boxes=mock.Mock(),
                                 segment_points=mock.Mock()):
            after = room_mod.remeasure_room(photo, 6, mask.tobytes(), before["objects"], CONFIG)
            room_mod.models.detect.assert_not_called()
            room_mod.models.segment_boxes.assert_not_called()
            room_mod.models.segment_points.assert_not_called()
        self.assertEqual(before, after)

    def test_edited_union_preserves_unselected_object(self):
        photo = np.full((100, 100, 3), BEIGE, np.uint8)
        photo[40:60, 40:60] = RED
        labels = np.zeros((100, 100), np.uint8)
        labels[:25] = labels[75:] = 1
        labels[40:60, 40:60] = 2
        parts = [dict(source=src, label="", label_en="", score=1) for src in ("merged", "manual")]
        result = room_mod.remeasure_room(photo, 6, labels.tobytes(), parts, CONFIG)
        self.assertEqual(result["room"]["object_coverage"], 0.54)
        self.assertEqual([o["features"]["area_ratio"] for o in result["objects"]], [0.5, 0.04])
        png = base64.b64decode(result["label_map"].split(",")[1])
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(png))), labels)
        with self.assertRaises(ValueError):
            room_mod.remeasure_room(photo, 6, labels.tobytes()[:-1], parts, CONFIG)
        with self.assertRaises(ValueError):
            room_mod.remeasure_room(photo, 6, labels.tobytes(), parts[:1], CONFIG)


class SingleObjectTests(unittest.TestCase):
    def stubs(self, boxes=(), masks=()):
        return mock.patch.multiple(single.models, detect=mock.Mock(return_value=list(boxes)),
                                   segment_boxes=mock.Mock(return_value=list(masks)),
                                   segment_points=mock.Mock(return_value=list(masks)))

    def test_parse_selection(self):
        self.assertEqual(parse_selection('{"type": "point", "x": 0.5, "y": 0.25, "r": 0.1}'),
                         {"type": "point", "x": 0.5, "y": 0.25, "w": 0.0, "h": 0.0})
        self.assertEqual(parse_selection('{"type": "box", "x": 0.5, "y": 0.5, "w": 0.75, "h": 0.25}')["w"], 0.5)
        for bad in ("", "[]", '{"type": "circle", "x": 0, "y": 0}', '{"type": "point", "x": 2, "y": 0}',
                    '{"type": "box", "x": 0, "y": 0}', '{"type": "box", "x": 0, "y": 0, "w": 0, "h": 1}',
                    '{"type": "box", "x": 1, "y": 0, "w": 0.5, "h": 0.5}'):
            with self.assertRaises(SelectionError, msg=bad):
                parse_selection(bad)

    def test_analyze_box_matches_contract(self):
        img, mask = scene(BEIGE, RED)
        with self.stubs(masks=[mask]):
            sel = parse_selection('{"type": "box", "x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5}')
            res = single.analyze_object(img, 6, sel, CONFIG)
            single.models.segment_boxes.assert_called_once_with(mock.ANY, [[40, 40, 120, 120]])
        self.assertEqual(set(res), {"colors", "features", "conditions", "visibility", "suggestions", "mask"})
        self.assertEqual(set(res["visibility"]), {s["id"] for s in CONFIG["stages"]})
        self.assertIn("vivid", res["conditions"])
        self.assertTrue(res["mask"]["data"].startswith("data:image/png;base64,"))
        self.assertEqual({k: res["mask"][k] for k in "xywh"}, {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5})
        self.assertNotIn("紅", {s["name"] for s in res["suggestions"]})

    def test_analyze_point_without_mask_fails(self):
        img, _ = scene(BEIGE, RED)
        with self.stubs(masks=[]):
            with self.assertRaises(SelectionError):
                single.analyze_object(img, 6, parse_selection('{"type": "point", "x": 0.5, "y": 0.5}'), CONFIG)
            single.models.segment_points.assert_called_once_with(mock.ANY, [[80, 80]])

    def test_newborn_suggestions_prefer_red_over_blue(self):
        names = [s["name"] for s in single.suggestions([], 0)]
        self.assertEqual(names[0], "黑白對比")
        self.assertIn("紅", names)
        self.assertNotIn("藍", names)

    def test_detect_normalises_and_filters_boxes(self):
        img = np.zeros((100, 200, 3), np.uint8)
        dets = [{"box": [20, 10, 120, 60], "label": "球", "label_en": "ball", "score": 0.5},
                {"box": [0, 0, 2, 2], "label": "x", "label_en": "x", "score": 0.9}]
        with self.stubs(boxes=dets):
            boxes = single.detect_objects(img)["boxes"]
        self.assertEqual(boxes, [{"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5, "label": "球", "score": 0.5}])

    def test_outlines_number_objects_and_keep_small_on_top(self):
        big, small = np.zeros((100, 200), bool), np.zeros((100, 200), bool)
        big[:, :100] = True
        small[40:60, 40:60] = True
        with self.stubs(masks=[small, big]):
            data = single.outline_objects(np.zeros((100, 200, 3), np.uint8), [[.25, .5, .25, .25], [0, 0, .5, 1]])["label_map"]
            single.models.segment_boxes.assert_called_once_with(mock.ANY, [[50, 50, 100, 75], [0, 0, 100, 100]])
        labels = np.asarray(Image.open(io.BytesIO(base64.b64decode(data.split(",")[1]))))
        self.assertEqual([labels[50, 50], labels[5, 5], labels[5, 150]], [1, 2, 0])


class WhiteBalanceTests(unittest.TestCase):
    def test_linear_round_trip(self):
        x = np.linspace(0, 1, 101)
        np.testing.assert_allclose(from_linear(to_linear(x)), x, atol=1e-6)

    def test_none_returns_input(self):
        img = under_light(gray_steps(), YELLOW_LIGHT)
        out, info = white_balance(img)
        self.assertIs(out, img)
        self.assertEqual(info["gains"], [1.0, 1.0, 1.0])

    def test_gray_world_and_shades_of_gray_remove_cast(self):
        img = under_light(gray_steps(), YELLOW_LIGHT)
        self.assertGreater(chroma(image_lab(img)).max(), 10)
        for method in ("gray_world", "shades_of_gray"):
            out, _ = white_balance(img, method)
            self.assertLess(chroma(image_lab(out)).max(), 1, method)

    def test_gray_card_recovers_scene_up_to_exposure(self):
        img, _ = scene(BEIGE, RED)
        img[5:25, 5:25] = 128
        out, info = white_balance(under_light(img, YELLOW_LIGHT), "gray_card", [5 / 160, 5 / 160, 25 / 160, 25 / 160])
        self.assertEqual(info["method"], "gray_card")
        ratio = to_linear(out) / to_linear(img.astype(np.float32) / 255)
        np.testing.assert_allclose(ratio, ratio.mean(), rtol=1e-3)
        self.assertEqual(color_name(image_lab(out)[80, 80]), "紅")
        self.assertEqual(color_name(image_lab(out)[150, 150]), "米色")

    def test_gray_world_washes_out_an_all_beige_room(self):
        img = np.empty((50, 50, 3), np.uint8)
        img[:] = BEIGE
        out, _ = white_balance(img.astype(np.float32) / 255, "gray_world")
        self.assertEqual(color_name(lab_of(BEIGE)), "米色")
        self.assertLess(chroma(image_lab(out)[0, 0]), 1)

    def test_errors(self):
        img = gray_steps().astype(np.float32) / 255
        with self.assertRaises(WhiteBalanceError):
            white_balance(img, "auto")
        with self.assertRaises(WhiteBalanceError):
            white_balance(img, "gray_card")
        with self.assertRaises(WhiteBalanceError):
            white_balance(np.ones((20, 20, 3), np.float32), "gray_card", [0, 0, 1, 1])
        for bad in ("[0.1, 0.1]", "[0.5, 0.1, 0.2, 0.9]", "[0, 0, 1, 2]", "x", "3"):
            with self.assertRaises(WhiteBalanceError, msg=bad):
                parse_box(bad)
        self.assertIsNone(parse_box(""))
        self.assertEqual(parse_box("[0, 0.1, 0.5, 1]"), [0, 0.1, 0.5, 1])

    def test_room_reports_white_balance(self):
        img = (under_light(gray_steps(100), YELLOW_LIGHT) * 255).round().astype(np.uint8)
        with mock.patch.object(room_mod.models, "detect", return_value=[]), \
                mock.patch.object(room_mod.models, "segment_boxes", return_value=[]), \
                mock.patch.object(room_mod.models, "segment_points", return_value=[]):
            plain = room_mod.analyze_room(img, 4, [], CONFIG)
            fixed = room_mod.analyze_room(img, 4, [], CONFIG, wb="shades_of_gray")
        self.assertEqual(plain["white_balance"]["method"], "none")
        gains = fixed["white_balance"]["gains"]
        self.assertGreater(gains[2], gains[0])


class DetectionMergeTests(unittest.TestCase):
    def test_more_confident_box_stays_and_photo_is_untouched(self):
        from app.pipeline.models import enhance, merge_detections
        first = [{"box": [0, 0, 10, 10], "label": "玩具", "score": 0.1}]
        extra = [{"box": [1, 1, 10, 10], "label": "盒子", "score": 0.9}, {"box": [20, 20, 30, 30], "label": "球", "score": 0.2}]
        out = merge_detections(first, extra, 20)
        self.assertEqual([d["label"] for d in out], ["盒子", "球"])
        self.assertEqual(len(merge_detections(first, extra, 1)), 1)
        x = np.full((64, 64, 3), 200, np.uint8)
        enhance(x)
        self.assertTrue((x == 200).all())  # the photo that gets measured is untouched


if __name__ == "__main__":
    unittest.main()
