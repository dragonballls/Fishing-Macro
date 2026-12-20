"""Tests for evidence thresholds and conservative calibration output."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from bloxfish.autocalibrate import (
    AutoCalibrationSession,
    auto_calibration_stage,
    minimize_for_observation,
    restore_after_observation,
    updates_from_ai_regions,
    ai_region_update_keys,
    merge_ai_region_updates,
    first_reviewable_region_key,
)
from bloxfish.capture import Rect
from bloxfish.config import Config
from bloxfish.vision import BarGeometry, BiteMarker


class AutoCalibrationWindowLifecycleTests(unittest.TestCase):
    def test_observation_minimizes_to_taskbar_instead_of_hiding_root(self):
        app = Mock()
        editor = Mock()
        app.title.return_value = "Blox Fruits Auto-Fisher"

        original = minimize_for_observation(app, editor)

        self.assertEqual(original, "Blox Fruits Auto-Fisher")
        app.title.assert_any_call("Fishing Macro - Auto-calibration running")
        app.iconify.assert_called_once_with()
        app.withdraw.assert_not_called()
        editor.withdraw.assert_called_once_with()

    def test_observation_restores_both_windows_and_original_title(self):
        app = Mock()
        editor = Mock()

        restore_after_observation(app, editor, "Blox Fruits Auto-Fisher")

        app.title.assert_called_once_with("Blox Fruits Auto-Fisher")
        app.deiconify.assert_called_once_with()
        editor.deiconify.assert_called_once_with()
        app.lift.assert_called_once_with()
        editor.lift.assert_called_once_with()


class AutoCalibrationGuidanceTests(unittest.TestCase):
    def test_guided_stages_cover_fishing_fisherman_and_craft_windows(self):
        self.assertEqual(auto_calibration_stage(0)[0], "FISHING")
        self.assertEqual(auto_calibration_stage(29.9)[0], "FISHING")
        self.assertEqual(auto_calibration_stage(30)[0], "FISHERMAN")
        self.assertEqual(auto_calibration_stage(44.9)[0], "FISHERMAN")
        self.assertEqual(auto_calibration_stage(45)[0], "CRAFT")
        self.assertEqual(auto_calibration_stage(59.9)[0], "CRAFT")
        self.assertEqual(auto_calibration_stage(60)[0], "WRAPPING UP")

    def test_invalid_elapsed_time_defaults_to_fishing_instructions(self):
        self.assertEqual(auto_calibration_stage("not-a-time")[0], "FISHING")


class AIAutoCalibrationProposalTests(unittest.TestCase):
    @staticmethod
    def proposal(key, stage, bounds, confidence=0.92):
        return SimpleNamespace(
            key=key, stage=stage, bounds=bounds, confidence=confidence,
            evidence="test evidence from the expected visible control")

    def test_ai_regions_map_to_five_reviewable_search_regions(self):
        proposals = [
            self.proposal("reel_bar", "FISHING", (.12, .42, .88, .56)),
            self.proposal("bite_marker", "FISHING", (.48, .35, .52, .41)),
            self.proposal("cast_meter", "FISHING", (.49, .25, .51, .42)),
            self.proposal("fisherman_menu", "FISHERMAN", (.66, .40, .84, .72)),
            self.proposal("craft_button", "CRAFT", (.41, .68, .60, .73)),
        ]
        updates = updates_from_ai_regions(proposals, 960, 540)

        self.assertIn("detection.bar_search_left", updates)
        self.assertIn("detection.bite_left", updates)
        self.assertIn("detection.meter_left", updates)
        self.assertIn("shop.menu_left", updates)
        self.assertIn("shop.craft_btn_left", updates)
        self.assertIn("shop.craft_button", updates)
        self.assertNotIn("shop.craft_plus", updates)
        self.assertNotIn("shop.craft_close", updates)
        self.assertEqual(
            set(ai_region_update_keys(updates)),
            {"bar_search", "bite", "meter", "menu", "craft_btn"},
        )
        self.assertAlmostEqual(
            updates["detection.bite_right"] - updates["detection.bite_left"], .44,
            delta=.001)
        self.assertGreaterEqual(
            updates["detection.meter_right"] - updates["detection.meter_left"], .56)
        self.assertAlmostEqual(
            updates["detection.meter_bottom"] - updates["detection.meter_top"], .50,
            delta=.001)
        self.assertAlmostEqual(updates["shop.craft_button"][0], .505, places=3)
        self.assertAlmostEqual(updates["shop.craft_button"][1], .705, places=3)

    def test_one_clear_high_confidence_image_can_create_a_reviewable_region(self):
        proposal = self.proposal("fisherman_menu", "FISHERMAN", (.65, .40, .84, .72))
        updates = updates_from_ai_regions([proposal], 1920, 1080)
        self.assertIn("shop.menu_left", updates)
        self.assertGreater(updates["shop.menu_right"], updates["shop.menu_left"])

    def test_wrong_stage_low_confidence_and_malformed_boxes_are_rejected(self):
        proposals = [
            self.proposal("reel_bar", "CRAFT", (.12, .42, .88, .56)),
            self.proposal("craft_button", "FISHERMAN", (.41, .68, .60, .73)),
            self.proposal("bite_marker", "FISHING", (.48, .35, .52, .41), .20),
            self.proposal("cast_meter", "FISHING", (.9, .1, .1, .2)),
        ]
        self.assertEqual(updates_from_ai_regions(proposals, 960, 540), {})

    def test_ai_boxes_are_clamped_and_small_search_regions_expanded(self):
        proposals = [
            self.proposal("craft_button", "CRAFT", (.89, .94, .99, .99)),
        ]
        updates = updates_from_ai_regions(proposals, 960, 540)
        self.assertIn("shop.craft_btn_left", updates)
        self.assertGreaterEqual(updates["shop.craft_btn_left"], 0.0)
        self.assertLessEqual(updates["shop.craft_btn_right"], 1.0)
        self.assertLessEqual(updates["shop.craft_btn_bottom"], 1.0)

    def test_opencv_proposals_override_ai_for_the_same_control(self):
        ai_updates = {
            "detection.bar_search_left": .12,
            "detection.bar_search_top": .20,
            "detection.bar_search_right": .88,
            "detection.bar_search_bottom": .50,
            "shop.menu_left": .60,
            "shop.menu_top": .30,
            "shop.menu_right": .90,
            "shop.menu_bottom": .80,
        }
        cv_updates = {
            "detection.bar_search_left": .25,
            "detection.bar_search_top": .45,
            "detection.bar_search_right": .75,
            "detection.bar_search_bottom": .70,
        }
        merged = merge_ai_region_updates(ai_updates, cv_updates)
        self.assertFalse(any(path.startswith("detection.bar_search_")
                             for path in merged))
        self.assertIn("shop.menu_left", merged)
        self.assertEqual(first_reviewable_region_key(merged), "menu")

    def test_review_selection_priority_prefers_primary_regions(self):
        self.assertEqual(first_reviewable_region_key({
            "shop.craft_button": (.5, .7),
            "shop.menu_left": .6,
            "detection.meter_left": .2,
        }), "meter")
        self.assertEqual(first_reviewable_region_key({
            "detection.zone_track_left": .4,
            "shop.craft_button": (.5, .7),
        }), "zone_track")
        self.assertIsNone(first_reviewable_region_key({}))

    def test_invalid_window_dimensions_return_no_ai_proposals(self):
        proposal = self.proposal("reel_bar", "FISHING", (.12, .42, .88, .56))
        self.assertEqual(updates_from_ai_regions([proposal], 100, 80), {})


class AutoCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.session = AutoCalibrationSession(self.cfg, "new")
        self.frame = np.zeros((600, 1000, 3), dtype=np.uint8)

    @staticmethod
    def fake_geometry():
        strip = Rect(250, 350, 500, 55)
        return BarGeometry(
            x0=250, x1=750, y0=350, y1=405, strip=strip, zone_w=160,
            prog=Rect(250, 410, 500, 6),
        )

    def test_resolution_change_discards_old_coordinate_evidence(self):
        new_frame = np.zeros((900, 1600, 3), dtype=np.uint8)
        with patch("bloxfish.autocalibrate.find_bar",
                   return_value=self.fake_geometry()):
            self.session.observe(self.frame)
            self.session.observe(self.frame)
            self.session.observe(new_frame)
            report = self.session.finish()
            self.assertNotIn("detection.bar_search_left", report.updates)
            self.session.observe(new_frame)
            self.session.observe(new_frame)
        report = self.session.finish()
        self.assertIn("detection.bar_search_left", report.updates)
        self.assertEqual(report.frames, 5)

    def test_bar_requires_three_confirmed_frames_and_tight_track_five(self):
        with patch("bloxfish.autocalibrate.find_bar",
                   return_value=self.fake_geometry()):
            for _ in range(2):
                self.session.observe(self.frame)
            self.assertNotIn("detection.bar_search_left",
                             self.session.finish().updates)
            self.session.observe(self.frame)
            report = self.session.finish()
            self.assertIn("detection.bar_search_left", report.updates)
            self.assertNotIn("detection.zone_track_on", report.updates)
            self.session.observe(self.frame)
            self.session.observe(self.frame)
            report = self.session.finish()
            self.assertTrue(report.updates["detection.zone_track_on"])
            self.assertIn("detection.zone_track_left", report.updates)
            self.assertEqual(report.counts["reel bar"], 5)

    def test_bite_region_requires_three_detections(self):
        marker = BiteMarker(x=450, y=180, w=30, h=60, area=500)
        with patch("bloxfish.autocalibrate.find_bar", return_value=None), \
             patch("bloxfish.autocalibrate.find_bite_marker", return_value=marker):
            for _ in range(2):
                self.session.observe(self.frame)
            self.assertNotIn("detection.bite_left",
                             self.session.finish().updates)
            self.session.observe(self.frame)
        report = self.session.finish()
        self.assertIn("detection.bite_left", report.updates)
        self.assertGreaterEqual(
            report.updates["detection.bite_right"]
            - report.updates["detection.bite_left"], .44)

    def test_no_detection_preserves_every_existing_setting(self):
        with patch("bloxfish.autocalibrate.find_bar", return_value=None), \
             patch("bloxfish.autocalibrate.find_bite_marker", return_value=None), \
             patch("bloxfish.autocalibrate.menu_rows_for_layout", return_value=[]):
            for _ in range(8):
                self.session.observe(self.frame)
        report = self.session.finish()
        self.assertEqual(report.updates, {})
        self.assertEqual(report.counts, {})

    def test_meter_detection_produces_a_broad_search_band(self):
        frame = self.frame.copy()
        frame[200:300, 498:504] = (0, 255, 0)
        with patch("bloxfish.autocalibrate.find_bar", return_value=None), \
             patch("bloxfish.autocalibrate.find_bite_marker", return_value=None), \
             patch("bloxfish.autocalibrate.menu_rows_for_layout", return_value=[]):
            for _ in range(3):
                self.session.observe(frame)
        report = self.session.finish()
        self.assertIn("detection.meter_left", report.updates)
        self.assertGreaterEqual(report.updates["detection.meter_right"]
                                - report.updates["detection.meter_left"], .56)
        self.assertGreaterEqual(report.updates["detection.meter_bottom"]
                                - report.updates["detection.meter_top"], .50)

    def test_menu_envelope_requires_two_coherent_observations(self):
        rows = [(750, 300), (750, 380), (750, 460), (750, 540)]
        with patch("bloxfish.autocalibrate.find_bar", return_value=None), \
             patch("bloxfish.autocalibrate.find_bite_marker", return_value=None), \
             patch("bloxfish.autocalibrate.menu_rows_for_layout", return_value=rows):
            self.session.observe(self.frame)
            self.assertNotIn("shop.menu_left", self.session.finish().updates)
            self.session.observe(self.frame)
        report = self.session.finish()
        self.assertIn("shop.menu_left", report.updates)
        self.assertGreater(report.updates["shop.menu_right"],
                           report.updates["shop.menu_left"])

    def test_craft_button_search_and_click_point_require_two_observations(self):
        frame = self.frame.copy()
        frame[430:470, 390:620] = (0, 200, 255)
        with patch("bloxfish.autocalibrate.find_bar", return_value=None), \
             patch("bloxfish.autocalibrate.find_bite_marker", return_value=None), \
             patch("bloxfish.autocalibrate.menu_rows_for_layout", return_value=[]):
            self.session.observe(frame)
            self.assertNotIn("shop.craft_button", self.session.finish().updates)
            self.session.observe(frame)
        report = self.session.finish()
        self.assertIn("shop.craft_button", report.updates)
        x, y = report.updates["shop.craft_button"]
        self.assertAlmostEqual(x, .505, delta=.02)
        self.assertAlmostEqual(y, .75, delta=.03)


if __name__ == "__main__":
    unittest.main()
