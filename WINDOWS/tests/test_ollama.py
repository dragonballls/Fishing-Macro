"""Tests for safe local Ollama discovery and screenshot guidance."""
from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import bloxfish.ollama as ollama
from bloxfish.ollama import (
    OllamaError,
    OllamaStatus,
    connect_local_ollama,
    inspect_game_screenshot,
    inspect_game_screenshots,
)


class OllamaModelDiscoveryTests(unittest.TestCase):
    def test_lists_installed_models_and_prefers_qwen_vision(self):
        payload = {
            "models": [
                {"name": "qwen3:8b"},
                {"name": "qwen2.5vl:3b"},
                {"name": "qwen3:4b"},
            ]
        }
        names = ollama._model_names(payload)
        status = OllamaStatus(
            available=True,
            models=names,
            vision_model=ollama._select_vision_model(names),
            text_models=tuple(name for name in names
                              if name != ollama._select_vision_model(names)),
        )
        self.assertEqual(status.vision_model, "qwen2.5vl:3b")
        self.assertEqual(set(status.text_models), {"qwen3:4b", "qwen3:8b"})
        self.assertIn("qwen3:4b", status.display_text)
        self.assertIn("qwen3:8b", status.display_text)

    def test_accepts_model_field_alias_and_ignores_malformed_entries(self):
        self.assertEqual(
            ollama._model_names({
                "models": [{"model": "qwen2.5vl:3b"}, None, {"name": ""}]
            }),
            ("qwen2.5vl:3b",),
        )

    def test_text_only_models_are_not_selected_for_screenshot_analysis(self):
        names = ("qwen3:4b", "qwen3:8b")
        self.assertIsNone(ollama._select_vision_model(names))

    def test_invalid_model_list_is_rejected(self):
        with self.assertRaises(OllamaError):
            ollama._model_names({"models": "not-a-list"})

    def test_probe_lists_models_using_the_documented_loopback_tags_endpoint(self):
        payload = {"models": [{"name": "qwen2.5vl:3b"}]}
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            payload
        ).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=response) as opened:
            status = ollama._probe()
        request = opened.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/tags")
        self.assertEqual(request.get_method(), "GET")
        self.assertTrue(status.available)
        self.assertEqual(status.vision_model, "qwen2.5vl:3b")

    def test_unavailable_service_without_executable_falls_back_cleanly(self):
        with patch.object(ollama, "_probe",
                          side_effect=OllamaError("service not running")), \
             patch.object(ollama, "_find_ollama_executable", return_value=None):
            status = connect_local_ollama()
        self.assertFalse(status.available)
        self.assertIn("no model was downloaded", status.message.casefold())

    def test_existing_install_is_started_without_opening_a_console(self):
        connected = OllamaStatus(
            available=True,
            models=("qwen2.5vl:3b", "qwen3:4b"),
            vision_model="qwen2.5vl:3b",
            text_models=("qwen3:4b",),
        )
        with patch.object(ollama, "_probe",
                          side_effect=[OllamaError("not running"), connected]), \
             patch.object(ollama, "_find_ollama_executable",
                          return_value="C:/Ollama/ollama.exe"), \
             patch.object(ollama.subprocess, "Popen") as popen:
            status = connect_local_ollama(startup_timeout=0.5)
        popen.assert_called_once()
        self.assertEqual(popen.call_args.args[0],
                         ["C:/Ollama/ollama.exe", "serve"])
        self.assertTrue(status.available)
        self.assertTrue(status.started_server)


class OllamaVisionInspectionTests(unittest.TestCase):
    def make_response(self, content: str):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            "message": {"content": content}
        }).encode("utf-8")
        return response

    def make_samples(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        return [
            ("FISHING", frame.copy()),
            ("FISHERMAN", frame.copy()),
            ("CRAFT", frame.copy()),
        ]

    def test_stage_specific_requests_use_bundled_references_separately_from_live_frames(self):
        fishing = {
            "screen_states": [{"frame_index": 0, "state": "reel_minigame"}],
            "visible_controls": ["reel bar", "bite marker"],
            "regions": [
                {
                    "frame_index": 0, "key": "reel_bar",
                    "bounds": [0.12, 0.42, 0.88, 0.56],
                    "confidence": 0.94,
                    "evidence": "full horizontal reel rail with progress strip below",
                },
                {
                    "frame_index": 0, "key": "bite marker",
                    "bbox_2d": [480, 160, 520, 210],
                },
                {
                    "frame_index": 0, "key": "cast_meter",
                    "pixel_bounds": [470, 100, 500, 400],
                },
            ],
            "summary": "Fishing targets are visible.",
        }
        fisherman = {
            "screen_states": [{"frame_index": 0, "state": "npc_menu"}],
            "visible_controls": ["Fisherman menu"],
            "regions": [{
                "frame_index": 0, "key": "fisherman_menu",
                "bounds": [0.66, 0.40, 0.84, 0.72],
                "confidence": 0.92,
            }],
            "summary": "The Fisherman choice rows are visible.",
        }
        craft = {
            "screen_states": [{"frame_index": 0, "state": "craft_window"}],
            "visible_controls": ["Craft button"],
            "regions": [{
                "frame_index": 0, "key": "craft_button",
                "pixel_bounds": [393, 367, 576, 394],
                "confidence": 0.96,
            }],
            "summary": "The yellow Craft action is visible.",
        }
        responses = [
            self.make_response(json.dumps(fishing)),
            self.make_response(json.dumps(fisherman)),
            self.make_response(json.dumps(craft)),
        ]
        with patch("urllib.request.urlopen", side_effect=responses) as opened:
            report = inspect_game_screenshots(
                self.make_samples(), "qwen2.5vl:3b", timeout=42.0, layout="new")

        self.assertEqual(opened.call_count, 3)
        request_bodies = [
            json.loads(call.args[0].data.decode("utf-8"))
            for call in opened.call_args_list
        ]
        self.assertEqual(
            [len(body["messages"][0]["images"]) for body in request_bodies],
            [3, 1, 1],
        )
        self.assertEqual(
            [len(body["messages"][1]["images"]) for body in request_bodies],
            [1, 1, 1],
        )
        for stage, body in zip(("FISHING", "FISHERMAN", "CRAFT"), request_bodies):
            reference_message, live_message = body["messages"]
            self.assertIn("appearance-only", reference_message["content"])
            self.assertIn(f"same stage: {stage}.", live_message["content"])
            self.assertIn("LIVE screenshots in the CURRENT user message only",
                          live_message["content"])
            self.assertIn("zero-based index among the LIVE screenshots",
                          live_message["content"])
        self.assertEqual([body["keep_alive"] for body in request_bodies],
                         ["5m", "5m", 0])
        self.assertEqual(request_bodies[-1]["format"], "json")
        self.assertEqual(request_bodies[-1]["options"]["num_ctx"], 4096)
        self.assertEqual(request_bodies[-1]["options"]["temperature"], 0.0)
        self.assertTrue(all(call.kwargs["timeout"] == 42.0
                            for call in opened.call_args_list))

        self.assertEqual(report.screen_state, "reel_minigame")
        self.assertEqual(report.frame_states, (
            (0, "reel_minigame"), (1, "npc_menu"), (2, "craft_window")))
        self.assertEqual(
            {region.key for region in report.regions},
            {"reel_bar", "bite_marker", "cast_meter", "fisherman_menu", "craft_button"},
        )
        self.assertTrue(all(0 <= value <= 1
                            for region in report.regions
                            for value in region.bounds))
        self.assertIn("reel bar", report.visible_controls)
        self.assertIn("Craft button", report.visible_controls)
        self.assertIn("3 screenshot(s)", report.diagnostics)
        self.assertIn("3 appearance reference(s)", report.diagnostics)
        self.assertEqual(report.request_count, 3)

    def test_reference_loader_selects_layout_and_skips_missing_images(self):
        sample = np.zeros((120, 240, 3), dtype=np.uint8)
        with patch("cv2.imread", return_value=sample) as read:
            fishing_refs = ollama._load_reference_images("FISHING", "new")
        self.assertEqual(
            tuple(item["key"] for item in fishing_refs),
            ("reel_bar", "bite_marker", "cast_meter"),
        )
        self.assertTrue(all(item["image"] for item in fishing_refs))
        self.assertTrue(all(max(item["size"]) <= 448 for item in fishing_refs))

        with patch("cv2.imread", return_value=sample) as read:
            legacy_refs = ollama._load_reference_images("FISHERMAN", "legacy")
        self.assertEqual(len(legacy_refs), 1)
        self.assertEqual(legacy_refs[0]["filename"], "legacy/menu.png")
        self.assertIn("legacy/menu.png", read.call_args.args[0].replace("\\\\", "/"))

        with patch("cv2.imread", return_value=None):
            self.assertEqual(ollama._load_reference_images("FISHING"), ())

    

    def test_missing_index_confidence_and_evidence_do_not_silently_drop_good_boxes(self):
        result = [{
            "label": "reel bar",
            "bbox_2d": [100, 100, 700, 200],
        }]
        with patch("urllib.request.urlopen",
                   return_value=self.make_response(json.dumps(result))):
            report = inspect_game_screenshots(
                [("FISHING", self.make_samples()[0][1])], "qwen2.5vl:3b")
        self.assertEqual(len(report.regions), 1)
        self.assertEqual(report.regions[0].key, "reel_bar")
        self.assertAlmostEqual(report.regions[0].bounds[0], 100 / 768, places=3)
        self.assertAlmostEqual(report.regions[0].bounds[2], 700 / 768, places=3)
        self.assertGreaterEqual(report.regions[0].confidence, .40)

    def test_ignores_unhashable_model_keys_and_states(self):
        result = {
            "screen_states": [
                {"frame_index": 0, "state": ["not", "a", "state"]},
            ],
            "visible_controls": [],
            "regions": [
                {
                    "frame_index": 0,
                    "key": ["not", "a", "key"],
                    "bounds": [0.1, 0.4, 0.9, 0.55],
                    "confidence": 0.99,
                    "evidence": "untrusted model key",
                },
            ],
            "summary": "Malformed values should be ignored.",
            "next_instruction": "Review the screenshot.",
        }
        with patch("urllib.request.urlopen",
                   return_value=self.make_response(json.dumps(result))):
            report = inspect_game_screenshots(
                [("FISHING", self.make_samples()[0][1])], "qwen2.5vl:3b")
        self.assertEqual(report.screen_state, "unknown")
        self.assertEqual(report.frame_states, ())
        self.assertEqual(report.regions, ())

    def test_rejects_invalid_confidence_coordinates_indices_and_evidence(self):
        result = {
            "screen_states": [{"frame_index": 0, "state": "normal_gameplay"}],
            "visible_controls": [],
            "regions": [
                {
                    "frame_index": 0, "key": "reel_bar",
                    "bounds": [0.1, 0.4, 0.9, 0.55],
                    "confidence": 0.99,
                    "evidence": "full reel bar",
                },
                {
                    "frame_index": 0, "key": "reel_bar",
                    "bounds": [0.1, 0.4, 0.9, 0.55],
                    "confidence": 0.30,
                    "evidence": "low confidence candidate",
                },
                {
                    "frame_index": 0, "key": "reel_bar",
                    "bounds": [0.9, 0.4, 0.1, 0.55],
                    "confidence": 0.99,
                    "evidence": "reversed bounds",
                },
                {
                    "frame_index": 4, "key": "reel_bar",
                    "bounds": [0.1, 0.4, 0.9, 0.55],
                    "confidence": 0.99,
                    "evidence": "frame index out of range",
                },
                {
                    "frame_index": 0, "key": "unknown_control",
                    "bounds": [0.1, 0.4, 0.9, 0.55],
                    "confidence": 0.99,
                    "evidence": "unknown target key",
                },
                {
                    "frame_index": 0, "key": "reel_bar",
                    "bounds": [0.1, 0.4, 0.9, 0.55],
                    "confidence": 0.99,
                    "evidence": " ",
                },
            ],
            "summary": "Some candidates are invalid.",
            "next_instruction": "Show the correct UI.",
        }
        with patch("urllib.request.urlopen",
                   return_value=self.make_response(json.dumps(result))):
            report = inspect_game_screenshots(
                [("FISHING", self.make_samples()[0][1])], "qwen2.5vl:3b")
        self.assertEqual(len(report.regions), 1)
        self.assertEqual(report.regions[0].key, "reel_bar")

    def test_model_text_and_unknown_states_are_sanitized(self):
        result = {
            "screen_states": [{"frame_index": 0, "state": "hallucinated_state"}],
            "visible_controls": ["not a control", "Craft button"],
            "regions": [],
            "summary": "S" * 400,
            "next_instruction": "N" * 400,
        }
        with patch("urllib.request.urlopen",
                   return_value=self.make_response(json.dumps(result))):
            report = inspect_game_screenshots(
                [("CRAFT", self.make_samples()[2][1])], "qwen2.5vl:3b")
        self.assertEqual(report.screen_state, "unknown")
        self.assertEqual(report.visible_controls, ("Craft button",))
        self.assertLessEqual(len(report.summary), 220)
        self.assertEqual(len(report.next_instruction), 260)

    def test_malformed_model_output_fails_without_exposing_a_raw_action(self):
        with patch("urllib.request.urlopen",
                   return_value=self.make_response("not json")):
            with self.assertRaisesRegex(OllamaError, "valid JSON"):
                inspect_game_screenshots(
                    [("FISHING", self.make_samples()[0][1])], "qwen2.5vl:3b")

    def test_invalid_frame_is_rejected_before_request(self):
        with patch("urllib.request.urlopen") as opened:
            with self.assertRaises(OllamaError):
                inspect_game_screenshot(None, "qwen2.5vl:3b")
        opened.assert_not_called()

    def test_bad_sample_count_and_stage_are_rejected_before_request(self):
        frame = self.make_samples()[0][1]
        with patch("urllib.request.urlopen") as opened:
            with self.assertRaisesRegex(OllamaError, "between one and twelve"):
                inspect_game_screenshots([], "qwen2.5vl:3b")
            with self.assertRaisesRegex(OllamaError, "unknown stage"):
                inspect_game_screenshots([("OTHER", frame)], "qwen2.5vl:3b")
        opened.assert_not_called()


if __name__ == "__main__":
    unittest.main()
