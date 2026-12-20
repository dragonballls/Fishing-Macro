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

    def test_image_request_is_loopback_only_and_does_not_return_coordinates(self):
        result = {
            "screen_state": "reel_minigame",
            "visible_controls": ["reel bar", "bite marker", "unexpected item"],
            "summary": "The reel bar and bite marker are visible.",
            "next_instruction": "Continue fishing, then open the Fisherman menu.",
            "ignored_field": "untrusted",
        }
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        with patch("urllib.request.urlopen",
                   return_value=self.make_response(json.dumps(result))) as opened:
            report = inspect_game_screenshot(frame, "qwen2.5vl:3b", timeout=12.0)
        request = opened.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(request.get_method(), "POST")
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(body["model"], "qwen2.5vl:3b")
        self.assertEqual(body["keep_alive"], 0)
        self.assertEqual(body["format"], "json")
        self.assertTrue(body["messages"][0]["images"][0])
        self.assertEqual(report.visible_controls, ("reel bar", "bite marker"))
        self.assertFalse(hasattr(report, "coordinates"))
        self.assertEqual(opened.call_args.kwargs["timeout"], 12.0)

    def test_unrecognized_state_and_model_text_are_sanitized(self):
        result = {
            "screen_state": "hallucinated_state",
            "visible_controls": ["not a control", "Craft button"],
            "summary": "S" * 400,
            "next_instruction": "N" * 400,
        }
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        with patch("urllib.request.urlopen",
                   return_value=self.make_response(json.dumps(result))):
            report = inspect_game_screenshot(frame, "qwen2.5vl:3b")
        self.assertEqual(report.screen_state, "unknown")
        self.assertEqual(report.visible_controls, ("Craft button",))
        self.assertEqual(len(report.summary), 200)
        self.assertEqual(len(report.next_instruction), 240)

    def test_malformed_model_output_fails_without_exposing_a_raw_action(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        with patch("urllib.request.urlopen",
                   return_value=self.make_response("not json")):
            with self.assertRaisesRegex(OllamaError, "valid JSON"):
                inspect_game_screenshot(frame, "qwen2.5vl:3b")

    def test_invalid_frame_is_rejected_before_request(self):
        with patch("urllib.request.urlopen") as opened:
            with self.assertRaises(OllamaError):
                inspect_game_screenshot(None, "qwen2.5vl:3b")
        opened.assert_not_called()


if __name__ == "__main__":
    unittest.main()
