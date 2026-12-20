"""Optional, loopback-only Ollama integration for local calibration guidance.

The deterministic OpenCV detectors remain authoritative for coordinates. The
local vision model only describes the currently visible game screen and gives
the user a next step; its prose is validated and it cannot edit configuration.
No API keys, cloud endpoints, model downloads, or remote hosts are used.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_REQUEST_HEADERS = {"Accept": "application/json"}
_OLLAMA_PROCESS: subprocess.Popen | None = None

_SCREEN_STATES = {
    "normal_gameplay",
    "reel_minigame",
    "bite_marker",
    "charge_meter",
    "catch_popup",
    "learn_popup",
    "npc_menu",
    "craft_window",
    "unknown",
}
_VISIBLE_CONTROLS = (
    "reel bar",
    "bite marker",
    "cast meter",
    "Fisherman menu",
    "Craft button",
)


class OllamaError(RuntimeError):
    """Safe, user-displayable error from the local model service."""


@dataclass(frozen=True)
class OllamaStatus:
    available: bool
    models: tuple[str, ...] = ()
    vision_model: str | None = None
    text_models: tuple[str, ...] = ()
    started_server: bool = False
    message: str = ""

    @property
    def display_text(self) -> str:
        if not self.available:
            return (
                "LOCAL AI · Ollama is not connected at 127.0.0.1:11434. "
                "Press Connect Ollama to retry; an existing local installation "
                "is started automatically when found. Built-in screen calibration "
                "still works without it."
            )
        model_text = ", ".join(self.models) if self.models else "no models found"
        if self.vision_model:
            vision = f"vision model: {self.vision_model}"
        else:
            vision = "no supported vision model found"
        text = f"LOCAL AI · Ollama connected · {vision} · installed: {model_text}"
        if self.started_server:
            text += " · Ollama service started automatically"
        if not self.vision_model:
            text += " · No installed image-capable model was found; Qwen3 text models cannot inspect screenshots"
        return text


@dataclass(frozen=True)
class OllamaVisionReport:
    model: str
    screen_state: str
    visible_controls: tuple[str, ...]
    summary: str
    next_instruction: str


def _normalise_model_name(name: str) -> str:
    return name.casefold().replace("-", "").replace("_", "").strip()


def _select_vision_model(models: tuple[str, ...]) -> str | None:
    """Choose an installed image-capable model, preferring the user's Qwen VL."""
    by_normalised = {_normalise_model_name(name): name for name in models}
    for preferred in ("qwen2.5vl:3b", "qwen2.5vl:7b", "qwen2vl:7b"):
        match = by_normalised.get(_normalise_model_name(preferred))
        if match:
            return match
    prefixes = (
        "qwen2.5vl", "qwen2vl", "llava", "minicpmv",
        "gemma3", "llama3.2vision", "granite3.2vision",
    )
    for model in models:
        normalised = _normalise_model_name(model.split(":", 1)[0])
        if any(normalised.startswith(prefix) for prefix in prefixes):
            return model
    return None


def _model_names(payload: Any) -> tuple[str, ...]:
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        raise OllamaError("Ollama returned an invalid model list.")
    names = []
    for item in payload["models"]:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("model")
        if isinstance(name, str):
            name = name.strip()
            if name and len(name) <= 160 and name not in names:
                names.append(name)
    return tuple(sorted(names, key=str.casefold))


def _probe(timeout: float = 1.5) -> OllamaStatus:
    request = urllib.request.Request(
        DEFAULT_OLLAMA_URL + "/api/tags",
        headers=_REQUEST_HEADERS,
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=max(0.2, float(timeout))) as response:
            payload = json.loads(response.read(2_000_000).decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise OllamaError(f"Ollama returned HTTP {exc.code} while listing models.") from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise OllamaError("Ollama did not respond on 127.0.0.1:11434.") from exc
    models = _model_names(payload)
    vision = _select_vision_model(models)
    text_models = tuple(name for name in models if name != vision)
    return OllamaStatus(
        available=True,
        models=models,
        vision_model=vision,
        text_models=text_models,
        message="Connected to the local Ollama service.",
    )


def _find_ollama_executable() -> str | None:
    """Find an existing Windows install without downloading or installing it."""
    configured = os.environ.get("OLLAMA_EXECUTABLE", "").strip().strip('"')
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())
    discovered = shutil.which("ollama")
    if discovered and Path(discovered).is_file():
        return discovered
    roots = (
        os.environ.get("LOCALAPPDATA", ""),
        os.environ.get("PROGRAMFILES", ""),
        os.environ.get("PROGRAMFILES(X86)", ""),
    )
    for root in roots:
        if not root:
            continue
        candidate = Path(root) / "Programs" / "Ollama" / "ollama.exe"
        if candidate.is_file():
            return str(candidate)
        candidate = Path(root) / "Ollama" / "ollama.exe"
        if candidate.is_file():
            return str(candidate)
    return None


def connect_local_ollama(
    *,
    start_if_missing: bool = True,
    probe_timeout: float = 1.5,
    startup_timeout: float = 8.0,
) -> OllamaStatus:
    """Connect to the loopback service, starting an existing Ollama install if needed."""
    global _OLLAMA_PROCESS
    try:
        return _probe(probe_timeout)
    except OllamaError as first_error:
        if not start_if_missing:
            return OllamaStatus(False, message=str(first_error))
    executable = _find_ollama_executable()
    if not executable:
        return OllamaStatus(
            False,
            message=(
                "Ollama is not running and its executable was not found. "
                "Start the Ollama app; no model was downloaded or changed."
            ),
        )
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        _OLLAMA_PROCESS = subprocess.Popen(
            [executable, "serve"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=flags,
        )
    except (OSError, ValueError) as exc:
        return OllamaStatus(
            False,
            message=f"Found Ollama, but could not start its local service: {exc}",
        )
    deadline = time.monotonic() + max(0.5, float(startup_timeout))
    while time.monotonic() < deadline:
        try:
            status = _probe(min(probe_timeout, 0.75))
            return OllamaStatus(
                available=True,
                models=status.models,
                vision_model=status.vision_model,
                text_models=status.text_models,
                started_server=True,
                message="Ollama service started and connected.",
            )
        except OllamaError:
            time.sleep(0.25)
    return OllamaStatus(
        False,
        message=(
            "Ollama was found, but its local service did not answer in time. "
            "Open the Ollama app and retry; the fishing macro remains usable."
        ),
    )


def _decode_json_object(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise OllamaError("The local vision model returned an empty response.")
    candidate = text.strip()
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end <= start:
            raise OllamaError("The local vision model did not return valid JSON.")
        try:
            payload = json.loads(candidate[start:end + 1])
        except json.JSONDecodeError as exc:
            raise OllamaError("The local vision model returned malformed JSON.") from exc
    if not isinstance(payload, dict):
        raise OllamaError("The local vision model returned an unexpected response.")
    return payload


def _clean_model_text(value: Any, fallback: str, limit: int) -> str:
    if not isinstance(value, str):
        return fallback
    cleaned = " ".join(value.replace("\x00", "").split())
    if not cleaned:
        return fallback
    return cleaned[:limit]


def inspect_game_screenshot(
    frame_bgr: Any,
    model: str,
    *,
    timeout: float = 60.0,
) -> OllamaVisionReport:
    """Ask an installed local vision model for a screen-state diagnosis only.

    This intentionally does not ask for coordinates. Coordinate geometry is
    produced by the repeat-confirmed OpenCV detectors and reviewed in the GUI.
    """
    if not isinstance(model, str) or not model.strip() or len(model) > 160:
        raise OllamaError("No valid local vision model was selected.")
    try:
        import cv2
        if (getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.shape[2] < 3
                or frame_bgr.size == 0):
            raise OllamaError("The captured game frame is invalid.")
        ok, encoded = cv2.imencode(
            ".jpg", frame_bgr[:, :, :3],
            [int(cv2.IMWRITE_JPEG_QUALITY), 82],
        )
    except OllamaError:
        raise
    except Exception as exc:
        raise OllamaError("Could not prepare the screenshot for local analysis.") from exc
    if not ok:
        raise OllamaError("Could not encode the screenshot for local analysis.")
    image_data = base64.b64encode(encoded.tobytes()).decode("ascii")
    prompt = (
        "You are a read-only screen helper for the Blox Fruits fishing macro. "
        "Inspect this one screenshot of the Roblox client. Do not invent hidden controls "
        "or coordinates. Return one JSON object with exactly these fields: "
        "screen_state, visible_controls, summary, next_instruction. "
        "screen_state must be one of: normal_gameplay, reel_minigame, bite_marker, "
        "charge_meter, catch_popup, learn_popup, npc_menu, craft_window, unknown. "
        "visible_controls must be a list containing only any of: reel bar, bite marker, "
        "cast meter, Fisherman menu, Craft button. List a control only when clearly "
        "visible. summary must briefly state what is visible. next_instruction must "
        "tell the user one practical next action for the calibration sequence. "
        "Return JSON only. Never provide key presses, clicks, or game actions."
    )
    body = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": prompt,
            "images": [image_data],
        }],
        "stream": False,
        "format": "json",
        "keep_alive": 0,
        "options": {"temperature": 0.0, "num_predict": 240},
    }
    request = urllib.request.Request(
        DEFAULT_OLLAMA_URL + "/api/chat",
        data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
        headers={**_REQUEST_HEADERS, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=max(1.0, float(timeout))) as response:
            raw = json.loads(response.read(1_000_000).decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read(500).decode("utf-8", errors="replace")
        except Exception:
            pass
        if "model" in detail.casefold() and "not found" in detail.casefold():
            raise OllamaError(
                f"Ollama does not have the model {model}. No download was started."
            ) from exc
        raise OllamaError(f"Ollama vision request failed with HTTP {exc.code}.") from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise OllamaError("The local vision model did not answer the screenshot request.") from exc
    if not isinstance(raw, dict):
        raise OllamaError("Ollama returned an unexpected chat response.")
    message = raw.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    parsed = _decode_json_object(content)
    state = parsed.get("screen_state")
    if state not in _SCREEN_STATES:
        state = "unknown"
    visible = parsed.get("visible_controls")
    if not isinstance(visible, list):
        visible = []
    controls = tuple(
        name for name in _VISIBLE_CONTROLS
        if name in visible
    )
    return OllamaVisionReport(
        model=model,
        screen_state=state,
        visible_controls=controls,
        summary=_clean_model_text(
            parsed.get("summary"),
            "The local model inspected the current game screen.",
            200,
        ),
        next_instruction=_clean_model_text(
            parsed.get("next_instruction"),
            "Continue with the next stage shown in the calibration workspace.",
            240,
        ),
    )
