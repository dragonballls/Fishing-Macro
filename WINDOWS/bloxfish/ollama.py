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
class OllamaRegionProposal:
    """A validated, normalized region found in one captured Roblox screenshot."""

    frame_index: int
    stage: str
    key: str
    bounds: tuple[float, float, float, float]
    confidence: float
    evidence: str


@dataclass(frozen=True)
class OllamaVisionReport:
    model: str
    screen_state: str
    visible_controls: tuple[str, ...]
    summary: str
    next_instruction: str
    regions: tuple[OllamaRegionProposal, ...] = ()
    frame_states: tuple[tuple[int, str], ...] = ()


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


_REGION_STAGE = {
    "reel_bar": "FISHING",
    "bite_marker": "FISHING",
    "cast_meter": "FISHING",
    "fisherman_menu": "FISHERMAN",
    "craft_button": "CRAFT",
}
_STAGE_NAMES = {"FISHING", "FISHERMAN", "CRAFT"}


def _valid_region_bounds(key: str, bounds: tuple[float, float, float, float]) -> bool:
    """Reject implausible model boxes before they can reach calibration."""
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0 or width > .98 or height > .98:
        return False
    ratio = width / max(height, 1e-9)
    if key == "reel_bar":
        return width >= .16 and height >= .012 and ratio >= 2.0
    if key == "bite_marker":
        return .002 <= width <= .18 and .006 <= height <= .24
    if key == "cast_meter":
        return width <= .12 and height >= .035 and height / max(width, 1e-9) >= 1.5
    if key == "fisherman_menu":
        return width >= .08 and height >= .05 and width <= .92 and height <= .85
    if key == "craft_button":
        return width >= .08 and height >= .01 and 1.2 <= ratio <= 12.0
    return False


def _parse_region_proposals(
    payload: dict[str, Any],
    stages: tuple[str, ...],
) -> tuple[OllamaRegionProposal, ...]:
    """Validate model geometry; ignore unknown keys, stages, and malformed boxes."""
    raw_regions = payload.get("regions")
    if not isinstance(raw_regions, list):
        return ()
    by_identity: dict[tuple[int, str], OllamaRegionProposal] = {}
    for item in raw_regions[:40]:
        if not isinstance(item, dict):
            continue
        index = item.get("frame_index")
        if type(index) is not int or not 0 <= index < len(stages):
            continue
        key = item.get("key")
        if (not isinstance(key, str) or key not in _REGION_STAGE
                or stages[index] != _REGION_STAGE[key]):
            continue
        raw_bounds = item.get("bounds", item.get("coords"))
        if not isinstance(raw_bounds, (list, tuple)) or len(raw_bounds) != 4:
            continue
        try:
            bounds = tuple(float(value) for value in raw_bounds)
            confidence = float(item.get("confidence"))
        except (TypeError, ValueError, OverflowError):
            continue
        if any(not (value == value and abs(value) != float("inf")) for value in bounds):
            continue
        if any(value < 0.0 or value > 1.0 for value in bounds):
            continue
        if not (confidence == confidence and 0.0 <= confidence <= 1.0):
            continue
        if confidence < .55 or not _valid_region_bounds(key, bounds):
            continue
        evidence = _clean_model_text(item.get("evidence"), "", 160)
        if len(evidence) < 6:
            continue
        proposal = OllamaRegionProposal(
            frame_index=index,
            stage=stages[index],
            key=key,
            bounds=bounds,
            confidence=confidence,
            evidence=evidence,
        )
        identity = (index, key)
        prior = by_identity.get(identity)
        if prior is None or proposal.confidence > prior.confidence:
            by_identity[identity] = proposal
    return tuple(sorted(
        by_identity.values(),
        key=lambda proposal: (proposal.frame_index, proposal.key),
    ))


def inspect_game_screenshots(
    samples: Any,
    model: str,
    *,
    timeout: float = 120.0,
) -> OllamaVisionReport:
    """Inspect multiple stage-labelled frames and return cautious region proposals.

    All frames are from the local Roblox client. Boxes are normalized to each
    frame, checked against a strict per-control shape, and still require review
    in the calibration editor. This function cannot create click points.
    """
    if not isinstance(model, str) or not model.strip() or len(model) > 160:
        raise OllamaError("No valid local vision model was selected.")
    if not isinstance(samples, (list, tuple)) or not 1 <= len(samples) <= 8:
        raise OllamaError("The local screen check needs between one and eight captured frames.")

    try:
        import cv2
        images: list[str] = []
        stages: list[str] = []
        for sample in samples:
            if not isinstance(sample, (list, tuple)) or len(sample) != 2:
                raise OllamaError("A captured calibration sample is malformed.")
            stage, frame_bgr = sample
            if not isinstance(stage, str) or stage.strip().upper() not in _STAGE_NAMES:
                raise OllamaError("A captured calibration sample has an unknown stage.")
            if (getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.shape[2] < 3
                    or frame_bgr.size == 0):
                raise OllamaError("One of the captured game frames is invalid.")
            frame = frame_bgr[:, :, :3]
            height, width = frame.shape[:2]
            if width < 200 or height < 160:
                raise OllamaError("One of the captured game frames is too small.")
            # Keep visual UI legible while limiting RAM/context use on 4 GB GPUs.
            longest = max(width, height)
            if longest > 768:
                scale = 768.0 / longest
                frame = cv2.resize(
                    frame,
                    (max(1, int(round(width * scale))),
                     max(1, int(round(height * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            ok, encoded = cv2.imencode(
                ".jpg", frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 78],
            )
            if not ok:
                raise OllamaError("Could not encode a captured screenshot for local analysis.")
            images.append(base64.b64encode(encoded.tobytes()).decode("ascii"))
            stages.append(stage.strip().upper())
    except OllamaError:
        raise
    except Exception as exc:
        raise OllamaError("Could not prepare the screenshots for local analysis.") from exc

    stage_guide = "; ".join(
        f"image {index} = {stage}" for index, stage in enumerate(stages))
    prompt = (
        "You are a precise, read-only visual calibration assistant for the Blox Fruits "
        "fishing macro. Inspect every supplied Roblox screenshot. " + stage_guide + ". "
        "The images are in the exact order described. Return one JSON object with "
        "screen_states, visible_controls, regions, summary, and next_instruction. "
        "For every image, screen_states may contain {frame_index, state}, where state "
        "is one of normal_gameplay, reel_minigame, bite_marker, charge_meter, catch_popup, "
        "learn_popup, npc_menu, craft_window, unknown. visible_controls may contain only "
        "reel bar, bite marker, cast meter, Fisherman menu, Craft button. "
        "For each clearly visible calibration target, add one regions item with "
        "{frame_index, key, bounds, confidence, evidence}. key must be one of "
        "reel_bar, bite_marker, cast_meter, fisherman_menu, craft_button. bounds must be "
        "four normalized numbers [left, top, right, bottom], each from 0 to 1, measured "
        "against that image's full Roblox client area, with right greater than left and "
        "bottom greater than top. Do not return pixel coordinates. "
        "reel_bar: box the complete horizontal reel rail and the thin progress strip "
        "immediately beneath it; do not box health, energy, mastery, or player HUD bars. "
        "bite_marker: box only the pink exclamation marker above the avatar, not the "
        "avatar or player list. cast_meter: box the narrow vertical green cast-charge "
        "meter beside the character, not the health bars. fisherman_menu: box the "
        "visible stack of Fisherman action choice rows, excluding the yellow name banner "
        "and unrelated HUD. craft_button: box the yellow Craft button itself, not the "
        "whole Craft panel. Do not guess controls which are absent or obscured. "
        "Only propose regions for the stage assigned to that image: the three fishing "
        "keys in FISHING, fisherman_menu in FISHERMAN, craft_button in CRAFT. "
        "confidence is a number from 0 to 1. evidence must name the visual feature "
        "you used. If no target is clearly visible in an image, return no region for it. "
        "Never propose click points, key presses, or game actions. Return JSON only."
    )
    body = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": prompt,
            "images": images,
        }],
        "stream": False,
        "format": "json",
        "keep_alive": 0,
        "options": {"temperature": 0.0, "num_predict": 850, "num_ctx": 4096},
    }
    request = urllib.request.Request(
        DEFAULT_OLLAMA_URL + "/api/chat",
        data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
        headers={**_REQUEST_HEADERS, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=max(1.0, float(timeout))) as response:
            raw = json.loads(response.read(2_000_000).decode("utf-8"))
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

    raw_states = parsed.get("screen_states")
    if not isinstance(raw_states, list):
        single_state = parsed.get("screen_state")
        raw_states = [
            {"frame_index": index, "state": single_state}
            for index in range(len(stages))
        ]
    frame_states = []
    for item in raw_states[:len(stages) * 2]:
        if not isinstance(item, dict):
            continue
        index = item.get("frame_index")
        state = item.get("state")
        if (type(index) is int and 0 <= index < len(stages)
                and isinstance(state, str) and state in _SCREEN_STATES):
            frame_states.append((index, state))
    state = next((item[1] for item in frame_states
                  if item[1] != "unknown"), "unknown")
    visible = parsed.get("visible_controls")
    if not isinstance(visible, list):
        visible = []
    controls = [name for name in _VISIBLE_CONTROLS if name in visible]
    regions = _parse_region_proposals(parsed, tuple(stages))
    derived_controls = {
        "reel_bar": "reel bar",
        "bite_marker": "bite marker",
        "cast_meter": "cast meter",
        "fisherman_menu": "Fisherman menu",
        "craft_button": "Craft button",
    }
    for key in derived_controls:
        if any(region.key == key for region in regions):
            label = derived_controls[key]
            if label not in controls:
                controls.append(label)
    return OllamaVisionReport(
        model=model,
        screen_state=state,
        visible_controls=tuple(name for name in _VISIBLE_CONTROLS if name in controls),
        summary=_clean_model_text(
            parsed.get("summary"),
            "The local model inspected the captured Roblox screens.",
            220,
        ),
        next_instruction=_clean_model_text(
            parsed.get("next_instruction"),
            "Review the proposed regions before saving the calibration.",
            260,
        ),
        regions=regions,
        frame_states=tuple(frame_states),
    )


def inspect_game_screenshot(
    frame_bgr: Any,
    model: str,
    *,
    timeout: float = 60.0,
) -> OllamaVisionReport:
    """Backward-compatible single-frame screenshot inspection."""
    return inspect_game_screenshots(
        [("FISHING", frame_bgr)], model, timeout=timeout)
