"""Optional, loopback-only Ollama visual proposals for calibration.

OpenCV detections remain preferred. The local vision model can propose search
regions from stage-labelled screenshots; every proposal is normalized,
validated, and reviewed in the calibration editor before it is saved. The
model cannot create arbitrary click points or send game input. No cloud
endpoints, model downloads, or remote hosts are used.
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
    diagnostics: str = ""
    request_count: int = 0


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
    """Reject degenerate boxes without assuming one exact Roblox UI scale."""
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0 or width > .99 or height > .99:
        return False
    ratio = width / max(height, 1e-9)
    if key == "reel_bar":
        return width >= .10 and height >= .006 and ratio >= 1.8
    if key == "bite_marker":
        return .0015 <= width <= .25 and .004 <= height <= .30
    if key == "cast_meter":
        return width <= .18 and height >= .025 and height / max(width, 1e-9) >= 1.2
    if key == "fisherman_menu":
        return width >= .05 and height >= .03 and width <= .98 and height <= .92
    if key == "craft_button":
        return width >= .05 and height >= .008 and .9 <= ratio <= 16.0
    return False


_REGION_KEY_ALIASES = {
    "reel bar": "reel_bar",
    "reel_bar": "reel_bar",
    "bite marker": "bite_marker",
    "bite_marker": "bite_marker",
    "cast meter": "cast_meter",
    "cast_meter": "cast_meter",
    "fisherman menu": "fisherman_menu",
    "fisherman_menu": "fisherman_menu",
    "menu": "fisherman_menu",
    "craft button": "craft_button",
    "craft_button": "craft_button",
}


def _canonical_region_key(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    key = " ".join(value.casefold().replace("-", " ").split())
    key = key.replace(" ", "_") if key in {
        "reel bar", "bite marker", "cast meter", "fisherman menu", "craft button"
    } else key
    return _REGION_KEY_ALIASES.get(key)


def _normalise_model_bounds(item: dict[str, Any],
                            frame_size: tuple[int, int]) -> tuple[float, float, float, float] | None:
    """Normalize Qwen's absolute bbox_2d pixels and explicit alternate formats."""
    raw = item.get("bounds")
    coordinate_space = str(item.get("coordinate_space", "")).casefold()
    width_px, height_px = frame_size
    if width_px <= 0 or height_px <= 0:
        return None

    pixel_bounds = item.get("pixel_bounds")
    if pixel_bounds is not None:
        raw = pixel_bounds
        coordinate_space = "pixels"
    elif raw is None:
        # Qwen2.5-VL's documented bbox_2d grounding output uses absolute x/y
        # coordinates. They are relative to the actual image supplied in this
        # request, not a generic 0-1000 grid.
        if item.get("bbox_2d") is not None:
            raw = item.get("bbox_2d")
            if not coordinate_space:
                coordinate_space = "pixels"
        else:
            raw = item.get("bbox", item.get("coords", item.get("box")))
            if raw is not None and not coordinate_space:
                coordinate_space = "pixels"

    if isinstance(raw, dict):
        aliases = (
            ("left", "top", "right", "bottom"),
            ("x1", "y1", "x2", "y2"),
        )
        for names in aliases:
            if all(name in raw for name in names):
                raw = [raw[name] for name in names]
                break
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        values = tuple(float(value) for value in raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if any(not (value == value and abs(value) != float("inf")) for value in values):
        return None

    left, top, right, bottom = values
    if coordinate_space in {"pixel", "pixels", "image_pixels", "pixel_coordinates"}:
        if left < 0 or top < 0 or right > width_px or bottom > height_px:
            return None
        left, right = left / width_px, right / width_px
        top, bottom = top / height_px, bottom / height_px
    elif coordinate_space in {"1000", "0-1000", "qwen_1000", "normalized_1000"}:
        left, right = left / 1000.0, right / 1000.0
        top, bottom = top / 1000.0, bottom / 1000.0
    elif all(0.0 <= value <= 1.0 for value in values):
        # A plain bounds array in [0,1] is the app's normalized format.
        pass
    else:
        # For non-Qwen generic bounds, infer pixels only when the rectangle fits
        # the supplied image. Use a 0-1000 grid only when explicitly marked.
        return None

    bounds = (left, top, right, bottom)
    if (any(value < 0.0 or value > 1.0 for value in bounds)
            or right <= left or bottom <= top):
        return None
    return bounds


def _decode_region_response(text: str) -> dict[str, Any]:
    """Accept the documented Qwen JSON array as well as object-wrapped output."""
    try:
        payload = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        candidate = text.strip() if isinstance(text, str) else ""
        array_start, array_end = candidate.find("["), candidate.rfind("]")
        if array_start >= 0 and array_end > array_start:
            try:
                payload = json.loads(candidate[array_start:array_end + 1])
            except json.JSONDecodeError:
                payload = _decode_json_object(candidate)
        else:
            payload = _decode_json_object(candidate)

    if isinstance(payload, list):
        return {"regions": payload}
    if not isinstance(payload, dict):
        raise OllamaError("The local vision model returned an unexpected region response.")
    # Qwen frequently emits one object or a list of box objects directly.
    if "regions" not in payload and any(
        name in payload for name in ("bbox_2d", "pixel_bounds", "bounds")
    ):
        return {"regions": [payload]}
    return payload


def _load_reference_images(stage: str, layout: str = "new",
                           max_dimension: int = 448) -> tuple[dict[str, Any], ...]:
    """Load bundled calibration examples as appearance-only vision references."""
    stage = str(stage).strip().upper()
    layout = "legacy" if str(layout).strip().casefold() == "legacy" else "new"
    files = {
        "FISHING": (
            ("reel_bar", "bar_search.png"),
            ("bite_marker", "bite.png"),
            ("cast_meter", "meter.png"),
        ),
        "FISHERMAN": (
            ("fisherman_menu",
             "legacy/menu.png" if layout == "legacy" else "menu.png"),
        ),
        "CRAFT": (("craft_button", "craft_btn.png"),),
    }.get(stage, ())
    if not files:
        return ()

    configured_root = os.environ.get("BLOXFISH_GUI_ASSETS", "").strip()
    assets_root = (
        Path(configured_root).expanduser()
        if configured_root else
        Path(__file__).resolve().parents[1] / "assets" / "gui"
    )
    reference_root = assets_root / "calib"
    try:
        import cv2
    except Exception:
        return ()

    references: list[dict[str, Any]] = []
    for key, filename in files:
        path = reference_root / filename
        try:
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None or frame.ndim != 3 or frame.size == 0:
                continue
            height, width = frame.shape[:2]
            if width < 40 or height < 40:
                continue
            longest = max(width, height)
            if longest > max_dimension:
                scale = max_dimension / float(longest)
                frame = cv2.resize(
                    frame,
                    (max(1, int(round(width * scale))),
                     max(1, int(round(height * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            ref_height, ref_width = frame.shape[:2]
            ok, encoded = cv2.imencode(
                ".jpg", frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 82],
            )
            if not ok:
                continue
            references.append({
                "key": key,
                "filename": filename,
                "image": base64.b64encode(encoded.tobytes()).decode("ascii"),
                "size": (ref_width, ref_height),
            })
        except Exception:
            # A missing optional guide picture must never disable live analysis.
            continue
    return tuple(references)


def _parse_region_proposals(
    payload: dict[str, Any],
    stages: tuple[str, ...],
    frame_sizes: tuple[tuple[int, int], ...],
    original_indices: tuple[int, ...],
) -> tuple[tuple[OllamaRegionProposal, ...], str, int]:
    """Parse flexible model output and report every rejected-box category."""
    raw_regions = payload.get("regions")
    if isinstance(raw_regions, dict):
        expanded = []
        for key, value in raw_regions.items():
            if isinstance(value, dict):
                expanded.append({"key": key, **value})
            else:
                expanded.append({"key": key, "bounds": value})
        raw_regions = expanded
    if not isinstance(raw_regions, list):
        raw_regions = []

    by_identity: dict[tuple[int, str], OllamaRegionProposal] = {}
    rejected: dict[str, int] = {}
    def reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    for item in raw_regions[:60]:
        if not isinstance(item, dict):
            reject("not an object")
            continue
        key = _canonical_region_key(item.get("key", item.get("target", item.get("label"))))
        if key is None:
            reject("unknown target")
            continue

        raw_index = item.get("frame_index", item.get("image_index"))
        if raw_index is None:
            # If a model omits its frame index, apply the proposal only to live
            # screenshots. Reference images have original_indices=None and are
            # never calibration targets.
            local_indices = tuple(
                index for index, original in enumerate(original_indices)
                if original is not None
            )
        elif type(raw_index) is int and 0 <= raw_index < len(stages):
            local_indices = (raw_index,)
        else:
            reject("invalid image index")
            continue

        confidence_value = item.get("confidence", item.get("score", 0.68))
        if isinstance(confidence_value, str):
            confidence_value = {
                "high": 0.85, "medium": 0.68, "low": 0.42
            }.get(confidence_value.casefold())
        try:
            confidence = float(confidence_value)
        except (TypeError, ValueError, OverflowError):
            reject("invalid confidence")
            continue
        if not (confidence == confidence and 0.40 <= confidence <= 1.0):
            reject("low or invalid confidence")
            continue

        for local_index in local_indices:
            if local_index >= len(stages) or local_index >= len(frame_sizes):
                reject("invalid image index")
                continue
            if stages[local_index] != _REGION_STAGE[key]:
                reject("wrong stage")
                continue
            bounds = _normalise_model_bounds(item, frame_sizes[local_index])
            if bounds is None:
                reject("unreadable coordinates")
                continue
            if not _valid_region_bounds(key, bounds):
                reject("implausible box shape")
                continue
            evidence = _clean_model_text(
                item.get("evidence"), "visual proposal from local vision model", 160)
            original_index = original_indices[local_index]
            if original_index is None:
                reject("reference image coordinates are not calibration targets")
                continue
            proposal = OllamaRegionProposal(
                frame_index=original_index,
                stage=stages[local_index],
                key=key,
                bounds=bounds,
                confidence=confidence,
                evidence=evidence,
            )
            identity = (proposal.frame_index, key)
            prior = by_identity.get(identity)
            if prior is None or proposal.confidence > prior.confidence:
                by_identity[identity] = proposal

    accepted = tuple(sorted(
        by_identity.values(),
        key=lambda proposal: (proposal.frame_index, proposal.key),
    ))
    detail = ", ".join(f"{name}: {count}" for name, count in sorted(rejected.items()))
    diagnostics = (
        f"{len(raw_regions)} raw box object(s); {len(accepted)} accepted"
        + (f"; rejected — {detail}" if detail else "")
    )
    return accepted, diagnostics, len(raw_regions)


def inspect_game_screenshots(
    samples: Any,
    model: str,
    *,
    timeout: float = 120.0,
    layout: str = "new",
) -> OllamaVisionReport:
    """Inspect screenshots in separate stage-specific local vision requests.

    Separating FISHING, FISHERMAN, and CRAFT keeps the task small for local
    vision models. Coordinates may be normalized, Qwen 0-1000, or marked pixels.
    Only reviewed search boxes are proposed; no arbitrary click points/actions.
    """
    if not isinstance(model, str) or not model.strip() or len(model) > 160:
        raise OllamaError("No valid local vision model was selected.")
    if not isinstance(samples, (list, tuple)) or not 1 <= len(samples) <= 12:
        raise OllamaError("The local screen check needs between one and twelve captured frames.")

    try:
        import cv2
        prepared: list[dict[str, Any]] = []
        for original_index, sample in enumerate(samples):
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
            # Keep UI detail readable while staying within the user's 4 GB GPU
            # budget. Preserve exact dimensions for pixel-box normalization.
            longest = max(width, height)
            if longest > 768:
                scale = 768.0 / longest
                frame = cv2.resize(
                    frame,
                    (max(1, int(round(width * scale))),
                     max(1, int(round(height * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            visible_height, visible_width = frame.shape[:2]
            ok, encoded = cv2.imencode(
                ".jpg", frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 86],
            )
            if not ok:
                raise OllamaError("Could not encode a captured screenshot for local analysis.")
            prepared.append({
                "stage": stage.strip().upper(),
                "image": base64.b64encode(encoded.tobytes()).decode("ascii"),
                "size": (visible_width, visible_height),
                "original_index": original_index,
            })
    except OllamaError:
        raise
    except Exception as exc:
        raise OllamaError("Could not prepare the screenshots for local analysis.") from exc

    groups = []
    for stage in ("FISHING", "FISHERMAN", "CRAFT"):
        group = [item for item in prepared if item["stage"] == stage]
        if group:
            groups.append((stage, group))
    if not groups:
        raise OllamaError("No usable stage-labelled screenshots were captured.")

    stage_targets = {
        "FISHING": (
            "Find these targets only when clearly visible: "
            "reel_bar = the complete horizontal reel rail and thin progress strip "
            "directly beneath it, not health/energy/mastery HUD; "
            "bite_marker = the pink exclamation marker above the avatar, not the avatar "
            "or player list; cast_meter = the narrow vertical green cast-charge meter, "
            "not a health bar."
        ),
        "FISHERMAN": (
            "Find fisherman_menu = the visible stack of Fisherman action-choice rows. "
            "Box the rows together, excluding the yellow name banner and unrelated HUD."
        ),
        "CRAFT": (
            "Find craft_button = the yellow Craft action button itself, not the whole "
            "Craft panel, title banner, or other yellow HUD."
        ),
    }

    all_regions: dict[tuple[int, str], OllamaRegionProposal] = {}
    all_states: list[tuple[int, str]] = []
    all_controls: set[str] = set()
    summaries: list[str] = []
    instructions: list[str] = []
    diagnostics: list[str] = []
    failures: list[str] = []
    total_raw = 0

    for group_number, (stage, group) in enumerate(groups):
        references = _load_reference_images(stage, layout)
        reference_count = len(references)
        reference_guide = "; ".join(
            f"reference image {index} is the appearance example for {item['key']}"
            for index, item in enumerate(references)
        )
        live_guide = "; ".join(
            f"live image {index} is {item['size'][0]}x{item['size'][1]} pixels"
            for index, item in enumerate(group)
        )
        prompt = (
            "You are locating visible interface regions in Blox Fruits Roblox screenshots "
            "for a read-only calibration tool. All LIVE images show the same stage: "
            f"{stage}. The first {reference_count} attached images are reference examples "
            f"only: {reference_guide or 'none available'}. The remaining images are the "
            f"live Roblox screenshots: {live_guide}. {stage_targets[stage]} "
            "Reference images teach the visual identity of a control only. They may show "
            "a different screen size or an outline; ignore their positions, sizes, and "
            "overlays. NEVER return coordinates for a reference image or copy its box. "
            "Inspect only the live screenshots. For frame_index use the actual zero-based "
            "index in the complete attached images array, including the reference images; "
            f"the first live screenshot is frame_index {reference_count}. "
            "Return one JSON object with a regions array, optional screen_states, "
            "optional visible_controls, summary, and next_instruction. Each region object "
            "should contain frame_index, key (one exact key from the stage target names), "
            "and bbox_2d. IMPORTANT: for Qwen2.5-VL, bbox_2d MUST be absolute pixel "
            "coordinates [x1, y1, x2, y2] relative to the displayed live image dimensions "
            "stated above. Do NOT use a 0..1000 grid for bbox_2d. Alternatively, use "
            "bounds=[left,top,right,bottom] normalized to 0..1. Only use a 0..1000 grid "
            "when bounds also explicitly sets coordinate_space='qwen_1000'. Coordinates "
            "must be left/top then right/bottom. Confidence and evidence are optional. "
            "Do not invent a target when absent or obscured. Never output click coordinates, "
            "key presses, or game actions. Return JSON only."
        )
        messages = []
        if references:
            messages.append({
                "role": "user",
                "content": (
                    "Visual calibration references for the next screenshot inspection. "
                    "Learn only how the named Blox Fruits controls look. These are not the "
                    "current game screen; do not measure or report coordinates from them. "
                    + reference_guide
                ),
                "images": [item["image"] for item in references],
            })
        messages.append({
            "role": "user",
            "content": prompt,
            "images": [item["image"] for item in group],
        })
        body = {
            "model": model,
            "messages": messages,
            "stream": False,
            "format": "json",
            # Keep the 3B vision model resident across the three short stage
            # requests, then release it after the final request.
            "keep_alive": "5m" if group_number < len(groups) - 1 else 0,
            "options": {"temperature": 0.0, "num_predict": 500, "num_ctx": 4096},
        }
        request = urllib.request.Request(
            DEFAULT_OLLAMA_URL + "/api/chat",
            data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
            headers={**_REQUEST_HEADERS, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=max(1.0, float(timeout))
            ) as response:
                raw = json.loads(response.read(2_000_000).decode("utf-8"))
            if not isinstance(raw, dict):
                raise OllamaError("Ollama returned an unexpected chat response.")
            message = raw.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            parsed = _decode_region_response(content)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read(500).decode("utf-8", errors="replace")
            except Exception:
                pass
            if "model" in detail.casefold() and "not found" in detail.casefold():
                failures.append(f"{stage}: Ollama does not have model {model}.")
            else:
                failures.append(f"{stage}: Ollama vision request failed with HTTP {exc.code}.")
            continue
        except (OllamaError, urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            failures.append(f"{stage}: {exc}")
            continue

        all_image_stages = tuple("REFERENCE" for _item in references) + tuple(
            stage for _item in group
        )
        all_image_sizes = tuple(item["size"] for item in references) + tuple(
            item["size"] for item in group
        )
        all_original_indices = tuple(None for _item in references) + tuple(
            item["original_index"] for item in group
        )
        proposals, parse_detail, raw_count = _parse_region_proposals(
            parsed, all_image_stages, all_image_sizes, all_original_indices)
        total_raw += raw_count
        diagnostics.append(
            f"{stage}: {reference_count} appearance reference(s); {parse_detail}"
        )
        for proposal in proposals:
            identity = (proposal.frame_index, proposal.key)
            prior = all_regions.get(identity)
            if prior is None or proposal.confidence > prior.confidence:
                all_regions[identity] = proposal

        raw_states = parsed.get("screen_states", [])
        if isinstance(raw_states, list):
            for item in raw_states[:len(group) * 2]:
                if not isinstance(item, dict):
                    continue
                local_index = item.get("frame_index", item.get("image_index"))
                state_value = item.get("state")
                if (type(local_index) is int
                        and reference_count <= local_index < reference_count + len(group)
                        and isinstance(state_value, str) and state_value in _SCREEN_STATES):
                    original_index = all_original_indices[local_index]
                    if original_index is not None:
                        all_states.append((original_index, state_value))
        visible = parsed.get("visible_controls", [])
        if isinstance(visible, list):
            for name in _VISIBLE_CONTROLS:
                if name in visible:
                    all_controls.add(name)
        summary = _clean_model_text(parsed.get("summary"), "", 180)
        if summary:
            summaries.append(f"{stage}: {summary}")
        instruction = _clean_model_text(parsed.get("next_instruction"), "", 260)
        if instruction:
            instructions.append(instruction)

    if len(failures) == len(groups):
        raise OllamaError("Local vision analysis failed. " + " ".join(failures))

    regions = tuple(sorted(
        all_regions.values(),
        key=lambda proposal: (proposal.frame_index, proposal.key),
    ))
    derived_controls = {
        "reel_bar": "reel bar",
        "bite_marker": "bite marker",
        "cast_meter": "cast meter",
        "fisherman_menu": "Fisherman menu",
        "craft_button": "Craft button",
    }
    for key, label in derived_controls.items():
        if any(region.key == key for region in regions):
            all_controls.add(label)
    state = next((value for _index, value in all_states if value != "unknown"), "unknown")
    summary = " ".join(summaries) if summaries else (
        "The local vision model inspected the stage screenshots."
    )
    if failures:
        diagnostics.extend(failures)
    diagnostics_text = (
        f"{len(prepared)} screenshot(s), {len(groups)} stage request(s), "
        f"{total_raw} raw region object(s), {len(regions)} accepted box(es). "
        + " ".join(diagnostics)
    )
    return OllamaVisionReport(
        model=model,
        screen_state=state,
        visible_controls=tuple(name for name in _VISIBLE_CONTROLS if name in all_controls),
        summary=summary[:220],
        next_instruction=(instructions[0] if instructions else
                          "Keep each target visible during its stage, then review any proposal."),
        regions=regions,
        frame_states=tuple(all_states),
        diagnostics=diagnostics_text[:900],
        request_count=len(groups) - len(failures),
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
