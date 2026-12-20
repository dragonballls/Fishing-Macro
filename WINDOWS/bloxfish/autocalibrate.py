"""Passive, evidence-based calibration from the live Roblox window.

This module only observes pixels. It never moves the mouse, sends keys, or
opens game menus. A calibration is returned only after repeated, plausible
detections; controls not visible during the observation window stay unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Any, Iterable

import cv2
import numpy as np

from .capture import Rect
from .shop import menu_rows_for_layout
from .vision import (
    craft_button_mask,
    craft_window_open,
    find_bar,
    find_bite_marker,
)


AUTO_CALIBRATION_SECONDS = 60.0
AUTO_CALIBRATION_STAGES = (
    (0.0, 30.0, "FISHING",
     "Fish normally: cast, wait for the pink bite marker, and complete the reel minigame. "
     "Repeat so the detectors can see the cast meter, bite marker, and reel bar."),
    (30.0, 45.0, "FISHERMAN",
     "Open the Fisherman dialogue and leave its choice rows visible. This stage is optional "
     "if you only want fishing controls calibrated."),
    (45.0, 60.0, "CRAFT",
     "Open the Craft screen and leave the yellow Craft button visible. This stage is optional "
     "if you do not use crafting."),
)


def auto_calibration_stage(elapsed: float) -> tuple[str, str]:
    """Return the plain-language instruction for the current guided capture stage."""
    try:
        elapsed = max(0.0, float(elapsed))
    except (TypeError, ValueError):
        elapsed = 0.0
    for start, end, name, instruction in AUTO_CALIBRATION_STAGES:
        if start <= elapsed < end:
            return name, instruction
    return "WRAPPING UP", "Capture complete. The calibration workspace is being restored."


@dataclass(frozen=True)
class AutoCalibrationReport:
    """Proposed config updates and the observations that support them."""

    updates: dict[str, Any]
    counts: dict[str, int]
    frames: int

    @property
    def detected(self) -> tuple[str, ...]:
        return tuple(self.counts)


def minimize_for_observation(app_window, editor_window) -> str:
    """Minimize the app to the taskbar while hiding the calibration overlay.

    Withdrawing both windows makes the whole program look like it exited.
    Iconifying the root keeps a visible taskbar entry while still allowing the
    Roblox client to be captured without the app covering it.
    """
    original_title = app_window.title()
    try:
        app_window.title("Fishing Macro - Auto-calibration running")
        app_window.iconify()
        editor_window.withdraw()
    except Exception:
        # Do not strand the app hidden if Windows rejects a window-state change.
        try:
            app_window.title(original_title)
            app_window.deiconify()
            editor_window.deiconify()
        except Exception:
            pass
        raise
    return original_title


def restore_after_observation(app_window, editor_window, original_title: str) -> None:
    """Restore the app and calibration editor after the screen observer exits."""
    app_window.title(original_title)
    app_window.deiconify()
    editor_window.deiconify()
    app_window.lift()
    editor_window.lift()


_AI_REGION_STAGES = {
    "reel_bar": "FISHING",
    "bite_marker": "FISHING",
    "cast_meter": "FISHING",
    "fisherman_menu": "FISHERMAN",
    "craft_button": "CRAFT",
}


def _normalised_region_bounds(proposal: Any) -> tuple[float, float, float, float] | None:
    """Extract a finite, normalized rectangle from an untrusted AI proposal."""
    raw = getattr(proposal, "bounds", None)
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        bounds = tuple(float(value) for value in raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if any(not (value == value and abs(value) != float("inf")) for value in bounds):
        return None
    left, top, right, bottom = bounds
    if (left < 0 or top < 0 or right > 1 or bottom > 1
            or right <= left or bottom <= top):
        return None
    return bounds


def _fit_region(
    cx: float,
    cy: float,
    width: float,
    height: float,
    max_width: float,
    max_height: float,
) -> tuple[float, float, float, float]:
    """Build a centred normalized box, clipped safely to the game window."""
    width = min(max_width, max(0.01, width))
    height = min(max_height, max(0.01, height))
    left = min(max(0.0, cx - width / 2), 1.0 - width)
    top = min(max(0.0, cy - height / 2), 1.0 - height)
    return (AutoCalibrationSession._clamp(left),
            AutoCalibrationSession._clamp(top),
            AutoCalibrationSession._clamp(left + width),
            AutoCalibrationSession._clamp(top + height))


def updates_from_ai_regions(
    proposals: Iterable[Any],
    frame_width: int,
    frame_height: int,
) -> dict[str, Any]:
    """Convert validated visual boxes into reviewable calibration proposals.

    The model may propose only the five large search regions. No click points
    are generated. A human still reviews the selected outline and presses Save.
    """
    if frame_width < 200 or frame_height < 160:
        return {}
    by_key: dict[str, list[tuple[float, float, float, float]]] = {}
    for proposal in proposals:
        key = getattr(proposal, "key", None)
        stage = getattr(proposal, "stage", None)
        confidence = getattr(proposal, "confidence", 0.0)
        if key not in _AI_REGION_STAGES or stage != _AI_REGION_STAGES[key]:
            continue
        try:
            confidence = float(confidence)
        except (TypeError, ValueError, OverflowError):
            continue
        if not (confidence == confidence and .40 <= confidence <= 1.0):
            continue
        bounds = _normalised_region_bounds(proposal)
        if bounds is None:
            continue
        left, top, right, bottom = bounds
        width, height = right - left, bottom - top
        ratio = width / max(height, 1e-9)
        # Recheck broad shape constraints here even though Ollama parsing also
        # validates them. This helper is safe for any future proposal source.
        plausible = {
            "reel_bar": width >= .10 and height >= .006 and ratio >= 1.8,
            "bite_marker": .0015 <= width <= .25 and .004 <= height <= .30,
            "cast_meter": width <= .18 and height >= .025 and height / max(width, 1e-9) >= 1.2,
            "fisherman_menu": width >= .05 and height >= .03 and width <= .98 and height <= .92,
            "craft_button": width >= .05 and height >= .008 and .9 <= ratio <= 16.0,
        }[key]
        if plausible:
            by_key.setdefault(key, []).append(bounds)

    updates: dict[str, Any] = {}
    if "reel_bar" in by_key:
        rows = by_key["reel_bar"]
        left, top, right, bottom = (
            median([row[index] for row in rows]) for index in range(4))
        box = (max(0.0, left - .02), max(0.0, top - .015),
               min(1.0, right + .02), min(1.0, bottom + .015))
        if box[2] - box[0] >= .18:
            updates.update(AutoCalibrationSession._box_fields(
                "detection", "bar_search", box))

    if "bite_marker" in by_key:
        rows = by_key["bite_marker"]
        x0, y0 = min(row[0] for row in rows), min(row[1] for row in rows)
        x1, y1 = max(row[2] for row in rows), max(row[3] for row in rows)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        width = min(.82, max(.44, x1 - x0 + .20))
        height = min(.82, max(.44, y1 - y0 + .20))
        updates.update(AutoCalibrationSession._box_fields(
            "detection", "bite",
            _fit_region(cx, cy, width, height, .82, .82)))

    if "cast_meter" in by_key:
        rows = by_key["cast_meter"]
        x0, y0 = min(row[0] for row in rows), min(row[1] for row in rows)
        x1, y1 = max(row[2] for row in rows), max(row[3] for row in rows)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        width = min(.90, max(.56, x1 - x0 + .24))
        height = min(.88, max(.50, y1 - y0 + .22))
        updates.update(AutoCalibrationSession._box_fields(
            "detection", "meter",
            _fit_region(cx, cy, width, height, .90, .88)))

    if "fisherman_menu" in by_key:
        rows = by_key["fisherman_menu"]
        left, top, right, bottom = (
            median([row[index] for row in rows]) for index in range(4))
        width = min(.90, max(.30, right - left + .22))
        height = min(.80, max(.18, bottom - top + .18))
        updates.update(AutoCalibrationSession._box_fields(
            "shop", "menu",
            _fit_region((left + right) / 2, (top + bottom) / 2,
                        width, height, .90, .80)))

    if "craft_button" in by_key:
        rows = by_key["craft_button"]
        left, top, right, bottom = (
            median([row[index] for row in rows]) for index in range(4))
        button_width, button_height = right - left, bottom - top
        margin_x = max(.004, button_width * .22)
        margin_y = max(.006, button_height * .45)
        craft_box = (
            max(0.0, left - margin_x),
            max(0.0, top - margin_y),
            min(1.0, right + margin_x),
            min(1.0, bottom + margin_y),
        )
        updates.update(AutoCalibrationSession._box_fields(
            "shop", "craft_btn", craft_box))
        updates["shop.craft_button"] = (
            AutoCalibrationSession._clamp((left + right) / 2),
            AutoCalibrationSession._clamp((top + bottom) / 2),
        )
    return updates


def ai_region_update_keys(updates: dict[str, Any]) -> tuple[str, ...]:
    """Return UI control keys in the order used when selecting an AI proposal."""
    mapping = (
        ("detection.bar_search_left", "bar_search"),
        ("detection.bite_left", "bite"),
        ("detection.meter_left", "meter"),
        ("shop.menu_left", "menu"),
        ("shop.craft_btn_left", "craft_btn"),
    )
    return tuple(key for path, key in mapping if path in updates)


def merge_ai_region_updates(
    ai_updates: dict[str, Any],
    opencv_updates: dict[str, Any],
) -> dict[str, Any]:
    """Keep deterministic OpenCV geometry whenever it proposed that control."""
    groups = (
        ("detection.bar_search_left", "detection.bar_search_", ()),
        ("detection.bite_left", "detection.bite_", ()),
        ("detection.meter_left", "detection.meter_", ()),
        ("shop.menu_left", "shop.menu_", ()),
        ("shop.craft_btn_left", "shop.craft_btn_", ("shop.craft_button",)),
    )
    result = dict(ai_updates)
    for sentinel, prefix, extra_paths in groups:
        if sentinel not in opencv_updates:
            continue
        result = {
            path: value for path, value in result.items()
            if not path.startswith(prefix) and path not in extra_paths
        }
    return result


def first_reviewable_region_key(updates: dict[str, Any]) -> str | None:
    """Choose the first selected control in the same order used by calibration UI."""
    mapping = (
        ("detection.bar_search_left", "bar_search"),
        ("detection.bite_left", "bite"),
        ("detection.meter_left", "meter"),
        ("shop.menu_left", "menu"),
        ("shop.craft_btn_left", "craft_btn"),
        ("detection.zone_track_left", "zone_track"),
        ("shop.craft_button", "craft_button"),
    )
    return next((key for path, key in mapping if path in updates), None)


class AutoCalibrationSession:
    """Collect stable detections from successive BGR screenshots.

    The thresholds here are intentionally conservative. A missed element means
    the old/manual setting is retained; a false positive would move a search
    box away from a working location, so no single frame can make a change.
    """

    MIN_BAR = 3
    MIN_ZONE_TRACK = 5
    MIN_BITE = 3
    MIN_METER = 3
    MIN_MENU = 2
    MIN_CRAFT = 2

    def __init__(self, cfg, layout: str | None = None) -> None:
        self.cfg = cfg
        self.layout = layout or cfg.ui_layout
        self.frames = 0
        self._frame_size: tuple[int, int] | None = None
        self._bars: list[tuple[float, float, float, float, float]] = []
        self._bites: list[tuple[float, float, float, float]] = []
        self._meters: list[tuple[int, int, int, int]] = []
        self._menus: list[tuple[float, float, float, float]] = []
        self._craft: list[tuple[int, int, int, int]] = []

    @property
    def observed_counts(self) -> dict[str, int]:
        """Current evidence totals for a live progress display."""
        return {
            "reel bar": len(self._bars),
            "bite marker": len(self._bites),
            "cast meter": len(self._meters),
            "Fisherman menu": len(self._menus),
            "Craft button": len(self._craft),
        }

    @staticmethod
    def _clamp(value: float) -> float:
        return round(max(0.0, min(1.0, float(value))), 4)

    @staticmethod
    def _box_fields(section: str, prefix: str,
                    bounds: tuple[float, float, float, float]) -> dict[str, float]:
        left, top, right, bottom = bounds
        return {
            f"{section}.{prefix}_left": AutoCalibrationSession._clamp(left),
            f"{section}.{prefix}_top": AutoCalibrationSession._clamp(top),
            f"{section}.{prefix}_right": AutoCalibrationSession._clamp(right),
            f"{section}.{prefix}_bottom": AutoCalibrationSession._clamp(bottom),
        }

    def observe(self, frame_bgr: np.ndarray) -> None:
        """Inspect one screenshot. Detection failures are treated as no evidence."""
        if (not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3
                or frame_bgr.shape[2] < 3 or frame_bgr.size == 0):
            return
        h, w = frame_bgr.shape[:2]
        if w < 200 or h < 160:
            return
        # Coordinates from different client sizes must never be combined. A
        # resize or DPI-mode transition starts a fresh evidence window so the
        # final normalized boxes are based on one consistent resolution.
        frame_size = (w, h)
        if self._frame_size is not None and self._frame_size != frame_size:
            self._bars.clear()
            self._bites.clear()
            self._meters.clear()
            self._menus.clear()
            self._craft.clear()
        self._frame_size = frame_size
        self.frames += 1
        self.frame_width = w
        self.frame_height = h

        # Reel bar: use the production detector, including its progress-strip
        # witness, so unrelated green HUD bars cannot calibrate the search box.
        try:
            geo = find_bar(frame_bgr, (0, 0), self.cfg.colors,
                           self.cfg.detection, ref_width=w)
            if geo is not None and geo.width >= w * .18 and geo.y1 > geo.y0:
                progress_bottom = (geo.prog.bottom if geo.prog is not None
                                   else geo.y1 + max(3, int(h * .012)))
                if progress_bottom < h:
                    self._bars.append((float(geo.x0), float(geo.x1),
                                       float(geo.y0), float(geo.y1),
                                       float(progress_bottom)))
        except Exception:  # a transient malformed frame must not end the watch
            pass

        # Bite marker: broaden the search to the central game view. The existing
        # shape/hue detector still rejects small pink HUD fragments.
        try:
            from dataclasses import replace
            bite_region = Rect(int(w * .10), int(h * .06),
                               int(w * .80), int(h * .86))
            bite_cfg = replace(
                self.cfg.detection,
                bite_min_area_frac=min(self.cfg.detection.bite_min_area_frac, .00035),
                bite_max_dim_frac=min(self.cfg.detection.bite_max_dim_frac, .030),
            )
            marker = find_bite_marker(
                frame_bgr[bite_region.top:bite_region.bottom,
                          bite_region.left:bite_region.right],
                self.cfg.colors, bite_cfg, (bite_region.left, bite_region.top))
            if marker is not None:
                cx, cy = marker.cx, marker.cy
                if .12 * w < cx < .88 * w and .08 * h < cy < .90 * h:
                    self._bites.append((float(marker.x), float(marker.y),
                                        float(marker.x + marker.w),
                                        float(marker.y + marker.h)))
        except Exception:
            pass

        # Cast meter: find the distinctive tall, narrow green charge indicator.
        # Health/energy bars are wide and therefore fail the shape test.
        try:
            b, g, r = cv2.split(frame_bgr[:, :, :3])
            mask = ((g > 150) & (g > b.astype(np.int16) + 80)
                    & (g > r.astype(np.int16) + 80)).astype(np.uint8)
            count, _labels, stats, _centres = cv2.connectedComponentsWithStats(mask, 8)
            for x, y, bw, bh, area in stats[1:]:
                aspect = bh / max(1, bw)
                if (bw >= 2 and bw <= max(12, int(w * .025))
                        and int(h * .035) <= bh <= int(h * .30)
                        and aspect >= 2.5
                        and area >= max(35, int(w * h * .00008))
                        and .15 * w <= x + bw / 2 <= .85 * w
                        and .12 * h <= y + bh / 2 <= .92 * h):
                    self._meters.append((int(x), int(y), int(x + bw), int(y + bh)))
        except Exception:
            pass

        # Fisherman menu: the existing layout-aware detector returns rows only
        # when it can prove a coherent menu. We do not guess menu row positions.
        try:
            roi = Rect(0, 0, w, h)
            rows = menu_rows_for_layout(frame_bgr, roi, self.layout)
            if len(rows) in (2, 3, 4):
                ys = sorted(float(point[1]) for point in rows)
                xs = [float(point[0]) for point in rows]
                gaps = [b - a for a, b in zip(ys, ys[1:])]
                if gaps and min(gaps) >= h * .025 and max(gaps) <= h * .40:
                    self._menus.append((min(xs), min(ys), max(xs), max(ys)))
        except Exception:
            pass

        # Craft action: require the same structural cue as the production shop
        # state check, then record the compact yellow button's connected bounds.
        try:
            lower_y = int(h * .38)
            lower = frame_bgr[lower_y:, :, :]
            if craft_window_open(lower, min_w_frac=.10, c=self.cfg.colors):
                mask = craft_button_mask(lower, self.cfg.colors).astype(np.uint8)
                count, _labels, stats, _centres = cv2.connectedComponentsWithStats(mask, 8)
                candidates = []
                for x, y, bw, bh, area in stats[1:]:
                    ratio = bw / max(1, bh)
                    if (bw >= w * .10 and bh >= h * .012
                            and 1.5 <= ratio <= 8.0
                            and area >= bw * bh * .20
                            and x > 0 and x + bw < w):
                        candidates.append((int(x), int(y + lower_y),
                                           int(x + bw), int(y + lower_y + bh)))
                if candidates:
                    x0, y0, x1, y1 = max(
                        candidates, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
                    self._craft.append((x0, y0, x1, y1))
        except Exception:
            pass

    def finish(self) -> AutoCalibrationReport:
        """Return only well-supported proposals; never mutates the supplied config."""
        updates: dict[str, Any] = {}
        counts: dict[str, int] = {}
        if not self.frames:
            return AutoCalibrationReport(updates, counts, self.frames)

        # Robust median geometry prevents one animation frame from changing the
        # box. Bounds include margins so the next UI animation is not clipped.
        if len(self._bars) >= self.MIN_BAR:
            x0, x1, y0, y1, pbot = (
                median([row[i] for row in self._bars]) for i in range(5))
            w = max(1, int(self._frame_width))
            h = max(1, int(self._frame_height))
            mx, my = max(12, w * .035), max(8, h * .025)
            bar = (self._clamp((x0 - mx) / w),
                   self._clamp((y0 - my) / h),
                   self._clamp((x1 + mx) / w),
                   self._clamp((pbot + my) / h))
            if bar[2] - bar[0] >= .18 and bar[3] > bar[1]:
                updates.update(self._box_fields("detection", "bar_search", bar))
                counts["reel bar"] = len(self._bars)

            if len(self._bars) >= self.MIN_ZONE_TRACK:
                zx, zy = max(6, w * .012), max(5, h * .012)
                zone = (self._clamp((x0 - zx) / w),
                        self._clamp((y0 - zy) / h),
                        self._clamp((x1 + zx) / w),
                        self._clamp((pbot + zy) / h))
                if zone[2] - zone[0] >= .18 and zone[3] > zone[1]:
                    updates.update(self._box_fields("detection", "zone_track", zone))
                    updates["detection.zone_track_on"] = True
                    counts["tight reel track"] = len(self._bars)

        if len(self._bites) >= self.MIN_BITE:
            w = max(1, int(self._frame_width))
            h = max(1, int(self._frame_height))
            cx = median([(x0 + x1) / 2 for x0, _y0, x1, _y1 in self._bites])
            cy = median([(y0 + y1) / 2 for _x0, y0, _x1, y1 in self._bites])
            # The bite marker shifts with the avatar/camera, so keep a generous
            # centre window rather than tightly framing one captured frame.
            width = max(.44 * w, (max(v[2] for v in self._bites)
                                  - min(v[0] for v in self._bites)) + .20 * w)
            height = max(.44 * h, (max(v[3] for v in self._bites)
                                   - min(v[1] for v in self._bites)) + .20 * h)
            width, height = min(.82 * w, width), min(.82 * h, height)
            left = min(max(0.0, cx - width / 2), w - width)
            top = min(max(0.0, cy - height / 2), h - height)
            updates.update(self._box_fields(
                "detection", "bite",
                (left / w, top / h, (left + width) / w, (top + height) / h)))
            counts["bite marker"] = len(self._bites)

        if len(self._meters) >= self.MIN_METER:
            w = max(1, int(self._frame_width))
            h = max(1, int(self._frame_height))
            # It moves around the character between casts. The generated band
            # is deliberately broad and retains margin around all observed hits.
            x0 = min(row[0] for row in self._meters)
            y0 = min(row[1] for row in self._meters)
            x1 = max(row[2] for row in self._meters)
            y1 = max(row[3] for row in self._meters)
            width, height = max(.56 * w, x1 - x0 + .24 * w), max(.50 * h, y1 - y0 + .22 * h)
            width, height = min(.90 * w, width), min(.88 * h, height)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            left = min(max(0.0, cx - width / 2), w - width)
            top = min(max(0.0, cy - height / 2), h - height)
            updates.update(self._box_fields(
                "detection", "meter",
                (left / w, top / h, (left + width) / w, (top + height) / h)))
            counts["cast meter"] = len(self._meters)

        if len(self._menus) >= self.MIN_MENU:
            w = max(1, int(self._frame_width))
            h = max(1, int(self._frame_height))
            x0 = median([row[0] for row in self._menus])
            y0 = median([row[1] for row in self._menus])
            x1 = median([row[2] for row in self._menus])
            y1 = median([row[3] for row in self._menus])
            mw = max(.30 * w, (x1 - x0) + .22 * w)
            mh = max(.18 * h, (y1 - y0) + .18 * h)
            mw, mh = min(.90 * w, mw), min(.80 * h, mh)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            left = min(max(0.0, cx - mw / 2), w - mw)
            top = min(max(0.0, cy - mh / 2), h - mh)
            updates.update(self._box_fields(
                "shop", "menu",
                (left / w, top / h, (left + mw) / w, (top + mh) / h)))
            counts["Fisherman menu"] = len(self._menus)

        if len(self._craft) >= self.MIN_CRAFT:
            w = max(1, int(self._frame_width))
            h = max(1, int(self._frame_height))
            x0 = median([row[0] for row in self._craft])
            y0 = median([row[1] for row in self._craft])
            x1 = median([row[2] for row in self._craft])
            y1 = median([row[3] for row in self._craft])
            mx = max(8, (x1 - x0) * .22)
            my = max(6, (y1 - y0) * .45)
            left, top = max(0.0, x0 - mx), max(0.0, y0 - my)
            right, bottom = min(float(w), x1 + mx), min(float(h), y1 + my)
            updates.update(self._box_fields(
                "shop", "craft_btn",
                (left / w, top / h, right / w, bottom / h)))
            updates["shop.craft_button"] = (
                self._clamp((x0 + x1) / 2 / w),
                self._clamp((y0 + y1) / 2 / h),
            )
            counts["Craft button"] = len(self._craft)

        return AutoCalibrationReport(updates, counts, self.frames)

    @property
    def _frame_width(self) -> int:
        return getattr(self, "frame_width", 0) or 1

    @_frame_width.setter
    def _frame_width(self, value: int) -> None:
        self.frame_width = int(value)

    @property
    def _frame_height(self) -> int:
        return getattr(self, "frame_height", 0) or 1

    @_frame_height.setter
    def _frame_height(self, value: int) -> None:
        self.frame_height = int(value)
