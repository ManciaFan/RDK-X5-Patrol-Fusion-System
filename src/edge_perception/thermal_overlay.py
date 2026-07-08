"""热成像显示、融合调参和 person 红外确认。"""

from __future__ import annotations

import json
import math
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import numpy as np


DEFAULT_RUNTIME_CONFIG = {
    "dx": 0,
    "dy": 0,
    "scale": 1.0,
    "alpha": 0.35,
    "show_crosshair": False,
    "show_debug_boxes": False,
    "thermal_confirm_threshold": 0.55,
}


class ThermalOverlayManager:
    def __init__(
        self,
        config: dict[str, Any],
        runtime_config_path: Optional[Path] = None,
        draw_debug_only_when_panel_open: bool = False,
    ):
        self._lock = threading.RLock()
        self.enabled = bool(config.get("enable_thermal_overlay", False))
        self.overlay_show = bool(config.get("thermal_overlay_show", True))
        self.fail_silent = bool(config.get("thermal_fail_silent", True))
        self.registration_mode = str(
            config.get("thermal_registration_mode", "translation_only")
        )
        self.translation_path = Path(
            str(
                config.get(
                    "thermal_translation_path",
                    "thermal_rgb_translation.json",
                )
            )
        ).expanduser()
        self.runtime_config_path = (
            Path(runtime_config_path).expanduser()
            if runtime_config_path is not None
            else None
        )
        self._fallback_dx = int(config.get("thermal_shift_dx", 0))
        self._fallback_dy = int(config.get("thermal_shift_dy", 0))
        self._fallback_alpha = float(
            config.get("thermal_overlay_alpha", 0.35)
        )

        self.dx = self._fallback_dx
        self.dy = self._fallback_dy
        self.scale = 1.0
        self.alpha = self._fallback_alpha
        self.show_crosshair = False
        self.show_debug_boxes = False
        self.debug_panel_open = False
        self.draw_debug_only_when_panel_open = bool(
            draw_debug_only_when_panel_open
        )
        self.thermal_confirm_threshold = 0.55

        self._translation_loaded = False
        self._runtime_config_loaded = False
        self._loaded_at = ""
        self._error_message = ""
        self.reload_translation()
        self.load_runtime_config(create_if_missing=True)

    @staticmethod
    def _log(message: str) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{now}] [ThermalOverlay] {message}", flush=True)

    @staticmethod
    def _normalize_basic(
        dx: Any,
        dy: Any,
        alpha: Any,
    ) -> tuple[int, int, float]:
        shift_x = int(round(float(dx)))
        shift_y = int(round(float(dy)))
        overlay_alpha = float(alpha)
        if not -400 <= shift_x <= 400:
            raise ValueError("thermal_shift_dx must be between -400 and 400")
        if not -400 <= shift_y <= 400:
            raise ValueError("thermal_shift_dy must be between -400 and 400")
        if not math.isfinite(overlay_alpha) or not 0.0 <= overlay_alpha <= 1.0:
            raise ValueError("thermal_overlay_alpha must be between 0 and 1")
        return shift_x, shift_y, overlay_alpha

    @staticmethod
    def _normalize_runtime(
        updates: dict[str, Any],
        current: dict[str, Any],
    ) -> dict[str, Any]:
        merged = dict(current)
        for key, value in updates.items():
            if key in ("thermal_shift_dx", "dx"):
                merged["dx"] = value
            elif key in ("thermal_shift_dy", "dy"):
                merged["dy"] = value
            elif key in ("thermal_overlay_alpha", "alpha"):
                merged["alpha"] = value
            elif key in (
                "scale",
                "show_crosshair",
                "show_debug_boxes",
                "debug_panel_open",
                "thermal_confirm_threshold",
                "enable_thermal_overlay",
            ):
                merged[key] = value
            else:
                raise ValueError(f"unsupported thermal config: {key}")

        dx = int(round(float(merged["dx"])))
        dy = int(round(float(merged["dy"])))
        scale = float(merged["scale"])
        alpha = float(merged["alpha"])
        threshold = float(merged["thermal_confirm_threshold"])
        if not -400 <= dx <= 400:
            raise ValueError("dx must be between -400 and 400")
        if not -400 <= dy <= 400:
            raise ValueError("dy must be between -400 and 400")
        if not math.isfinite(scale) or not 0.2 <= scale <= 3.0:
            raise ValueError("scale must be between 0.2 and 3.0")
        if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("thermal_confirm_threshold must be between 0 and 1")
        return {
            "dx": dx,
            "dy": dy,
            "scale": round(scale, 3),
            "alpha": round(alpha, 3),
            "show_crosshair": bool(merged.get("show_crosshair")),
            "show_debug_boxes": bool(merged.get("show_debug_boxes")),
            "debug_panel_open": bool(merged.get("debug_panel_open")),
            "thermal_confirm_threshold": round(threshold, 3),
            "enable_thermal_overlay": bool(
                merged.get("enable_thermal_overlay", True)
            ),
        }

    def reload_translation(self) -> dict[str, Any]:
        try:
            with self.translation_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if not isinstance(data, dict):
                raise ValueError("translation result must be a JSON object")
            if data.get("ok") is False:
                raise ValueError("translation result is marked invalid")
            if data.get("mode", "translation_only") != "translation_only":
                raise ValueError("translation result mode is not translation_only")
            alpha = data.get(
                "overlay_alpha",
                data.get("alpha", self.alpha),
            )
            dx, dy, alpha = self._normalize_basic(
                data.get("dx"),
                data.get("dy"),
                alpha,
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            with self._lock:
                self.dx = self._fallback_dx
                self.dy = self._fallback_dy
                self.alpha = self._fallback_alpha
                self._translation_loaded = False
                self._loaded_at = ""
                self._error_message = str(exc)
            self._log(
                f"平移文件不可用，使用配置回退 dx={self.dx}, "
                f"dy={self.dy}, alpha={self.alpha:.2f}：{exc}"
            )
            return self.get_status()

        with self._lock:
            self.dx = dx
            self.dy = dy
            self.alpha = alpha
            self._translation_loaded = True
            self._loaded_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self._error_message = ""
        self._log(
            f"平移参数加载成功：dx={dx}, dy={dy}, alpha={alpha:.2f}"
        )
        return self.get_status()

    def load_runtime_config(self, create_if_missing: bool = False) -> dict[str, Any]:
        if self.runtime_config_path is None:
            return self.get_status()
        defaults = {
            **DEFAULT_RUNTIME_CONFIG,
            "dx": self.dx,
            "dy": self.dy,
            "alpha": self.alpha,
            "enable_thermal_overlay": self.enabled,
        }
        try:
            with self.runtime_config_path.open("r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if not isinstance(loaded, dict):
                raise ValueError("thermal overlay config must be a JSON object")
            normalized = self._normalize_runtime(loaded, defaults)
        except FileNotFoundError:
            normalized = self._normalize_runtime({}, defaults)
            if create_if_missing:
                self._write_runtime_config(normalized)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            normalized = self._normalize_runtime({}, defaults)
            with self._lock:
                self._error_message = (
                    f"{self._error_message}; runtime config error: {exc}"
                ).strip("; ")
            self._log(f"融合调试配置不可用，使用默认值：{exc}")

        with self._lock:
            self.dx = normalized["dx"]
            self.dy = normalized["dy"]
            self.scale = normalized["scale"]
            self.alpha = normalized["alpha"]
            self.show_crosshair = normalized["show_crosshair"]
            self.show_debug_boxes = normalized["show_debug_boxes"]
            self.debug_panel_open = normalized["debug_panel_open"]
            self.thermal_confirm_threshold = normalized[
                "thermal_confirm_threshold"
            ]
            self.enabled = normalized["enable_thermal_overlay"]
            self._runtime_config_loaded = True
        return self.get_status()

    def _write_runtime_config(self, config: dict[str, Any]) -> None:
        if self.runtime_config_path is None:
            return
        self.runtime_config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.runtime_config_path.with_suffix(".tmp")
        payload = {
            "dx": config["dx"],
            "dy": config["dy"],
            "scale": config["scale"],
            "alpha": config["alpha"],
            "show_crosshair": config["show_crosshair"],
            "show_debug_boxes": config["show_debug_boxes"],
            "thermal_confirm_threshold": config["thermal_confirm_threshold"],
        }
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        tmp_path.replace(self.runtime_config_path)

    def update_runtime_config(
        self,
        updates: dict[str, Any],
        persist: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            current = self.get_config()
            current["enable_thermal_overlay"] = self.enabled
        normalized = self._normalize_runtime(updates, current)
        with self._lock:
            self.dx = normalized["dx"]
            self.dy = normalized["dy"]
            self.scale = normalized["scale"]
            self.alpha = normalized["alpha"]
            self.show_crosshair = normalized["show_crosshair"]
            self.show_debug_boxes = normalized["show_debug_boxes"]
            self.debug_panel_open = normalized["debug_panel_open"]
            self.thermal_confirm_threshold = normalized[
                "thermal_confirm_threshold"
            ]
            self.enabled = normalized["enable_thermal_overlay"]
        if persist:
            self._write_runtime_config(normalized)
        return self.get_status()

    def reset_runtime_config(self, persist: bool = False) -> dict[str, Any]:
        defaults = {
            **DEFAULT_RUNTIME_CONFIG,
            "dx": self._fallback_dx,
            "dy": self._fallback_dy,
            "alpha": self._fallback_alpha,
            "enable_thermal_overlay": self.enabled,
        }
        return self.update_runtime_config(defaults, persist=persist)

    def set_enabled(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            self.enabled = bool(enabled)
        return self.get_status()

    def set_debug_panel_open(self, open_state: bool) -> dict[str, Any]:
        with self._lock:
            self.debug_panel_open = bool(open_state)
        return self.get_status()

    @staticmethod
    def _fit_center_crop(frame, width: int, height: int):
        source_height, source_width = frame.shape[:2]
        if source_width <= 0 or source_height <= 0:
            raise ValueError("thermal frame has invalid size")
        scale = max(width / source_width, height / source_height)
        resized_width = max(width, int(round(source_width * scale)))
        resized_height = max(height, int(round(source_height * scale)))
        resized = cv2.resize(
            frame,
            (resized_width, resized_height),
            interpolation=(
                cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            ),
        )
        x0 = (resized_width - width) // 2
        y0 = (resized_height - height) // 2
        return resized[y0:y0 + height, x0:x0 + width].copy()

    @staticmethod
    def _scale_around_center(frame, scale: float):
        if frame is None or abs(scale - 1.0) < 1e-3:
            return frame
        height, width = frame.shape[:2]
        scaled_width = max(1, int(round(width * scale)))
        scaled_height = max(1, int(round(height * scale)))
        resized = cv2.resize(
            frame,
            (scaled_width, scaled_height),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )
        if scale >= 1.0:
            x0 = max(0, (scaled_width - width) // 2)
            y0 = max(0, (scaled_height - height) // 2)
            return resized[y0:y0 + height, x0:x0 + width].copy()

        canvas = np.zeros_like(frame)
        x0 = (width - scaled_width) // 2
        y0 = (height - scaled_height) // 2
        canvas[y0:y0 + scaled_height, x0:x0 + scaled_width] = resized
        return canvas

    def apply_translation(
        self,
        thermal_frame,
        target_width: int,
        target_height: int,
    ):
        if thermal_frame is None:
            return None
        prepared = self._fit_center_crop(
            thermal_frame,
            int(target_width),
            int(target_height),
        )
        with self._lock:
            dx = self.dx
            dy = self.dy
            scale = self.scale
        prepared = self._scale_around_center(prepared, scale)
        matrix = np.asarray(
            [[1.0, 0.0, dx], [0.0, 1.0, dy]],
            dtype=np.float32,
        )
        return cv2.warpAffine(
            prepared,
            matrix,
            (int(target_width), int(target_height)),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    def draw_debug_guides(self, frame):
        if frame is None:
            return None
        with self._lock:
            show_crosshair = self.show_crosshair and (
                not self.draw_debug_only_when_panel_open
                or self.debug_panel_open
            )
        if not show_crosshair:
            return frame
        output = frame.copy()
        height, width = output.shape[:2]
        color = (0, 255, 255)
        cv2.line(output, (width // 2, 0), (width // 2, height - 1), color, 1)
        cv2.line(output, (0, height // 2), (width - 1, height // 2), color, 1)
        return output

    def render_thermal_view(
        self,
        thermal_frame,
        target_width: int,
        target_height: int,
    ):
        shifted = self.apply_translation(
            thermal_frame,
            target_width,
            target_height,
        )
        return self.draw_debug_guides(shifted)

    def blend(self, rgb_frame, thermal_frame):
        if rgb_frame is None or thermal_frame is None:
            return rgb_frame
        with self._lock:
            active = self.enabled and self.overlay_show
            alpha = self.alpha
        if not active:
            return rgb_frame
        try:
            height, width = rgb_frame.shape[:2]
            shifted = self.render_thermal_view(
                thermal_frame,
                width,
                height,
            )
            return cv2.addWeighted(
                rgb_frame,
                1.0 - alpha,
                shifted,
                alpha,
                0,
            )
        except Exception as exc:
            if not self.fail_silent:
                raise
            self._log(f"叠加失败，回退 RGB：{exc}")
            return rgb_frame

    def blend_mapped(self, rgb_frame, mapped_thermal_frame):
        if rgb_frame is None or mapped_thermal_frame is None:
            return rgb_frame
        with self._lock:
            active = self.enabled and self.overlay_show
            alpha = self.alpha
        if not active:
            return rgb_frame
        try:
            return cv2.addWeighted(
                rgb_frame,
                1.0 - alpha,
                mapped_thermal_frame,
                alpha,
                0,
            )
        except Exception as exc:
            if not self.fail_silent:
                raise
            self._log(f"叠加失败，回退 RGB：{exc}")
            return rgb_frame

    def render_display(
        self,
        view_mode: str,
        rgb_frame,
        thermal_frame,
        mapped_thermal_frame=None,
    ):
        if rgb_frame is None:
            return rgb_frame
        mode = str(view_mode or "fusion").lower()
        if mode not in ("visible", "thermal", "fusion"):
            mode = "fusion"
        if mode == "visible" or thermal_frame is None:
            return rgb_frame
        height, width = rgb_frame.shape[:2]
        if mode == "thermal":
            thermal_view = (
                mapped_thermal_frame
                if mapped_thermal_frame is not None
                else self.render_thermal_view(thermal_frame, width, height)
            )
            thermal_view = self.draw_debug_guides(thermal_view)
            return thermal_view if thermal_view is not None else rgb_frame
        if mapped_thermal_frame is not None:
            return self.blend_mapped(rgb_frame, mapped_thermal_frame)
        return self.blend(rgb_frame, thermal_frame)

    def analyze_person_detection(
        self,
        detection: dict[str, Any],
        thermal_frame,
        target_width: int,
        target_height: int,
        source_size: Optional[Tuple[int, int]],
        mapped_thermal_frame=None,
        roi_downsample_width: int = 80,
    ) -> dict[str, Any]:
        status = {
            "thermal_person_confirmed": False,
            "thermal_person_score": 0.0,
            "thermal_status_text": "OFFLINE",
            "thermal_region_mean": None,
            "thermal_region_threshold": self.thermal_confirm_threshold,
        }
        if thermal_frame is None:
            return status
        bbox = detection.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            status["thermal_status_text"] = "NO"
            return status
        default_source_width, default_source_height = source_size or (
            target_width,
            target_height,
        )
        try:
            source_width = int(
                detection.get("source_width", default_source_width)
            )
            source_height = int(
                detection.get("source_height", default_source_height)
            )
            x1, y1, x2, y2 = [float(value) for value in bbox]
        except (TypeError, ValueError):
            status["thermal_status_text"] = "NO"
            return status
        if source_width <= 0 or source_height <= 0 or x2 <= x1 or y2 <= y1:
            status["thermal_status_text"] = "NO"
            return status

        mapped = (
            mapped_thermal_frame
            if mapped_thermal_frame is not None
            else self.apply_translation(thermal_frame, target_width, target_height)
        )
        if mapped is None:
            return status

        scale_x = target_width / source_width
        scale_y = target_height / source_height
        tx1 = max(0, min(target_width - 1, int(round(x1 * scale_x))))
        ty1 = max(0, min(target_height - 1, int(round(y1 * scale_y))))
        tx2 = max(0, min(target_width, int(round(x2 * scale_x))))
        ty2 = max(0, min(target_height, int(round(y2 * scale_y))))
        if tx2 <= tx1 or ty2 <= ty1:
            status["thermal_status_text"] = "NO"
            return status

        region_bgr = mapped[ty1:ty2, tx1:tx2]
        if (
            roi_downsample_width > 0
            and region_bgr.shape[1] > roi_downsample_width
        ):
            scale = roi_downsample_width / float(region_bgr.shape[1])
            resized_height = max(1, int(round(region_bgr.shape[0] * scale)))
            region_bgr = cv2.resize(
                region_bgr,
                (roi_downsample_width, resized_height),
                interpolation=cv2.INTER_AREA,
            )
        region = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
        if region.size == 0:
            status["thermal_status_text"] = "NO"
            return status
        mean_value = float(np.mean(region))
        score = max(0.0, min(1.0, mean_value / 255.0))
        threshold = float(self.thermal_confirm_threshold)
        confirmed = score >= threshold
        status.update(
            {
                "thermal_person_confirmed": confirmed,
                "thermal_person_score": round(score, 3),
                "thermal_status_text": "YES" if confirmed else "NO",
                "thermal_region_mean": round(mean_value, 2),
                "thermal_region_threshold": round(threshold, 3),
            }
        )
        return status

    def get_config(self) -> dict[str, Any]:
        with self._lock:
            return {
                "dx": self.dx,
                "dy": self.dy,
                "scale": self.scale,
                "alpha": self.alpha,
                "show_crosshair": self.show_crosshair,
                "show_debug_boxes": self.show_debug_boxes,
                "debug_panel_open": self.debug_panel_open,
                "thermal_confirm_threshold": self.thermal_confirm_threshold,
            }

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "enable_thermal_overlay": self.enabled,
                "thermal_overlay_show": self.overlay_show,
                "mode": self.registration_mode,
                "dx": self.dx,
                "dy": self.dy,
                "scale": self.scale,
                "alpha": self.alpha,
                "show_crosshair": self.show_crosshair,
                "show_debug_boxes": self.show_debug_boxes,
                "debug_panel_open": self.debug_panel_open,
                "draw_debug_only_when_panel_open": (
                    self.draw_debug_only_when_panel_open
                ),
                "thermal_confirm_threshold": self.thermal_confirm_threshold,
                "runtime_config_path": str(self.runtime_config_path or ""),
                "runtime_config_loaded": self._runtime_config_loaded,
                "translation_loaded": self._translation_loaded,
                "translation_path": str(self.translation_path),
                "loaded_at": self._loaded_at,
                "error_message": self._error_message,
            }
