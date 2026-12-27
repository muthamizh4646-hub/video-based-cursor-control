"""Cursor smoothing, dwell-click logic, and Windows OS mouse execution."""

from __future__ import annotations

from collections import deque
import ctypes
import math
import sys
from typing import Optional

from vcc.config import CursorConfig
from vcc.models import CursorAction, CursorTelemetry, PointerObservation, TrackingMode

# Windows mouse_event flags
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010
_MOUSEEVENTF_WHEEL = 0x0800


class OSMouseDriver:
    """Thin wrapper around Windows user32 mouse APIs with safe fallback."""

    def __init__(self) -> None:
        self._user32 = ctypes.windll.user32 if sys.platform == "win32" else None
        self.screen_width, self.screen_height = self._query_screen_size()

    def _query_screen_size(self) -> tuple[int, int]:
        if self._user32 is not None:
            try:
                w = int(self._user32.GetSystemMetrics(0))
                h = int(self._user32.GetSystemMetrics(1))
                if w > 0 and h > 0:
                    return w, h
            except Exception:
                pass
        return 1920, 1080

    def move(self, x: int, y: int) -> None:
        if self._user32 is not None:
            self._user32.SetCursorPos(int(x), int(y))

    def left_click(self) -> None:
        if self._user32 is not None:
            self._user32.mouse_event(_MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
            self._user32.mouse_event(_MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

    def right_click(self) -> None:
        if self._user32 is not None:
            self._user32.mouse_event(_MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
            self._user32.mouse_event(_MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)

    def scroll(self, delta: int) -> None:
        if self._user32 is not None:
            self._user32.mouse_event(_MOUSEEVENTF_WHEEL, 0, 0, int(delta), 0)


class CursorController:
    """Smooths pointer coordinates, detects click/dwell actions, and drives OSMouseDriver."""

    def __init__(
        self,
        config: Optional[CursorConfig] = None,
        mouse: Optional[OSMouseDriver] = None,
    ) -> None:
        self.config = config or CursorConfig()
        self.mouse = mouse or OSMouseDriver()
        self.paused = False

        self._smooth_x: float = self.mouse.screen_width / 2.0
        self._smooth_y: float = self.mouse.screen_height / 2.0
        self._initialized = False

        self._last_click_time: float = 0.0
        self._last_scroll_time: float = 0.0
        self._dwell_anchor: Optional[tuple[float, float, float]] = None  # (x, y, start_ts)
        self._click_count: int = 0
        self._frame_times: deque[float] = deque(maxlen=30)

    def reset(self) -> None:
        self._initialized = False
        self._dwell_anchor = None
        self._last_scroll_time = 0.0
        self._frame_times.clear()

    def update(self, obs: PointerObservation) -> CursorTelemetry:
        ts = obs.timestamp
        self._frame_times.append(ts)
        fps = self._compute_fps()

        sw, sh = self.mouse.screen_width, self.mouse.screen_height

        if self.paused:
            return CursorTelemetry(
                timestamp=ts,
                mode=obs.mode,
                action=CursorAction.PAUSED,
                detected=obs.detected,
                screen_x=int(self._smooth_x),
                screen_y=int(self._smooth_y),
                screen_width=sw,
                screen_height=sh,
                norm_x=round(self._smooth_x / max(sw, 1), 3),
                norm_y=round(self._smooth_y / max(sh, 1), 3),
                fps=round(fps, 1),
                click_count=self._click_count,
                os_mouse_enabled=self.config.enable_os_mouse,
                paused=True,
            )

        if not obs.detected or obs.norm_xy is None:
            self._dwell_anchor = None
            return CursorTelemetry(
                timestamp=ts,
                mode=obs.mode,
                action=CursorAction.IDLE,
                detected=False,
                screen_x=int(self._smooth_x),
                screen_y=int(self._smooth_y),
                screen_width=sw,
                screen_height=sh,
                norm_x=round(self._smooth_x / max(sw, 1), 3),
                norm_y=round(self._smooth_y / max(sh, 1), 3),
                fps=round(fps, 1),
                click_count=self._click_count,
                os_mouse_enabled=self.config.enable_os_mouse,
                paused=False,
            )

        target_x = obs.norm_xy[0] * (sw - 1)
        target_y = obs.norm_xy[1] * (sh - 1)

        if not self._initialized:
            self._smooth_x, self._smooth_y = target_x, target_y
            self._initialized = True
        else:
            dx = target_x - self._smooth_x
            dy = target_y - self._smooth_y
            dist = math.hypot(dx, dy)
            if dist >= self.config.deadzone_px:
                alpha = max(0.05, min(1.0, self.config.smoothing_alpha))
                self._smooth_x += alpha * dx
                self._smooth_y += alpha * dy

        sx = int(round(max(0.0, min(sw - 1, self._smooth_x))))
        sy = int(round(max(0.0, min(sh - 1, self._smooth_y))))

        action = CursorAction.MOVE
        if self.config.enable_os_mouse:
            self.mouse.move(sx, sy)

        # Check gesture click, scroll, or dwell click
        cooldown_ok = (ts - self._last_click_time) >= self.config.click_cooldown_seconds
        scroll_cooldown_ok = (ts - self._last_scroll_time) >= max(0.15, self.config.click_cooldown_seconds * 0.4)
        if obs.gesture_hint == CursorAction.LEFT_CLICK and cooldown_ok:
            action = CursorAction.LEFT_CLICK
            self._trigger_click(ts, right=False)
        elif obs.gesture_hint == CursorAction.RIGHT_CLICK and cooldown_ok:
            action = CursorAction.RIGHT_CLICK
            self._trigger_click(ts, right=True)
        elif obs.gesture_hint in (CursorAction.SCROLL_UP, CursorAction.SCROLL_DOWN) and scroll_cooldown_ok:
            action = obs.gesture_hint
            self._trigger_scroll(ts, up=(obs.gesture_hint == CursorAction.SCROLL_UP))
        elif self.config.dwell_click_seconds > 0:
            if self._dwell_anchor is None:
                self._dwell_anchor = (self._smooth_x, self._smooth_y, ts)
            else:
                ax, ay, start_ts = self._dwell_anchor
                if math.hypot(self._smooth_x - ax, self._smooth_y - ay) <= self.config.dwell_radius_px:
                    if (ts - start_ts) >= self.config.dwell_click_seconds and cooldown_ok:
                        action = CursorAction.LEFT_CLICK
                        self._trigger_click(ts, right=False)
                        self._dwell_anchor = (self._smooth_x, self._smooth_y, ts)
                else:
                    self._dwell_anchor = (self._smooth_x, self._smooth_y, ts)

        return CursorTelemetry(
            timestamp=ts,
            mode=obs.mode,
            action=action,
            detected=True,
            screen_x=sx,
            screen_y=sy,
            screen_width=sw,
            screen_height=sh,
            norm_x=round(sx / max(sw - 1, 1), 3),
            norm_y=round(sy / max(sh - 1, 1), 3),
            fps=round(fps, 1),
            click_count=self._click_count,
            os_mouse_enabled=self.config.enable_os_mouse,
            paused=False,
        )

    def _trigger_click(self, ts: float, right: bool = False) -> None:
        self._last_click_time = ts
        self._click_count += 1
        if self.config.enable_os_mouse:
            if right:
                self.mouse.right_click()
            else:
                self.mouse.left_click()

    def _trigger_scroll(self, ts: float, up: bool = True) -> None:
        self._last_scroll_time = ts
        if self.config.enable_os_mouse:
            delta = self.config.scroll_step if up else -self.config.scroll_step
            self.mouse.scroll(delta)

    def _compute_fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        elapsed = self._frame_times[-1] - self._frame_times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._frame_times) - 1) / elapsed
