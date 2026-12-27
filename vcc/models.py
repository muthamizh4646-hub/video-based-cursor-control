"""Domain models and enums for Video-Based Cursor Control."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Optional


class TrackingMode(str, Enum):
    HAND = "hand"
    HEAD = "head"


class CursorAction(str, Enum):
    IDLE = "IDLE"
    MOVE = "MOVE"
    LEFT_CLICK = "LEFT_CLICK"
    RIGHT_CLICK = "RIGHT_CLICK"
    SCROLL_UP = "SCROLL_UP"
    SCROLL_DOWN = "SCROLL_DOWN"
    PAUSED = "PAUSED"


@dataclass
class PointerObservation:
    """Raw per-frame CV detection result."""

    timestamp: float
    detected: bool
    mode: TrackingMode
    pointer_xy: Optional[tuple[int, int]] = None  # Frame pixel coords
    norm_xy: Optional[tuple[float, float]] = None   # Normalized [0..1] in ROI
    bbox: Optional[tuple[int, int, int, int]] = None
    contour_points: list[tuple[int, int]] = field(default_factory=list)
    gesture_hint: CursorAction = CursorAction.IDLE
    confidence: float = 0.0
    eyes_open: bool = True


@dataclass
class CursorTelemetry:
    """Smoothed cursor state, screen coordinates, and action telemetry."""

    timestamp: float
    mode: TrackingMode
    action: CursorAction
    detected: bool
    screen_x: int
    screen_y: int
    screen_width: int
    screen_height: int
    norm_x: float
    norm_y: float
    fps: float
    click_count: int
    os_mouse_enabled: bool
    paused: bool

    def to_dict(self) -> dict:
        data = asdict(self)
        data["mode"] = self.mode.value
        data["action"] = self.action.value
        return data
