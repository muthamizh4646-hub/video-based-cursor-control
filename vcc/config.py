"""Configuration dataclass for Video-Based Cursor Control."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class CursorConfig:
    """Runtime settings for video tracking, smoothing, and mouse control."""

    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 25

    # Active tracking mode: "hand" or "head"
    tracking_mode: str = "hand"

    # Normalized interaction ROI inside camera frame [0..1]
    roi_left: float = 0.15
    roi_right: float = 0.85
    roi_top: float = 0.15
    roi_bottom: float = 0.85

    # Cursor smoothing & sensitivity
    smoothing_alpha: float = 0.35      # 0.05 (very smooth) .. 1.0 (raw)
    deadzone_px: float = 3.0           # Ignore jitter smaller than this
    sensitivity: float = 1.25          # Gain around ROI center
    mirror_x: bool = True              # Mirror horizontal movement for natural webcam feel

    # Click & gesture thresholds
    click_cooldown_seconds: float = 0.65
    dwell_click_seconds: float = 1.1   # Hold pointer steady to dwell-click (0 disables)
    dwell_radius_px: float = 14.0
    scroll_step: int = 120

    # OS mouse control (disabled by default in web preview for safety)
    enable_os_mouse: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def update(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            if hasattr(self, key):
                expected = type(getattr(self, key))
                if expected is bool and isinstance(value, str):
                    setattr(self, key, value.lower() in {"1", "true", "yes", "on"})
                else:
                    setattr(self, key, expected(value))
