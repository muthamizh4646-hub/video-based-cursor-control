"""OpenCV HUD overlay renderer for Video-Based Cursor Control."""

from __future__ import annotations

import cv2
import numpy as np

from vcc.config import CursorConfig
from vcc.models import CursorAction, CursorTelemetry, PointerObservation

ACTION_COLORS = {
    CursorAction.MOVE: (248, 189, 56),        # Cyan (BGR)
    CursorAction.LEFT_CLICK: (94, 197, 34),   # Green (BGR)
    CursorAction.RIGHT_CLICK: (11, 158, 245), # Amber (BGR)
    CursorAction.SCROLL_UP: (247, 85, 168),   # Purple (BGR)
    CursorAction.SCROLL_DOWN: (247, 85, 168), # Purple (BGR)
    CursorAction.IDLE: (184, 163, 148),       # Slate (BGR)
    CursorAction.PAUSED: (68, 68, 239),       # Red (BGR)
}


def draw_cursor_hud(
    frame: np.ndarray,
    obs: PointerObservation,
    telemetry: CursorTelemetry,
    config: CursorConfig,
) -> np.ndarray:
    """Annotate frame with interaction ROI, tracked pointer, and telemetry bar."""
    out = frame.copy()
    h, w = out.shape[:2]
    color = ACTION_COLORS.get(telemetry.action, (200, 200, 200))

    # Draw interaction ROI box
    rx1, ry1 = int(config.roi_left * w), int(config.roi_top * h)
    rx2, ry2 = int(config.roi_right * w), int(config.roi_bottom * h)
    cv2.rectangle(out, (rx1, ry1), (rx2, ry2), (70, 90, 120), 1)

    if obs.detected:
        if obs.contour_points:
            pts = np.array(obs.contour_points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)
        if obs.bbox is not None:
            bx, by, bw, bh = obs.bbox
            cv2.rectangle(out, (bx, by), (bx + bw, by + bh), color, 2)
        if obs.pointer_xy is not None:
            px, py = obs.pointer_xy
            cv2.circle(out, (px, py), 10, color, 2)
            cv2.circle(out, (px, py), 4, (255, 255, 255), -1)

    # Top status bar
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 48), (15, 20, 30), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)

    cv2.putText(
        out,
        f"MODE: {telemetry.mode.value.upper()} | ACTION: {telemetry.action.value}",
        (12, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )
    os_lbl = "OS MOUSE: ON" if telemetry.os_mouse_enabled else "OS MOUSE: PREVIEW"
    cv2.putText(
        out,
        f"CURSOR: ({telemetry.screen_x}, {telemetry.screen_y}) | CLICKS: {telemetry.click_count} | {os_lbl} | FPS: {telemetry.fps:.1f}",
        (12, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (220, 228, 240),
        1,
        cv2.LINE_AA,
    )
    return out
