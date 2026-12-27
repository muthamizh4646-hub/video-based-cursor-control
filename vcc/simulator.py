"""Video sources and synthetic simulator for Video-Based Cursor Control."""

from __future__ import annotations

import math
import time
from typing import Optional

import cv2
import numpy as np

from vcc.models import TrackingMode


SIM_SCENARIOS = ("auto_demo", "move", "click", "idle")


class VideoCursorSimulator:
    """Renders animated hand-pointer or head-pointer frames for testing and demos."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        scenario: str = "auto_demo",
        mode: str = TrackingMode.HAND.value,
    ) -> None:
        self.width = width
        self.height = height
        self.scenario = scenario if scenario in SIM_SCENARIOS else "auto_demo"
        self.mode = mode
        self._start = time.time()

    def set_scenario(self, scenario: str) -> None:
        if scenario in SIM_SCENARIOS:
            self.scenario = scenario

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def _active_mode(self, elapsed: float) -> str:
        if self.scenario != "auto_demo":
            return self.scenario
        phase = int(elapsed // 3.5) % 4
        return ("move", "move", "click", "move")[phase]

    def read_frame(self) -> np.ndarray:
        elapsed = time.time() - self._start
        action_mode = self._active_mode(elapsed)

        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:, :] = (42, 30, 24)

        if action_mode == "idle":
            cv2.putText(
                frame,
                "SIM: IDLE (NO POINTER)",
                (14, self.height - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (180, 160, 150),
                1,
                cv2.LINE_AA,
            )
            return frame

        # Smooth Lissajous trajectory inside ROI
        cx = int(self.width * (0.5 + 0.22 * math.sin(elapsed * 1.4)))
        cy = int(self.height * (0.52 + 0.16 * math.cos(elapsed * 1.1)))

        if self.mode == TrackingMode.HEAD.value:
            self._draw_head(frame, cx, cy, eyes_open=(action_mode != "click"))
        else:
            self._draw_hand(frame, cx, cy, fist=(action_mode == "click"))

        cv2.putText(
            frame,
            f"SIM [{self.mode.upper()}]: {action_mode.upper()}",
            (14, self.height - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (205, 185, 170),
            1,
            cv2.LINE_AA,
        )
        return frame

    @staticmethod
    def _draw_hand(frame: np.ndarray, cx: int, cy: int, fist: bool) -> None:
        # Skin-toned BGR color that cleanly matches YCrCb skin range
        skin = (140, 168, 215)
        outline = (110, 135, 180)
        if fist:
            # Compact closed fist (high solidity -> LEFT_CLICK)
            cv2.circle(frame, (cx, cy), 48, skin, -1)
            cv2.circle(frame, (cx, cy), 48, outline, 2)
        else:
            # Open palm + extended fingers (low solidity -> MOVE)
            cv2.ellipse(frame, (cx, cy + 32), (38, 42), 0, 0, 360, skin, -1)
            # Index finger (tallest)
            cv2.rectangle(frame, (cx - 10, cy - 95), (cx + 8, cy + 8), skin, -1)
            cv2.circle(frame, (cx - 1, cy - 95), 9, skin, -1)
            # Middle & thumb spread out to create deep hull concavities
            cv2.rectangle(frame, (cx + 18, cy - 58), (cx + 34, cy + 16), skin, -1)
            cv2.rectangle(frame, (cx - 56, cy - 18), (cx - 32, cy + 32), skin, -1)

    @staticmethod
    def _draw_head(frame: np.ndarray, cx: int, cy: int, eyes_open: bool) -> None:
        face_w, face_h = 92, 118
        cv2.ellipse(frame, (cx, cy), (face_w, face_h), 0, 0, 360, (158, 178, 212), -1)
        cv2.ellipse(frame, (cx, cy - 48), (face_w - 4, 54), 0, 180, 360, (38, 36, 42), -1)

        eye_y = cy - 18
        for ex in (cx - 34, cx + 34):
            cv2.line(frame, (ex - 18, eye_y - 16), (ex + 18, eye_y - 16), (35, 32, 36), 4)
            if eyes_open:
                cv2.ellipse(frame, (ex, eye_y), (16, 10), 0, 0, 360, (244, 246, 250), -1)
                cv2.circle(frame, (ex, eye_y), 6, (42, 38, 34), -1)
            else:
                cv2.ellipse(frame, (ex, eye_y), (16, 9), 0, 0, 360, (125, 138, 168), -1)
                cv2.line(frame, (ex - 16, eye_y + 2), (ex + 16, eye_y + 2), (45, 40, 42), 4)

        cv2.line(frame, (cx, eye_y + 6), (cx, cy + 18), (128, 145, 178), 4)
        cv2.ellipse(frame, (cx, cy + 52), (20, 6), 0, 0, 180, (95, 85, 118), 3)


class VideoSource:
    """Unified frame source for webcam, video file, or synthetic simulator."""

    def __init__(
        self,
        source: str = "sim:auto_demo",
        width: int = 640,
        height: int = 480,
        mode: str = TrackingMode.HAND.value,
    ) -> None:
        self.width = width
        self.height = height
        self.mode = mode
        self.source_spec = source
        self._cap: Optional[cv2.VideoCapture] = None
        self._sim: Optional[VideoCursorSimulator] = None
        self.open(source)

    def open(self, source: str) -> None:
        self.release()
        self.source_spec = source
        if source.startswith("sim:"):
            scenario = source.split(":", 1)[1]
            self._sim = VideoCursorSimulator(
                self.width, self.height, scenario=scenario, mode=self.mode
            )
            return

        cap = cv2.VideoCapture(0 if source == "webcam" else source)
        if not cap.isOpened():
            self._sim = VideoCursorSimulator(
                self.width, self.height, scenario="auto_demo", mode=self.mode
            )
            self.source_spec = "sim:auto_demo"
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap = cap

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        if self._sim is not None:
            self._sim.set_mode(mode)

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if self._sim is not None:
            return True, self._sim.read_frame()
        if self._cap is not None:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                frame = cv2.resize(frame, (self.width, self.height))
            return ok, frame
        return False, None

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._sim = None
