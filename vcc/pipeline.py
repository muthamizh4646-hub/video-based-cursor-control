"""End-to-end Video-Based Cursor Control processing pipeline."""

from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np

from vcc.config import CursorConfig
from vcc.controller import CursorController
from vcc.models import CursorAction, CursorTelemetry, TrackingMode
from vcc.simulator import VideoSource
from vcc.trackers import UnifiedPointerTracker
from vcc.visualizer import draw_cursor_hud


class CursorPipeline:
    """Coordinates video capture, pointer tracking, cursor smoothing, and HUD rendering."""

    def __init__(
        self,
        config: Optional[CursorConfig] = None,
        source: str = "sim:auto_demo",
    ) -> None:
        self.config = config or CursorConfig()
        self.video = VideoSource(
            source=source,
            width=self.config.frame_width,
            height=self.config.frame_height,
            mode=self.config.tracking_mode,
        )
        self.tracker = UnifiedPointerTracker(self.config)
        self.controller = CursorController(self.config)

        self._lock = threading.Lock()
        self._video_lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._latest_jpeg: Optional[bytes] = None
        self._latest_telemetry = CursorTelemetry(
            timestamp=time.time(),
            mode=TrackingMode(self.config.tracking_mode),
            action=CursorAction.IDLE,
            detected=False,
            screen_x=self.controller.mouse.screen_width // 2,
            screen_y=self.controller.mouse.screen_height // 2,
            screen_width=self.controller.mouse.screen_width,
            screen_height=self.controller.mouse.screen_height,
            norm_x=0.5,
            norm_y=0.5,
            fps=0.0,
            click_count=0,
            os_mouse_enabled=self.config.enable_os_mouse,
            paused=False,
        )

    def step(self) -> tuple[Optional[np.ndarray], CursorTelemetry]:
        with self._video_lock:
            ok, frame = self.video.read()
        if not ok or frame is None:
            return None, self.get_telemetry()

        obs = self.tracker.process_frame(frame, timestamp=time.time())
        telemetry = self.controller.update(obs)
        annotated = draw_cursor_hud(frame, obs, telemetry, self.config)

        ok_enc, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        with self._lock:
            self._latest_telemetry = telemetry
            if ok_enc:
                self._latest_jpeg = buf.tobytes()

        return annotated, telemetry

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._video_lock:
            self.video.release()

    def _run_loop(self) -> None:
        interval = 1.0 / max(self.config.target_fps, 1)
        while self._running:
            t0 = time.time()
            self.step()
            sleep_for = interval - (time.time() - t0)
            if sleep_for > 0:
                time.sleep(sleep_for)

    def set_source(self, source: str) -> None:
        with self._video_lock:
            self.video.open(source)
        self.controller.reset()

    def push_browser_frame(self, raw_bytes: bytes) -> bool:
        if not raw_bytes:
            return False
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            return False
        self.video.push_browser_frame(frame)
        return True

    def set_mode(self, mode: str) -> None:
        if mode in (TrackingMode.HAND.value, TrackingMode.HEAD.value):
            self.config.tracking_mode = mode
            with self._video_lock:
                self.video.set_mode(mode)
            self.controller.reset()

    def get_telemetry(self) -> CursorTelemetry:
        with self._lock:
            return self._latest_telemetry

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg
