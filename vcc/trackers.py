"""Computer vision trackers for hand/finger-tip and head/blink cursor control."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from vcc.config import CursorConfig
from vcc.models import CursorAction, PointerObservation, TrackingMode


def _map_to_roi_norm(
    px: float,
    py: float,
    frame_w: int,
    frame_h: int,
    config: CursorConfig,
) -> tuple[float, float]:
    """Map frame pixel coordinates into clamped [0..1] ROI coordinates with sensitivity."""
    x1 = config.roi_left * frame_w
    x2 = config.roi_right * frame_w
    y1 = config.roi_top * frame_h
    y2 = config.roi_bottom * frame_h

    nx = (px - x1) / max(x2 - x1, 1.0)
    ny = (py - y1) / max(y2 - y1, 1.0)

    if config.mirror_x:
        nx = 1.0 - nx

    # Apply sensitivity gain around center (0.5, 0.5)
    nx = 0.5 + (nx - 0.5) * config.sensitivity
    ny = 0.5 + (ny - 0.5) * config.sensitivity

    return float(np.clip(nx, 0.0, 1.0)), float(np.clip(ny, 0.0, 1.0))


class HandPointerTracker:
    """Tracks hand/fingertip position and open-vs-fist click gesture via YCrCb skin segmentation."""

    def __init__(self, config: CursorConfig) -> None:
        self.config = config
        self._kernel = np.ones((5, 5), np.uint8)

    def process(self, frame: np.ndarray, timestamp: float) -> PointerObservation:
        h, w = frame.shape[:2]
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        lower = np.array([45, 131, 75], dtype=np.uint8)
        upper = np.array([255, 180, 132], dtype=np.uint8)
        mask = cv2.inRange(ycrcb, lower, upper)

        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return PointerObservation(timestamp=timestamp, detected=False, mode=TrackingMode.HAND)

        max_area = 0.65 * float(w * h)
        valid_contours = [c for c in contours if 1500.0 <= float(cv2.contourArea(c)) <= max_area]
        if not valid_contours:
            return PointerObservation(timestamp=timestamp, detected=False, mode=TrackingMode.HAND)

        largest = max(valid_contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))

        x, y, bw, bh = cv2.boundingRect(largest)
        hull = cv2.convexHull(largest)
        hull_area = max(float(cv2.contourArea(hull)), 1.0)
        solidity = area / hull_area
        aspect_ratio = bh / max(float(bw), 1.0)

        deep_defects = 0
        if len(largest) >= 4:
            hull_idx = cv2.convexHull(largest, returnPoints=False)
            if hull_idx is not None and len(hull_idx) >= 3:
                defects = cv2.convexityDefects(largest, hull_idx)
                if defects is not None:
                    depth_thresh = max(14.0, bh * 0.14)
                    for d in defects.reshape(-1, 4)[:, 3]:
                        if (d / 256.0) >= depth_thresh:
                            deep_defects += 1

        # Compact, high-solidity contour with no deep finger valleys -> closed fist (LEFT_CLICK)
        if solidity >= 0.85 and aspect_ratio <= 1.32 and deep_defects <= 1:
            gesture = CursorAction.LEFT_CLICK
            m = cv2.moments(largest)
            if m["m00"] > 0:
                px = int(m["m10"] / m["m00"])
                py = int(m["m01"] / m["m00"])
            else:
                px, py = x + bw // 2, y + bh // 2
        else:
            gesture = CursorAction.MOVE
            # Average the topmost contour points for a steady fingertip estimate
            ys = largest[:, 0, 1]
            min_y = int(np.min(ys))
            top_pts = largest[ys <= min_y + 6, 0, :]
            px = int(np.mean(top_pts[:, 0]))
            py = int(np.mean(top_pts[:, 1]))

        nx, ny = _map_to_roi_norm(px, py, w, h, self.config)
        pts = [(int(p[0][0]), int(p[0][1])) for p in largest[::4]]

        return PointerObservation(
            timestamp=timestamp,
            detected=True,
            mode=TrackingMode.HAND,
            pointer_xy=(px, py),
            norm_xy=(nx, ny),
            bbox=(int(x), int(y), int(bw), int(bh)),
            contour_points=pts,
            gesture_hint=gesture,
            confidence=min(1.0, area / 12000.0),
        )


class HeadPointerTracker:
    """Hands-free cursor tracker using face center movement and eye-blink click detection."""

    def __init__(self, config: CursorConfig) -> None:
        self.config = config
        cascade_dir = Path(cv2.data.haarcascades)
        self.face_cascade = cv2.CascadeClassifier(
            str(cascade_dir / "haarcascade_frontalface_default.xml")
        )
        self.eye_cascade = cv2.CascadeClassifier(
            str(cascade_dir / "haarcascade_eye_tree_eyeglasses.xml")
        )

    def process(self, frame: np.ndarray, timestamp: float) -> PointerObservation:
        h, w = frame.shape[:2]
        gray_raw = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray_raw)

        min_face = (max(60, w // 8), max(60, h // 8))
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=min_face
        )
        if len(faces) == 0:
            return PointerObservation(timestamp=timestamp, detected=False, mode=TrackingMode.HEAD)

        fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        px = int(fx + fw // 2)
        py = int(fy + fh // 2)

        # Eye openness check in upper face ROI
        eye_roi_raw = gray_raw[fy + int(fh * 0.16) : fy + int(fh * 0.56), fx : fx + fw]
        eye_roi_eq = gray[fy + int(fh * 0.16) : fy + int(fh * 0.56), fx : fx + fw]
        eyes_open = self._are_eyes_open(eye_roi_eq, eye_roi_raw, fw, fh)

        gesture = CursorAction.MOVE if eyes_open else CursorAction.LEFT_CLICK
        nx, ny = _map_to_roi_norm(px, py, w, h, self.config)

        return PointerObservation(
            timestamp=timestamp,
            detected=True,
            mode=TrackingMode.HEAD,
            pointer_xy=(px, py),
            norm_xy=(nx, ny),
            bbox=(int(fx), int(fy), int(fw), int(fh)),
            gesture_hint=gesture,
            confidence=0.9,
            eyes_open=eyes_open,
        )

    def _are_eyes_open(
        self,
        eye_roi_eq: np.ndarray,
        eye_roi_raw: np.ndarray,
        fw: int,
        fh: int,
    ) -> bool:
        if eye_roi_eq.size == 0 or eye_roi_raw.size == 0:
            return True
        eyes = self.eye_cascade.detectMultiScale(
            eye_roi_eq,
            scaleFactor=1.08,
            minNeighbors=3,
            minSize=(max(14, fw // 10), max(12, fh // 12)),
        )
        if len(eyes) >= 1:
            return True

        eh, ew = eye_roi_raw.shape
        left_patch = eye_roi_raw[int(eh * 0.25) : int(eh * 0.85), int(ew * 0.15) : int(ew * 0.45)]
        right_patch = eye_roi_raw[int(eh * 0.25) : int(eh * 0.85), int(ew * 0.55) : int(ew * 0.85)]
        if left_patch.size > 0 and right_patch.size > 0:
            l_bright = float(np.percentile(left_patch, 96) - np.median(left_patch))
            r_bright = float(np.percentile(right_patch, 96) - np.median(right_patch))
            return 0.5 * (l_bright + r_bright) >= 22.0
        return False


class UnifiedPointerTracker:
    """Dispatches frame processing to the configured tracking mode."""

    def __init__(self, config: Optional[CursorConfig] = None) -> None:
        self.config = config or CursorConfig()
        self.hand_tracker = HandPointerTracker(self.config)
        self.head_tracker = HeadPointerTracker(self.config)

    def process_frame(
        self, frame: np.ndarray, timestamp: Optional[float] = None
    ) -> PointerObservation:
        ts = timestamp if timestamp is not None else time.time()
        if frame is None or frame.size == 0:
            mode = TrackingMode(self.config.tracking_mode)
            return PointerObservation(timestamp=ts, detected=False, mode=mode)

        if self.config.tracking_mode == TrackingMode.HEAD.value:
            return self.head_tracker.process(frame, ts)
        return self.hand_tracker.process(frame, ts)
