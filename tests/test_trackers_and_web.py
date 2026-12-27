"""Integration tests for Hand/Head trackers, simulator, and Flask web API."""

import unittest

import cv2
import numpy as np

from vcc.config import CursorConfig
from vcc.models import CursorAction, TrackingMode
from vcc.pipeline import CursorPipeline
from vcc.simulator import VideoCursorSimulator
from vcc.trackers import UnifiedPointerTracker
from vcc.web.app import create_app


class TestTrackersAndWeb(unittest.TestCase):
    def test_hand_tracker_move_click_idle(self) -> None:
        cfg = CursorConfig(tracking_mode=TrackingMode.HAND.value)
        tracker = UnifiedPointerTracker(cfg)

        obs_move = tracker.process_frame(
            VideoCursorSimulator(scenario="move", mode="hand").read_frame(), timestamp=1.0
        )
        self.assertTrue(obs_move.detected)
        self.assertEqual(obs_move.gesture_hint, CursorAction.MOVE)

        obs_click = tracker.process_frame(
            VideoCursorSimulator(scenario="click", mode="hand").read_frame(), timestamp=2.0
        )
        self.assertTrue(obs_click.detected)
        self.assertEqual(obs_click.gesture_hint, CursorAction.LEFT_CLICK)

        obs_idle = tracker.process_frame(
            VideoCursorSimulator(scenario="idle", mode="hand").read_frame(), timestamp=3.0
        )
        self.assertFalse(obs_idle.detected)

    def test_head_tracker_move_and_blink_click(self) -> None:
        cfg = CursorConfig(tracking_mode=TrackingMode.HEAD.value)
        tracker = UnifiedPointerTracker(cfg)

        obs_move = tracker.process_frame(
            VideoCursorSimulator(scenario="move", mode="head").read_frame(), timestamp=1.0
        )
        self.assertTrue(obs_move.detected)
        self.assertTrue(obs_move.eyes_open)
        self.assertEqual(obs_move.gesture_hint, CursorAction.MOVE)

        obs_click = tracker.process_frame(
            VideoCursorSimulator(scenario="click", mode="head").read_frame(), timestamp=2.0
        )
        self.assertTrue(obs_click.detected)
        self.assertFalse(obs_click.eyes_open)
        self.assertEqual(obs_click.gesture_hint, CursorAction.LEFT_CLICK)

    def test_flask_web_endpoints(self) -> None:
        app = create_app(config=CursorConfig(), source="sim:move", start_worker=False)
        pipeline = app.config["VCC_PIPELINE"]
        pipeline.step()

        client = app.test_client()
        self.assertEqual(client.get("/").status_code, 200)

        tel = client.get("/api/telemetry")
        self.assertEqual(tel.status_code, 200)
        self.assertTrue(tel.get_json()["telemetry"]["detected"])

        ctrl = client.post("/api/control", json={"mode": "head", "paused": True})
        self.assertEqual(ctrl.status_code, 200)
        self.assertTrue(ctrl.get_json()["paused"])
        self.assertEqual(ctrl.get_json()["config"]["tracking_mode"], "head")

        upd = client.post(
            "/api/control",
            json={
                "reset": True,
                "config": {
                    "tracking_mode": "hand",
                    "smoothing_alpha": 0.5,
                    "dwell_click_seconds": 0.0,
                    "mirror_x": False,
                },
            },
        )
        self.assertEqual(upd.status_code, 200)
        cfg_json = upd.get_json()["config"]
        self.assertEqual(cfg_json["tracking_mode"], "hand")
        self.assertEqual(cfg_json["smoothing_alpha"], 0.5)
        self.assertEqual(cfg_json["dwell_click_seconds"], 0.0)
        self.assertFalse(cfg_json["mirror_x"])
        pipeline.stop()

    def test_pipeline_step_produces_jpeg_and_switches_mode(self) -> None:
        pipeline = CursorPipeline(config=CursorConfig(), source="sim:move")
        frame, tel = pipeline.step()
        self.assertIsNotNone(frame)
        self.assertTrue(tel.detected)
        self.assertIsNotNone(pipeline.get_latest_jpeg())

        pipeline.set_mode("head")
        _, tel_head = pipeline.step()
        self.assertEqual(tel_head.mode, TrackingMode.HEAD)
        self.assertTrue(tel_head.detected)
        pipeline.stop()

    def test_browser_camera_frame_upload_and_webcam_error_reporting(self) -> None:
        app = create_app(config=CursorConfig(), source="browser", start_worker=False)
        pipeline = app.config["VCC_PIPELINE"]
        client = app.test_client()

        # Before any browser frame arrives, step returns None
        frame_none, _ = pipeline.step()
        self.assertIsNone(frame_none)

        # Push a JPEG frame from simulated hand-move image
        sim_frame = VideoCursorSimulator(scenario="move", mode="hand").read_frame()
        ok_enc, buf = cv2.imencode(".jpg", sim_frame)
        self.assertTrue(ok_enc)

        res = client.post("/api/frame", data=buf.tobytes(), content_type="image/jpeg")
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.get_json()["ok"])

        frame_out, tel = pipeline.step()
        self.assertIsNotNone(frame_out)
        self.assertTrue(tel.detected)

        # Requesting an invalid webcam index reports last_error instead of failing silently
        bad_cam = client.post("/api/control", json={"source": "webcam:99"})
        self.assertEqual(bad_cam.status_code, 200)
        body = bad_cam.get_json()
        self.assertIsNotNone(body["last_error"])
        self.assertEqual(body["source"], "sim:auto_demo")
        pipeline.stop()

    def test_hand_tracker_rejects_full_frame_washout(self) -> None:
        cfg = CursorConfig(tracking_mode=TrackingMode.HAND.value)
        tracker = UnifiedPointerTracker(cfg)
        washout = np.full((480, 640, 3), (140, 168, 215), dtype=np.uint8)
        obs = tracker.process_frame(washout, timestamp=1.0)
        self.assertFalse(obs.detected)


if __name__ == "__main__":
    unittest.main()
