"""Flask web server providing MJPEG stream and cursor telemetry/control API."""

from __future__ import annotations

import atexit
import time
from typing import Any, Generator, Optional

from flask import Flask, Response, jsonify, render_template, request

from vcc.config import CursorConfig
from vcc.pipeline import CursorPipeline


def create_app(
    config: Optional[CursorConfig] = None,
    source: str = "sim:auto_demo",
    start_worker: bool = True,
) -> Flask:
    app = Flask(__name__, template_folder="templates")
    pipeline = CursorPipeline(config=config, source=source)
    app.config["VCC_PIPELINE"] = pipeline

    if start_worker:
        pipeline.start()
        atexit.register(pipeline.stop)

    @app.route("/")
    def index() -> str:
        return render_template("index.html")

    @app.route("/video_feed")
    def video_feed() -> Response:
        def generate() -> Generator[bytes, None, None]:
            while True:
                jpg = pipeline.get_latest_jpeg()
                if jpg is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    )
                time.sleep(0.04)

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/telemetry")
    def api_telemetry() -> Response:
        return jsonify(
            {
                "telemetry": pipeline.get_telemetry().to_dict(),
                "source": pipeline.video.source_spec,
                "last_error": pipeline.video.last_error,
                "config": pipeline.config.to_dict(),
            }
        )

    @app.route("/api/frame", methods=["POST"])
    def api_frame() -> Response:
        raw = request.get_data()
        if not raw and "frame" in request.files:
            raw = request.files["frame"].read()
        ok = pipeline.push_browser_frame(raw)
        if not ok:
            return jsonify({"ok": False, "error": "Invalid image frame"}), 400
        return jsonify({"ok": True})

    @app.route("/api/control", methods=["POST"])
    def api_control() -> Response:
        payload: dict[str, Any] = request.get_json(silent=True) or {}
        if "mode" in payload:
            pipeline.set_mode(str(payload["mode"]))
        if "source" in payload:
            pipeline.set_source(str(payload["source"]))
        if "paused" in payload:
            pipeline.controller.paused = bool(payload["paused"])
        if payload.get("reset"):
            pipeline.controller.reset()
        if "config" in payload and isinstance(payload["config"], dict):
            cfg_updates = dict(payload["config"])
            if "tracking_mode" in cfg_updates:
                pipeline.set_mode(str(cfg_updates.pop("tracking_mode")))
            if cfg_updates:
                pipeline.config.update(**cfg_updates)

        return jsonify(
            {
                "ok": True,
                "source": pipeline.video.source_spec,
                "last_error": pipeline.video.last_error,
                "paused": pipeline.controller.paused,
                "config": pipeline.config.to_dict(),
            }
        )

    return app
