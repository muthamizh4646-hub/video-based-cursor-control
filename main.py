"""CLI entrypoint for Video-Based Cursor Control."""

from __future__ import annotations

import argparse
import time

import cv2

from vcc.config import CursorConfig
from vcc.pipeline import CursorPipeline
from vcc.web.app import create_app


def run_web(args: argparse.Namespace) -> None:
    cfg = CursorConfig(tracking_mode=args.mode, enable_os_mouse=args.os_control)
    app = create_app(config=cfg, source=args.source, start_worker=True)
    print(f"Starting Video Cursor Control UI on http://{args.host}:{args.port} (mode={args.mode}, source={args.source})")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


def run_cv(args: argparse.Namespace) -> None:
    cfg = CursorConfig(tracking_mode=args.mode, enable_os_mouse=args.os_control)
    pipeline = CursorPipeline(config=cfg, source=args.source)
    print(f"Starting OpenCV Cursor Control (mode={args.mode}, source={args.source}). Press 'q' to quit, 'p' to pause.")
    try:
        while True:
            frame, _ = pipeline.step()
            if frame is not None:
                cv2.imshow("Video-Based Cursor Control", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                pipeline.controller.paused = not pipeline.controller.paused
            time.sleep(1.0 / max(cfg.target_fps, 1))
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


def run_benchmark(args: argparse.Namespace) -> None:
    cfg = CursorConfig(tracking_mode=args.mode, enable_os_mouse=False)
    pipeline = CursorPipeline(config=cfg, source=args.source)
    t0 = time.time()
    for _ in range(args.frames):
        pipeline.step()
    elapsed = time.time() - t0
    pipeline.stop()
    print(f"Processed {args.frames} frames in {elapsed:.2f}s ({args.frames / max(elapsed, 1e-6):.1f} FPS)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Video-Based Cursor Control")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("web", "cv", "benchmark"):
        p = sub.add_parser(name)
        p.add_argument("--source", default="sim:auto_demo", help="'webcam', video path, or 'sim:<scenario>'")
        p.add_argument("--mode", default="hand", choices=("hand", "head"), help="Tracking mode")
        p.add_argument("--os-control", action="store_true", help="Enable actual OS mouse movement/clicks")
        if name == "web":
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=5001)
        if name == "benchmark":
            p.add_argument("--frames", type=int, default=60)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "web":
        run_web(args)
    elif args.command == "cv":
        run_cv(args)
    elif args.command == "benchmark":
        run_benchmark(args)


if __name__ == "__main__":
    main()
