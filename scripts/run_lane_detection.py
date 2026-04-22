#!/usr/bin/env python3
"""
run_lane_detection.py — Standalone lane detection runner.

Supports three input modes:
  1. Video file   — Process a pre-recorded driving video
  2. Webcam       — Live camera feed (device index 0)
  3. CARLA        — Live feed from the CARLA simulator

Usage:
    # From a video file
    python scripts/run_lane_detection.py --source video --input driving_clip.mp4

    # From webcam
    python scripts/run_lane_detection.py --source webcam

    # From CARLA (server must be running)
    python scripts/run_lane_detection.py --source carla

    # Debug mode (4-panel pipeline view)
    python scripts/run_lane_detection.py --source video --input clip.mp4 --debug

    # Save output to file
    python scripts/run_lane_detection.py --source video --input clip.mp4 --output result.mp4

Controls:
    q       — Quit
    d       — Toggle debug view
    r       — Reset detector state
    s       — Save current frame as screenshot
    SPACE   — Pause / resume
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Add project root to path for standalone execution
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from antigravity.perception.lane_detector import LaneDetector, LaneDetectorConfig


# ─── Input Sources ────────────────────────────────────────────────────────────


class VideoSource:
    """Read frames from a video file or webcam."""

    def __init__(self, path: str | int) -> None:
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Cannot open video source: {path}")
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._loop = isinstance(path, str)  # loop video files, not webcam

    def read(self) -> tuple[bool, np.ndarray | None]:
        ret, frame = self._cap.read()
        if not ret and self._loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self._cap.read()
        return ret, frame

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_count(self) -> int:
        return self._total

    def release(self) -> None:
        self._cap.release()


class CarlaSource:
    """Read frames from a CARLA simulator camera sensor."""

    def __init__(self) -> None:
        try:
            import carla
        except ImportError:
            raise RuntimeError("CARLA Python API not installed. Run: pip install carla==0.9.15")

        self._client = carla.Client("localhost", 2000)
        self._client.set_timeout(10.0)
        self._world = self._client.get_world()

        # Enable sync mode
        settings = self._world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / 20
        self._world.apply_settings(settings)

        # Spawn vehicle
        bp_lib = self._world.get_blueprint_library()
        vehicle_bp = bp_lib.filter("vehicle.tesla.model3")[0]
        spawn_point = self._world.get_map().get_spawn_points()[0]
        self._vehicle = self._world.spawn_actor(vehicle_bp, spawn_point)
        self._vehicle.set_autopilot(True)  # Use CARLA's built-in autopilot for driving

        # Spawn camera
        camera_bp = bp_lib.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", "1280")
        camera_bp.set_attribute("image_size_y", "720")
        camera_bp.set_attribute("fov", "110")
        transform = carla.Transform(carla.Location(x=1.5, z=2.4))
        self._camera = self._world.spawn_actor(camera_bp, transform, attach_to=self._vehicle)

        self._frame: np.ndarray | None = None
        self._camera.listen(self._on_image)
        self.fps = 20.0
        self.frame_count = -1

        print("✅ CARLA connected. Vehicle spawned with autopilot.")

    def _on_image(self, image) -> None:
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        self._frame = array.reshape((image.height, image.width, 4))[:, :, :3]

    def read(self) -> tuple[bool, np.ndarray | None]:
        self._world.tick()
        if self._frame is not None:
            return True, self._frame.copy()
        return False, None

    def release(self) -> None:
        self._camera.stop()
        self._camera.destroy()
        self._vehicle.destroy()


# ─── Main Loop ────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Antigravity Lane Detection Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source", choices=["video", "webcam", "carla"], default="webcam",
        help="Input source type (default: webcam)",
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="Path to video file (required when --source=video)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path to save the output video (optional)",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Start in debug mode (4-panel pipeline view)",
    )
    parser.add_argument(
        "--canny-low", type=int, default=50,
        help="Canny lower threshold (default: 50)",
    )
    parser.add_argument(
        "--canny-high", type=int, default=150,
        help="Canny upper threshold (default: 150)",
    )
    parser.add_argument(
        "--smoothing", type=float, default=0.7,
        help="Temporal smoothing alpha (0=none, 1=full memory, default: 0.7)",
    )
    args = parser.parse_args()

    # ── Configure detector ────────────────────────────────────────────────
    config = LaneDetectorConfig(
        canny_low=args.canny_low,
        canny_high=args.canny_high,
        smoothing_alpha=args.smoothing,
    )
    detector = LaneDetector(config)

    # ── Open source ───────────────────────────────────────────────────────
    if args.source == "video":
        if not args.input:
            parser.error("--input is required when --source=video")
        source = VideoSource(args.input)
        print(f"📹 Video: {args.input} ({source.frame_count} frames, {source.fps:.1f} FPS)")
    elif args.source == "webcam":
        source = VideoSource(0)
        print("📷 Webcam opened")
    elif args.source == "carla":
        source = CarlaSource()
    else:
        raise ValueError(f"Unknown source: {args.source}")

    # ── Output writer ─────────────────────────────────────────────────────
    writer = None
    if args.output:
        print(f"💾 Saving output to: {args.output}")

    # ── Run loop ──────────────────────────────────────────────────────────
    debug_mode = args.debug
    paused = False
    frame_idx = 0
    fps_counter = 0
    fps_timer = time.time()
    computed_fps = 0.0

    window_name = "Antigravity — Lane Detection"
    print(f"\nControls: [q] quit | [d] debug toggle | [r] reset | [s] screenshot | [SPACE] pause")
    print(f"{'─' * 60}\n")

    try:
        while True:
            if not paused:
                ret, frame = source.read()
                if not ret or frame is None:
                    print("End of input.")
                    break

                # Run detection
                lane_info = detector.detect(frame)

                # Build display frame
                if debug_mode:
                    display = detector.draw_debug(frame)
                else:
                    display = detector.draw_overlay(frame, lane_info)

                # FPS counter
                frame_idx += 1
                fps_counter += 1
                elapsed = time.time() - fps_timer
                if elapsed >= 1.0:
                    computed_fps = fps_counter / elapsed
                    fps_counter = 0
                    fps_timer = time.time()

                # Draw FPS
                cv2.putText(
                    display,
                    f"FPS: {computed_fps:.1f} | Frame: {frame_idx}",
                    (display.shape[1] - 280, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA,
                )

                # Write output
                if args.output:
                    if writer is None:
                        h, w = display.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(args.output, fourcc, source.fps, (w, h))
                    writer.write(display)

            cv2.imshow(window_name, display)

            # Key handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("d"):
                debug_mode = not debug_mode
                print(f"  Debug mode: {'ON' if debug_mode else 'OFF'}")
            elif key == ord("r"):
                detector.reset()
                print("  Detector reset")
            elif key == ord("s"):
                screenshot_path = f"screenshot_{frame_idx:06d}.png"
                cv2.imwrite(screenshot_path, display)
                print(f"  📸 Screenshot saved: {screenshot_path}")
            elif key == ord(" "):
                paused = not paused
                print(f"  {'⏸ Paused' if paused else '▶ Resumed'}")

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if writer:
            writer.release()
        source.release()
        cv2.destroyAllWindows()
        print(f"\n✅ Processed {frame_idx} frames. Average FPS: {computed_fps:.1f}")


if __name__ == "__main__":
    main()
