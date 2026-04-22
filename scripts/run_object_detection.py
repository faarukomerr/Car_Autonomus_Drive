#!/usr/bin/env python3
"""
run_object_detection.py — Standalone YOLO object detection runner.

Supports video, webcam, and CARLA input. Demonstrates the unified ObjectDetector
with real-time bounding boxes, labels, distance, and performance HUD.

Usage:
    python scripts/run_object_detection.py --source video --input clip.mp4
    python scripts/run_object_detection.py --source webcam
    python scripts/run_object_detection.py --source carla

    # With custom settings
    python scripts/run_object_detection.py --source webcam --model yolov8s.pt --device cuda --conf 0.5

Controls:
    q       — Quit
    h       — Toggle HUD
    s       — Screenshot
    SPACE   — Pause / resume
    +/-     — Adjust confidence threshold
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from antigravity.perception.object_detector import (
    ObjectDetector,
    ObjectDetectorConfig,
    DetectionMetrics,
)


def open_source(source: str, input_path: str | None):
    """Open a video source."""
    if source == "video":
        if not input_path:
            raise ValueError("--input is required for video source")
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open: {input_path}")
        return cap

    elif source == "webcam":
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Cannot open webcam")
        return cap

    elif source == "carla":
        # Import and use the CARLA source from lane detection runner
        from run_lane_detection import CarlaSource
        return CarlaSource()

    raise ValueError(f"Unknown source: {source}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Antigravity YOLO Object Detection")
    parser.add_argument("--source", choices=["video", "webcam", "carla"], default="webcam")
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                        help="YOLO model (yolov8n/s/m/l/x.pt)")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Inference device (cpu, cuda, mps)")
    parser.add_argument("--conf", type=float, default=0.40,
                        help="Confidence threshold (default: 0.40)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference image size (default: 640)")
    args = parser.parse_args()

    # Configure detector
    config = ObjectDetectorConfig(
        model_path=args.model,
        device=args.device,
        confidence_threshold=args.conf,
        imgsz=args.imgsz,
        half_precision=args.device == "cuda",
    )
    detector = ObjectDetector(config)

    if not detector.is_loaded:
        print("❌ Failed to load YOLO model. Check that 'ultralytics' is installed.")
        sys.exit(1)

    # Open source
    source = open_source(args.source, args.input)
    is_carla = args.source == "carla"

    # Output writer
    writer = None
    show_hud = True
    paused = False
    conf_threshold = args.conf
    frame_idx = 0

    window_name = "Antigravity — Object Detection"
    print(f"🚗 Model: {args.model} | Device: {args.device} | Conf: {conf_threshold}")
    print(f"Controls: [q] quit | [h] HUD | [s] screenshot | [SPACE] pause | [+/-] confidence\n")

    try:
        while True:
            if not paused:
                if is_carla:
                    ret, frame = source.read()
                else:
                    ret, frame = source.read()

                if not ret or frame is None:
                    if args.source == "video":
                        source.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop
                        continue
                    break

                # Detect
                detections, metrics = detector.detect(frame)

                # Draw
                if show_hud:
                    display = detector.draw_with_hud(frame, detections, metrics)
                else:
                    display = detector.draw(frame, detections)

                frame_idx += 1

                # Save
                if args.output:
                    if writer is None:
                        h, w = display.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        fps = source.get(cv2.CAP_PROP_FPS) if not is_carla else 20
                        writer = cv2.VideoWriter(args.output, fourcc, fps, (w, h))
                    writer.write(display)

            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("h"):
                show_hud = not show_hud
            elif key == ord("s"):
                path = f"detection_{frame_idx:06d}.png"
                cv2.imwrite(path, display)
                print(f"  📸 {path}")
            elif key == ord(" "):
                paused = not paused
                print(f"  {'⏸ Paused' if paused else '▶ Resumed'}")
            elif key == ord("+") or key == ord("="):
                conf_threshold = min(0.95, conf_threshold + 0.05)
                detector._cfg.confidence_threshold = conf_threshold
                print(f"  Confidence: {conf_threshold:.2f}")
            elif key == ord("-"):
                conf_threshold = max(0.05, conf_threshold - 0.05)
                detector._cfg.confidence_threshold = conf_threshold
                print(f"  Confidence: {conf_threshold:.2f}")

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if writer:
            writer.release()
        if is_carla:
            source.release()
        else:
            source.release()
        cv2.destroyAllWindows()
        print(f"\n✅ Done. Processed {frame_idx} frames.")


if __name__ == "__main__":
    main()
