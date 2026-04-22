#!/usr/bin/env python3
"""
run_perception_debug.py — Perception-only mode with visual overlays.

Runs only the perception pipeline and displays detections on screen
without engaging the planner or controller.
"""

from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

from antigravity.core.config import ConfigManager
from antigravity.core.logger import setup_logger
from antigravity.simulation.carla_bridge import CarlaBridge
from antigravity.simulation.ego_vehicle import EgoVehicle
from antigravity.simulation.sensor_manager import SensorManager
from antigravity.perception.lane_detector import LaneDetector
from antigravity.perception.pedestrian_detector import PedestrianDetector
from antigravity.perception.vehicle_detector import VehicleDetector


def draw_detections(frame: np.ndarray, detections: list, color: tuple, label: str) -> None:
    """Draw bounding boxes and labels on the frame."""
    for det in detections:
        bbox = det.bbox
        x1, y1, x2, y2 = int(bbox.x_min), int(bbox.y_min), int(bbox.x_max), int(bbox.y_max)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {det.confidence:.2f} {det.distance:.1f}m"
        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Antigravity Perception Debug")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = ConfigManager(args.config)
    setup_logger(level="DEBUG")

    bridge = CarlaBridge()
    bridge.connect(
        map_name=config.get("simulation.map", "Town03"),
        sync_mode=config.get("simulation.sync_mode", True),
    )

    ego = EgoVehicle()
    ego.spawn(bridge.world)

    sensors = SensorManager()
    sensors.spawn_camera(bridge.world, ego.actor)

    lane_det = LaneDetector()
    ped_det = PedestrianDetector()
    veh_det = VehicleDetector()

    print("Press 'q' to quit.")

    try:
        while True:
            bridge.tick()
            frame = sensors.get_latest("front_camera")
            if frame is None:
                continue

            display = frame.copy()

            # Lane detection overlay
            lanes = lane_det.detect(frame)
            if lanes.detected and lanes.left_coefficients is not None:
                h = frame.shape[0]
                for y in range(int(h * 0.6), h, 5):
                    x = int(np.polyval(lanes.left_coefficients, y))
                    cv2.circle(display, (x, y), 3, (0, 255, 0), -1)
            if lanes.detected and lanes.right_coefficients is not None:
                h = frame.shape[0]
                for y in range(int(h * 0.6), h, 5):
                    x = int(np.polyval(lanes.right_coefficients, y))
                    cv2.circle(display, (x, y), 3, (0, 255, 0), -1)

            # Object detections
            peds = ped_det.detect(frame)
            vehs = veh_det.detect(frame)
            draw_detections(display, peds, (0, 0, 255), "PED")
            draw_detections(display, vehs, (255, 165, 0), "VEH")

            # HUD
            state = ego.get_state()
            cv2.putText(
                display,
                f"Speed: {state.speed * 3.6:.1f} km/h | Offset: {lanes.center_offset:.2f}m",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Antigravity — Perception Debug", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cv2.destroyAllWindows()
        sensors.destroy_all()
        ego.destroy()
        bridge.disconnect()


if __name__ == "__main__":
    main()
