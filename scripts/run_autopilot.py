#!/usr/bin/env python3
"""
run_autopilot.py — Launch the Antigravity Autopilot in CARLA.

Usage:
    python scripts/run_autopilot.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import sys

from antigravity.core.config import ConfigManager
from antigravity.core.logger import setup_logger
from antigravity.simulation.carla_bridge import CarlaBridge
from antigravity.simulation.ego_vehicle import EgoVehicle
from antigravity.simulation.sensor_manager import SensorManager
from antigravity.perception.lane_detector import LaneDetector
from antigravity.perception.pedestrian_detector import PedestrianDetector
from antigravity.perception.vehicle_detector import VehicleDetector
from antigravity.perception.fusion import SensorFusion
from antigravity.planning.path_planner import PathPlanner
from antigravity.features.autopilot import Autopilot
from antigravity.core.engine import Engine


def main() -> None:
    parser = argparse.ArgumentParser(description="Antigravity Autopilot")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to config file")
    args = parser.parse_args()

    # 1. Configuration & Logging
    config = ConfigManager(args.config)
    setup_logger(level=config.get("logging.level", "INFO"))

    # 2. Connect to CARLA
    bridge = CarlaBridge(
        host=config.get("simulation.host", "localhost"),
        port=config.get("simulation.port", 2000),
        timeout=config.get("simulation.timeout", 10.0),
    )
    bridge.connect(
        map_name=config.get("simulation.map", "Town03"),
        sync_mode=config.get("simulation.sync_mode", True),
        tick_rate=config.get("simulation.tick_rate", 20),
    )
    bridge.set_weather(config.get("simulation.weather", "ClearNoon"))

    # 3. Spawn ego vehicle
    ego = EgoVehicle()
    ego.spawn(bridge.world)

    # 4. Setup sensors
    sensors = SensorManager()
    cam_cfg = config.get("sensors.front_camera", {})
    sensors.spawn_camera(
        bridge.world, ego.actor,
        width=cam_cfg.get("width", 1280),
        height=cam_cfg.get("height", 720),
        fov=cam_cfg.get("fov", 110),
        position=tuple(cam_cfg.get("position", [1.5, 0.0, 2.4])),
    )

    # 5. Initialize perception
    perc_cfg = config.get("perception", {})
    lane_detector = LaneDetector(**config.get("perception.lane_detection", {}))
    ped_detector = PedestrianDetector(
        model_path=perc_cfg.get("object_detection", {}).get("model", "yolov8n.pt"),
        confidence_threshold=perc_cfg.get("object_detection", {}).get("confidence_threshold", 0.5),
    )
    veh_detector = VehicleDetector(
        model_path=perc_cfg.get("object_detection", {}).get("model", "yolov8n.pt"),
        confidence_threshold=perc_cfg.get("object_detection", {}).get("confidence_threshold", 0.5),
    )
    fusion = SensorFusion()
    path_planner = PathPlanner()

    # 6. Initialize autopilot
    autopilot = Autopilot(max_speed_kmh=config.get("features.autopilot.max_speed", 90))
    autopilot.activate()

    # 7. Define pipeline stages
    def sense() -> None:
        bridge.tick()
        fusion.update_ego(ego.get_state())

    def perceive() -> None:
        frame = sensors.get_latest("front_camera")
        if frame is None:
            return
        fusion.update_lanes(lane_detector.detect(frame))
        fusion.update_objects(ped_detector.detect(frame))
        fusion.update_objects(veh_detector.detect(frame))

    def plan_and_act() -> None:
        snapshot = fusion.build_snapshot()
        cmd = autopilot.step(snapshot)
        ego.apply_command(cmd)

    # 8. Run engine
    engine = Engine(config)
    engine.register_stage("sense", sense)
    engine.register_stage("perceive", perceive)
    engine.register_stage("plan_and_act", plan_and_act)

    try:
        engine.run()
    finally:
        autopilot.deactivate()
        sensors.destroy_all()
        ego.destroy()
        bridge.disconnect()


if __name__ == "__main__":
    main()
