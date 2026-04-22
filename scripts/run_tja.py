#!/usr/bin/env python3
"""
run_tja.py — Launch Traffic Jam Assist in CARLA.

Demonstrates stop-and-go driving in congested traffic.
"""

from __future__ import annotations

import argparse

from antigravity.core.config import ConfigManager
from antigravity.core.logger import setup_logger
from antigravity.simulation.carla_bridge import CarlaBridge
from antigravity.simulation.ego_vehicle import EgoVehicle
from antigravity.simulation.sensor_manager import SensorManager
from antigravity.perception.lane_detector import LaneDetector
from antigravity.perception.vehicle_detector import VehicleDetector
from antigravity.perception.fusion import SensorFusion
from antigravity.features.traffic_jam_assist import TrafficJamAssist
from antigravity.core.engine import Engine


def main() -> None:
    parser = argparse.ArgumentParser(description="Antigravity Traffic Jam Assist")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = ConfigManager(args.config)
    setup_logger(level=config.get("logging.level", "INFO"))

    bridge = CarlaBridge()
    bridge.connect(
        map_name=config.get("simulation.map", "Town03"),
        sync_mode=True,
        tick_rate=config.get("simulation.tick_rate", 20),
    )

    ego = EgoVehicle()
    ego.spawn(bridge.world)

    sensors = SensorManager()
    sensors.spawn_camera(bridge.world, ego.actor)

    lane_det = LaneDetector()
    veh_det = VehicleDetector()
    fusion = SensorFusion()

    tja = TrafficJamAssist(
        max_speed_kmh=config.get("features.traffic_jam_assist.max_speed", 60),
        min_gap=config.get("features.traffic_jam_assist.min_gap", 3.0),
    )
    tja.activate()

    def sense() -> None:
        bridge.tick()
        fusion.update_ego(ego.get_state())

    def perceive() -> None:
        frame = sensors.get_latest("front_camera")
        if frame is None:
            return
        fusion.update_lanes(lane_det.detect(frame))
        fusion.update_objects(veh_det.detect(frame))

    def act() -> None:
        snapshot = fusion.build_snapshot()
        cmd = tja.step(snapshot)
        ego.apply_command(cmd)

    engine = Engine(config)
    engine.register_stage("sense", sense)
    engine.register_stage("perceive", perceive)
    engine.register_stage("act", act)

    try:
        engine.run()
    finally:
        tja.deactivate()
        sensors.destroy_all()
        ego.destroy()
        bridge.disconnect()


if __name__ == "__main__":
    main()
