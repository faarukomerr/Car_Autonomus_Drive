#!/usr/bin/env python3
"""
run_simulation.py — End-to-end ADAS simulation scenario in CARLA.

Orchestrates the complete Antigravity pipeline:

    CARLA World  →  Sensors  →  Perception  →  Decision  →  Control  →  CARLA Vehicle
       ↑                                                                      │
       └──────────────────────── tick loop ────────────────────────────────────┘

Scenario: Autonomous driving in Town03 with NPC traffic and pedestrians.
The ego vehicle drives autonomously using lane detection, object detection,
the decision engine, and PID controllers.

Usage:
    # Default scenario (Town03, 30 vehicles, 20 walkers)
    python scripts/run_simulation.py

    # Custom scenario
    python scripts/run_simulation.py --map Town04 --vehicles 50 --walkers 30 --weather HardRainNoon

    # Minimal (no NPCs, just driving)
    python scripts/run_simulation.py --vehicles 0 --walkers 0

    # With object detection and lane detection visualization
    python scripts/run_simulation.py --show-perception

Controls:
    q / ESC     — Quit
    h           — Toggle HUD overlay
    p           — Toggle perception visualization
    SPACE       — Pause / resume
    r           — Reset ego to spawn
    w           — Cycle weather presets
    TAB         — Toggle spectator / free camera
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from antigravity.simulation.carla_bridge import CarlaBridge, BridgeConfig
from antigravity.simulation.sensor_manager import SensorManager, MINIMAL_SENSORS
from antigravity.simulation.ego_vehicle import EgoVehicle, EgoVehicleConfig
from antigravity.common.data_classes import (
    DrivingState,
    EgoState,
    LaneInfo,
    WorldSnapshot,
)
from antigravity.planning.behavioral_planner import BehavioralPlanner
from antigravity.control.longitudinal import LongitudinalController, LongitudinalConfig
from antigravity.control.lateral import LateralController, LateralConfig
from antigravity.control.vehicle_command import VehicleCommandBuilder, CommandRecorder


# ─── Weather Cycle ────────────────────────────────────────────────────────────

WEATHER_CYCLE = [
    "ClearNoon", "CloudyNoon", "WetNoon", "HardRainNoon",
    "ClearSunset", "CloudySunset", "ClearNight",
]


# ─── HUD Renderer ────────────────────────────────────────────────────────────


def draw_hud(
    frame: np.ndarray,
    ego: EgoState,
    state: DrivingState,
    rule: str,
    target_speed: float,
    tick: int,
    fps: float,
    collisions: int,
    lane_invasions: int,
) -> np.ndarray:
    """Draw a heads-up display on the camera frame."""
    display = frame.copy()
    h, w = display.shape[:2]

    # Semi-transparent background
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (380, 200), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, display, 0.45, 0, display)

    font = cv2.FONT_HERSHEY_SIMPLEX
    white = (255, 255, 255)
    green = (0, 255, 0)
    yellow = (0, 255, 255)
    red = (0, 0, 255)

    lines = [
        (f"Antigravity ADAS | Tick {tick}", green, 0.55),
        (f"FPS: {fps:.0f}", white, 0.5),
        (f"Speed: {ego.speed * 3.6:.1f} km/h  |  Target: {target_speed * 3.6:.1f} km/h", white, 0.5),
        (f"State: {state.name}", yellow, 0.5),
        (f"Rule:  {rule}", white, 0.45),
        (f"Steer: {ego.steering_angle:+.3f}", white, 0.45),
        (f"Position: ({ego.x:.1f}, {ego.y:.1f})", white, 0.45),
        (f"Collisions: {collisions}  |  Lane: {lane_invasions}", red if collisions > 0 else white, 0.45),
    ]

    for i, (text, color, scale) in enumerate(lines):
        y = 25 + i * 22
        cv2.putText(display, text, (12, y), font, scale, color, 1, cv2.LINE_AA)

    return display


# ─── Main Simulation ─────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Antigravity CARLA Simulation")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--map", default="Town03")
    parser.add_argument("--vehicles", type=int, default=30)
    parser.add_argument("--walkers", type=int, default=20)
    parser.add_argument("--weather", default="ClearNoon")
    parser.add_argument("--tick-rate", type=int, default=20)
    parser.add_argument("--blueprint", default="vehicle.tesla.model3")
    parser.add_argument("--spawn-index", type=int, default=-1)
    parser.add_argument("--max-ticks", type=int, default=None)
    parser.add_argument("--show-perception", action="store_true")
    parser.add_argument("--output", type=str, default=None, help="Save video to file")
    args = parser.parse_args()

    # ── Initialize Components ─────────────────────────────────────────────

    bridge_cfg = BridgeConfig(
        host=args.host, port=args.port,
        map_name=args.map,
        tick_rate=args.tick_rate,
        num_vehicles=args.vehicles,
        num_walkers=args.walkers,
        weather_preset=args.weather,
    )

    ego_cfg = EgoVehicleConfig(
        blueprint_filter=args.blueprint,
        spawn_index=args.spawn_index,
    )

    planner = BehavioralPlanner()
    long_ctrl = LongitudinalController(LongitudinalConfig(
        kp=0.8, ki=0.1, kd=0.05,
        throttle_ramp_rate=2.0, brake_ramp_rate=4.0,
    ))
    lat_ctrl = LateralController(LateralConfig(
        k=0.5, kp_heading=1.0, max_steer_rate=1.5,
    ))
    recorder = CommandRecorder()

    dt = 1.0 / args.tick_rate
    show_hud_flag = True
    show_perception = args.show_perception
    paused = False
    weather_idx = WEATHER_CYCLE.index(args.weather) if args.weather in WEATHER_CYCLE else 0
    writer = None
    tick = 0

    # Try importing perception modules (optional)
    try:
        from antigravity.perception.lane_detector import LaneDetector
        lane_detector = LaneDetector()
        has_lane = True
    except Exception:
        has_lane = False

    try:
        from antigravity.perception.object_detector import ObjectDetector
        obj_detector = ObjectDetector()
        has_objdet = obj_detector.is_loaded
    except Exception:
        has_objdet = False

    # ── Connect to CARLA ──────────────────────────────────────────────────

    bridge = CarlaBridge(bridge_cfg)
    sensors = SensorManager()
    ego = EgoVehicle(ego_cfg)

    print(f"🚗 Antigravity ADAS Simulation")
    print(f"   Map: {args.map} | Weather: {args.weather}")
    print(f"   NPCs: {args.vehicles} vehicles, {args.walkers} walkers")
    print(f"   Controls: [q]uit [h]ud [p]erception [SPACE]pause [r]eset [w]eather\n")

    try:
        bridge.connect()
        ego.spawn(bridge.world)
        sensors.setup(bridge.world, ego.actor, MINIMAL_SENSORS)

        # Spawn traffic
        if args.vehicles > 0 or args.walkers > 0:
            bridge.spawn_traffic()

        # Let the world settle
        for _ in range(30):
            bridge.tick()

        window = "Antigravity — CARLA Simulation"

        # ── Main Loop ────────────────────────────────────────────────────

        while True:
            loop_start = time.perf_counter()

            if not paused:
                # 1. SENSE — tick CARLA and read sensors
                frame_num = bridge.tick()
                ego_state = ego.get_state()
                camera_frame = sensors.get_frame("front_camera")

                if camera_frame is None:
                    continue

                tick += 1

                # 2. PERCEIVE — run perception (if available)
                lane_info = LaneInfo()
                detections = []

                if has_lane:
                    lane_info = lane_detector.detect(camera_frame)

                if has_objdet:
                    detections, _ = obj_detector.detect(camera_frame)

                # 3. PLAN — build snapshot and run decision engine
                snapshot = WorldSnapshot(
                    timestamp=tick * dt,
                    ego=ego_state,
                    objects=detections,
                    traffic_light_state=None,
                    speed_limit=50.0,
                    lanes=lane_info,
                )

                decision = planner.decide(snapshot)

                # 4. ACT — compute control commands
                throttle, brake = long_ctrl.compute(
                    decision.target_speed, ego_state.speed, dt,
                )

                # Steering: combine lateral controller + decision correction
                steer = 0.0
                if decision.steer_correction != 0:
                    steer = decision.steer_correction
                elif has_lane and lane_info.detected:
                    steer = lat_ctrl.compute_from_offset(
                        lane_info.center_offset, ego_state.speed, dt,
                    )

                # Build command
                cmd = VehicleCommandBuilder.from_controllers(
                    throttle=throttle, brake=brake,
                    steer=steer, steer_correction=0.0,
                )

                # Override for emergency states
                if decision.state == DrivingState.EMERGENCY_BRAKE:
                    cmd = VehicleCommandBuilder.emergency_stop()
                elif decision.state == DrivingState.STOP:
                    cmd = VehicleCommandBuilder.build(throttle=0, steer=steer, brake=0.6)

                ego.apply_command(cmd)
                recorder.record(cmd, source=decision.rule_name)

                # 5. SPECTATOR — camera follows car
                ego.update_spectator(bridge.world)

                # 6. DISPLAY — render output
                display = camera_frame.copy()

                if show_perception:
                    if has_lane and lane_info.detected:
                        display = lane_detector.draw_overlay(display, lane_info)
                    if has_objdet and detections:
                        display = obj_detector.draw(display, detections)

                elapsed = time.perf_counter() - loop_start
                fps = 1.0 / elapsed if elapsed > 0 else 0

                if show_hud_flag:
                    display = draw_hud(
                        display, ego_state, decision.state,
                        decision.rule_name, decision.target_speed,
                        tick, fps,
                        sensors.collision_count, sensors.lane_invasion_count,
                    )

                # Save video
                if args.output:
                    if writer is None:
                        h, w = display.shape[:2]
                        writer = cv2.VideoWriter(
                            args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                            args.tick_rate, (w, h),
                        )
                    writer.write(display)

            # Show frame
            cv2.imshow(window, display)

            # ── Controls ──────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break
            elif key == ord("h"):
                show_hud_flag = not show_hud_flag
            elif key == ord("p"):
                show_perception = not show_perception
                print(f"  Perception: {'ON' if show_perception else 'OFF'}")
            elif key == ord(" "):
                paused = not paused
                print(f"  {'⏸ Paused' if paused else '▶ Resumed'}")
            elif key == ord("r"):
                # Reset ego to spawn
                if ego.spawn_transform:
                    t = ego.spawn_transform
                    ego.teleport(t.location.x, t.location.y, t.location.z,
                                 t.rotation.yaw)
                    long_ctrl.reset()
                    lat_ctrl.reset()
                    print("  🔄 Reset to spawn")
            elif key == ord("w"):
                weather_idx = (weather_idx + 1) % len(WEATHER_CYCLE)
                bridge.set_weather(WEATHER_CYCLE[weather_idx])
                print(f"  🌤 Weather: {WEATHER_CYCLE[weather_idx]}")

            # Stop if max ticks
            if args.max_ticks and tick >= args.max_ticks:
                print(f"\n⏱ Max ticks ({args.max_ticks}) reached.")
                break

    except KeyboardInterrupt:
        print("\n⏹ Interrupted.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise
    finally:
        # ── Cleanup ───────────────────────────────────────────────────────
        if writer:
            writer.release()
        sensors.destroy_all()
        ego.destroy()
        bridge.disconnect()
        cv2.destroyAllWindows()

        print(f"\n✅ Simulation complete.")
        print(f"   Ticks: {tick}")
        print(f"   Collisions: {sensors.collision_count}")
        print(f"   Lane Invasions: {sensors.lane_invasion_count}")
        print(f"   Avg Throttle: {recorder.average_throttle():.2f}")
        print(f"   Avg Steer: {recorder.average_steer():.3f}")


if __name__ == "__main__":
    main()
