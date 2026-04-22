"""
tests.test_integration_scenarios — Scenario-based integration tests.

Simulates full decision→control pipelines for each ADAS scenario WITHOUT
requiring CARLA. Uses synthetic WorldSnapshots to verify end-to-end behavior.

Scenarios:
    1. Pedestrian Crossing (TC-PED-001 through TC-PED-003)
    2. Traffic Jam (TC-TJ-001 through TC-TJ-003)
    3. Stop Sign / Red Light (TC-SS-001 through TC-SS-003)
    4. Lane Departure (TC-LD-001, TC-LD-002)
"""

from __future__ import annotations

import math
import time
from typing import List

import pytest
import numpy as np

from antigravity.common.data_classes import (
    BoundingBox,
    DetectedObject,
    DrivingState,
    EgoState,
    LaneInfo,
    ObjectClass,
    SignType,
    VehicleCommand,
    WorldSnapshot,
)
from antigravity.planning.behavioral_planner import BehavioralPlanner
from antigravity.planning.decision_engine import Decision
from antigravity.control.longitudinal import LongitudinalController, LongitudinalConfig
from antigravity.control.lateral import LateralController, LateralConfig
from antigravity.control.vehicle_command import VehicleCommandBuilder, CommandRecorder


# ─── Helpers ──────────────────────────────────────────────────────────────────


def mk_ego(speed: float = 0.0, x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> EgoState:
    return EgoState(speed=speed, x=x, y=y, z=0, yaw=yaw)


def mk_obj(cls: ObjectClass, dist: float, conf: float = 0.9,
            sign_type: SignType | None = None, rel_vel: float = 0.0) -> DetectedObject:
    return DetectedObject(
        object_class=cls,
        bbox=BoundingBox(x_min=100, y_min=100, x_max=200, y_max=200),
        confidence=conf,
        distance=dist,
        sign_type=sign_type,
        relative_velocity=rel_vel,
    )


def mk_snapshot(
    speed: float = 0.0,
    objects: list | None = None,
    traffic_light: str | None = None,
    speed_limit: float = 50.0,
    lane_detected: bool = False,
    center_offset: float = 0.0,
    curvature: float = 0.0,
) -> WorldSnapshot:
    return WorldSnapshot(
        timestamp=0.0,
        ego=mk_ego(speed),
        objects=objects or [],
        traffic_light_state=traffic_light,
        speed_limit=speed_limit,
        lanes=LaneInfo(
            detected=lane_detected,
            center_offset=center_offset,
            curvature=curvature,
        ),
    )


def run_pipeline_ticks(
    planner: BehavioralPlanner,
    long_ctrl: LongitudinalController,
    snapshots: List[WorldSnapshot],
    dt: float = 0.05,
) -> List[dict]:
    """Run N ticks of the planner+controller pipeline, return records."""
    records = []
    for snap in snapshots:
        decision = planner.decide(snap)
        throttle, brake = long_ctrl.compute(decision.target_speed, snap.ego.speed, dt)
        records.append({
            "state": decision.state,
            "rule": decision.rule_name,
            "target_speed": decision.target_speed,
            "throttle": throttle,
            "brake": brake,
            "steer_correction": decision.steer_correction,
            "reason": decision.reason,
        })
    return records


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SCENARIO 1: Pedestrian Crossing
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestPedestrianScenario:
    """TC-PED-001 through TC-PED-003."""

    def test_ped_close_triggers_brake(self):
        """TC-PED-001: Pedestrian at 10m → brake applied."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(
            speed=13.89,  # 50 km/h
            objects=[mk_obj(ObjectClass.PEDESTRIAN, 10.0)],
        )
        decision = planner.decide(snap)
        assert decision.state in (DrivingState.STOP, DrivingState.EMERGENCY_BRAKE, DrivingState.LANE_FOLLOW)
        assert decision.target_speed < 13.0  # must decelerate

    def test_ped_very_close_emergency(self):
        """TC-PED-001: Pedestrian at 5m with ego at 20 m/s → emergency brake."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(
            speed=20.0,
            objects=[mk_obj(ObjectClass.PEDESTRIAN, 5.0)],
        )
        decision = planner.decide(snap)
        # TTC = 5/20 = 0.25s < 1.5s → emergency
        assert decision.state == DrivingState.EMERGENCY_BRAKE
        assert decision.brake_force == 1.0

    def test_ped_far_no_reaction(self):
        """Pedestrian at 30m should NOT trigger pedestrian brake rule."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(
            speed=13.89,
            objects=[mk_obj(ObjectClass.PEDESTRIAN, 30.0)],
        )
        decision = planner.decide(snap)
        # Should be lane follow, not braking
        assert decision.state == DrivingState.LANE_FOLLOW
        assert decision.target_speed > 10.0

    def test_ped_clears_resumes_cruising(self):
        """TC-PED-002: After pedestrian clears, resume lane follow."""
        planner = BehavioralPlanner()

        # Tick 1: pedestrian close → brake
        snap1 = mk_snapshot(speed=10.0, objects=[mk_obj(ObjectClass.PEDESTRIAN, 8.0)])
        d1 = planner.decide(snap1)
        assert d1.target_speed < 10.0

        # Tick 2: pedestrian gone → resume
        snap2 = mk_snapshot(speed=5.0, objects=[], speed_limit=50.0)
        d2 = planner.decide(snap2)
        assert d2.state == DrivingState.LANE_FOLLOW
        assert d2.target_speed > 10.0

    def test_ped_nearest_prioritized(self):
        """TC-PED-003: Multiple pedestrians — nearest drives the decision."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(
            speed=15.0,
            objects=[
                mk_obj(ObjectClass.PEDESTRIAN, 25.0),
                mk_obj(ObjectClass.PEDESTRIAN, 5.0),    # nearest
                mk_obj(ObjectClass.PEDESTRIAN, 40.0),
            ],
        )
        decision = planner.decide(snap)
        # TTC = 5/15 = 0.33s → emergency brake
        assert decision.state == DrivingState.EMERGENCY_BRAKE

    def test_ped_pipeline_full(self):
        """Full pipeline: pedestrian approach → brake → stop."""
        planner = BehavioralPlanner()
        long_ctrl = LongitudinalController(LongitudinalConfig(
            kp=1.0, ki=0.0, kd=0.0, dead_band=0.0,
            throttle_ramp_rate=10.0, brake_ramp_rate=10.0,
        ))

        # Simulate pedestrian getting closer
        snapshots = [
            mk_snapshot(speed=13.89, objects=[mk_obj(ObjectClass.PEDESTRIAN, 30.0)]),
            mk_snapshot(speed=12.0, objects=[mk_obj(ObjectClass.PEDESTRIAN, 20.0)]),
            mk_snapshot(speed=10.0, objects=[mk_obj(ObjectClass.PEDESTRIAN, 12.0)]),
            mk_snapshot(speed=8.0, objects=[mk_obj(ObjectClass.PEDESTRIAN, 6.0)]),
            mk_snapshot(speed=4.0, objects=[mk_obj(ObjectClass.PEDESTRIAN, 3.0)]),
        ]

        records = run_pipeline_ticks(planner, long_ctrl, snapshots)

        # First tick: cruising, last tick: heavy braking
        assert records[0]["brake"] < records[-1]["brake"]
        # Final state should be braking
        assert records[-1]["brake"] > 0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SCENARIO 2: Traffic Jam
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestTrafficJamScenario:
    """TC-TJ-001 through TC-TJ-003."""

    def test_congestion_entry(self):
        """TC-TJ-001: Slow vehicle < 15m at low speed → traffic jam."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(
            speed=5.0,  # 18 km/h < 30, TTC=14/5=2.8s > 1.5s
            objects=[mk_obj(ObjectClass.VEHICLE, 14.0)],
        )
        decision = planner.decide(snap)
        assert decision.state == DrivingState.TRAFFIC_JAM

    def test_safe_follow_before_jam(self):
        """TC-TJ-001 transition: at higher speed, SafeFollowRule fires before traffic jam."""
        planner = BehavioralPlanner()
        # Speed > 30 km/h but close vehicle → safe follow, not TJ
        snap = mk_snapshot(
            speed=12.0,  # 43.2 km/h > 30
            objects=[mk_obj(ObjectClass.VEHICLE, 10.0)],
        )
        decision = planner.decide(snap)
        # Should be safe follow (vehicle within 2-second gap = 24m)
        assert decision.rule_name in ("safe_follow", "emergency_brake")
        assert decision.target_speed < 12.0

    def test_stop_and_go(self):
        """TC-TJ-002: Alternating speed of lead vehicle."""
        planner = BehavioralPlanner()
        long_ctrl = LongitudinalController(LongitudinalConfig(
            kp=0.8, ki=0.1, kd=0.05, dead_band=0.0,
            throttle_ramp_rate=2.0, brake_ramp_rate=4.0,
        ))

        # Alternate: vehicle close/far
        snapshots = [
            mk_snapshot(speed=5.0, objects=[mk_obj(ObjectClass.VEHICLE, 8.0)]),
            mk_snapshot(speed=3.0, objects=[mk_obj(ObjectClass.VEHICLE, 5.0)]),
            mk_snapshot(speed=0.5, objects=[mk_obj(ObjectClass.VEHICLE, 3.0)]),
            mk_snapshot(speed=0.5, objects=[mk_obj(ObjectClass.VEHICLE, 10.0)]),
            mk_snapshot(speed=4.0, objects=[mk_obj(ObjectClass.VEHICLE, 12.0)]),
        ]

        records = run_pipeline_ticks(planner, long_ctrl, snapshots)

        # Check smoothness: throttle changes should be rate-limited
        for i in range(1, len(records)):
            throttle_delta = abs(records[i]["throttle"] - records[i-1]["throttle"])
            assert throttle_delta < 0.15, f"Throttle jerk at tick {i}: {throttle_delta}"

    def test_traffic_clears(self):
        """TC-TJ-003: Traffic clears → resume cruising."""
        planner = BehavioralPlanner()

        # Tick 1: traffic jam
        snap1 = mk_snapshot(speed=5.0, objects=[mk_obj(ObjectClass.VEHICLE, 8.0)])
        d1 = planner.decide(snap1)
        assert d1.state == DrivingState.TRAFFIC_JAM

        # Tick 2: vehicle gone → lane follow
        snap2 = mk_snapshot(speed=5.0, objects=[], speed_limit=60.0)
        d2 = planner.decide(snap2)
        assert d2.state == DrivingState.LANE_FOLLOW
        assert d2.target_speed > 10.0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SCENARIO 3: Stop Sign / Red Light
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestStopSignScenario:
    """TC-SS-001 through TC-SS-003."""

    def test_stop_sign_detected(self):
        """TC-SS-001: Stop sign within 25m → STOP state."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(
            speed=13.89,
            objects=[mk_obj(ObjectClass.TRAFFIC_SIGN, 20.0, sign_type=SignType.STOP)],
        )
        decision = planner.decide(snap)
        assert decision.state == DrivingState.STOP
        assert decision.target_speed == 0.0

    def test_red_light(self):
        """TC-SS-002: Red traffic light → STOP state."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(speed=13.89, traffic_light="RED")
        decision = planner.decide(snap)
        assert decision.state == DrivingState.STOP

    def test_green_light_no_stop(self):
        """Green light should NOT trigger stop."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(speed=13.89, traffic_light="GREEN")
        decision = planner.decide(snap)
        assert decision.state != DrivingState.STOP

    def test_speed_over_limit(self):
        """TC-SS-003: Speeding → SpeedSignRule fires."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(speed=19.44, speed_limit=50.0)  # 70 km/h in 50 zone
        decision = planner.decide(snap)
        assert decision.rule_name == "speed_sign"
        assert decision.target_speed < 15.0  # should target 50 km/h ≈ 13.89 m/s

    def test_speed_compliance_pipeline(self):
        """TC-SS-003: Full pipeline — decelerate to speed limit."""
        planner = BehavioralPlanner()
        long_ctrl = LongitudinalController(LongitudinalConfig(
            kp=1.0, ki=0.0, kd=0.0, dead_band=0.0,
            throttle_ramp_rate=10.0, brake_ramp_rate=10.0,
        ))

        # Ego at 70 km/h in 50 zone
        snap = mk_snapshot(speed=19.44, speed_limit=50.0)
        records = run_pipeline_ticks(planner, long_ctrl, [snap] * 5)

        # Brake should be applied
        assert any(r["brake"] > 0 for r in records)
        # Target speed should be ~13.89 m/s
        assert all(abs(r["target_speed"] - 13.89) < 0.5 for r in records)

    def test_stop_sign_pipeline(self):
        """TC-SS-001: Full pipeline — approach stop sign and brake to zero."""
        planner = BehavioralPlanner()
        long_ctrl = LongitudinalController(LongitudinalConfig(
            kp=1.0, ki=0.0, kd=0.0, dead_band=0.0,
            throttle_ramp_rate=10.0, brake_ramp_rate=10.0,
        ))

        snapshots = [
            mk_snapshot(speed=13.89, objects=[mk_obj(ObjectClass.TRAFFIC_SIGN, 24.0, sign_type=SignType.STOP)]),
            mk_snapshot(speed=10.0, objects=[mk_obj(ObjectClass.TRAFFIC_SIGN, 15.0, sign_type=SignType.STOP)]),
            mk_snapshot(speed=5.0, objects=[mk_obj(ObjectClass.TRAFFIC_SIGN, 8.0, sign_type=SignType.STOP)]),
        ]

        records = run_pipeline_ticks(planner, long_ctrl, snapshots)
        # All ticks should command braking with target = 0
        for r in records:
            assert r["state"] == DrivingState.STOP
            assert r["target_speed"] == 0.0
            assert r["brake"] > 0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SCENARIO 4: Lane Departure
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestLaneDepartureScenario:
    """TC-LD-001 and TC-LD-002."""

    def test_drift_right_corrects_left(self):
        """TC-LD-001: 0.5m right drift → steer left (negative)."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(
            speed=13.89,
            lane_detected=True,
            center_offset=0.5,
            speed_limit=50.0,
        )
        decision = planner.decide(snap)
        assert decision.rule_name == "lane_correction"
        assert decision.steer_correction < 0  # steer left

    def test_drift_left_corrects_right(self):
        """TC-LD-001: Drift left → steer right (positive)."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(
            speed=13.89,
            lane_detected=True,
            center_offset=-0.5,
            speed_limit=50.0,
        )
        decision = planner.decide(snap)
        assert decision.steer_correction > 0  # steer right

    def test_small_offset_no_correction(self):
        """Small offset (< 0.3m) should NOT trigger lane correction."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(
            speed=13.89,
            lane_detected=True,
            center_offset=0.2,
            speed_limit=50.0,
        )
        decision = planner.decide(snap)
        assert decision.rule_name != "lane_correction"

    def test_curve_speed_reduction(self):
        """TC-LD-002: High curvature → reduce speed."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(
            speed=16.67,  # 60 km/h
            lane_detected=True,
            curvature=0.01,  # sharp curve
            speed_limit=60.0,
        )
        decision = planner.decide(snap)
        assert decision.rule_name == "curve_speed"
        assert decision.target_speed < 16.0

    def test_lane_correction_with_lateral_ctrl(self):
        """TC-LD-001: Full pipeline with lateral controller."""
        planner = BehavioralPlanner()
        lat_ctrl = LateralController(LateralConfig(
            lane_offset_gain=1.0, max_steer_rate=100.0
        ))

        snap = mk_snapshot(speed=13.89, lane_detected=True, center_offset=0.5, speed_limit=50.0)
        decision = planner.decide(snap)

        # Use lateral controller with the offset
        steer = lat_ctrl.compute_from_offset(snap.lanes.center_offset, snap.ego.speed)

        # Both should agree on direction
        assert steer < 0  # left for right drift
        assert decision.steer_correction < 0

    def test_no_lanes_no_correction(self):
        """TC-LD-F01: No lanes detected → no lane correction rule fires."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(
            speed=13.89,
            lane_detected=False,
            center_offset=1.0,  # large offset, but no detection
        )
        decision = planner.decide(snap)
        assert decision.rule_name != "lane_correction"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Performance Benchmarks
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestPerformance:
    """Verify latency and throughput requirements."""

    def test_decision_engine_latency(self):
        """Decision engine should complete in < 5ms per tick."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(
            speed=13.89,
            objects=[
                mk_obj(ObjectClass.VEHICLE, 20.0),
                mk_obj(ObjectClass.PEDESTRIAN, 30.0),
            ],
            lane_detected=True,
            center_offset=0.3,
        )

        # Warmup
        for _ in range(10):
            planner.decide(snap)

        # Benchmark
        times = []
        for _ in range(100):
            t0 = time.perf_counter()
            planner.decide(snap)
            times.append((time.perf_counter() - t0) * 1000)

        avg_ms = sum(times) / len(times)
        max_ms = max(times)
        assert avg_ms < 5.0, f"Avg decision latency {avg_ms:.2f}ms > 5ms"
        assert max_ms < 10.0, f"Max decision latency {max_ms:.2f}ms > 10ms"

    def test_pid_controller_latency(self):
        """PID compute should complete in < 1ms."""
        ctrl = LongitudinalController()

        times = []
        for _ in range(1000):
            t0 = time.perf_counter()
            ctrl.compute(13.89, 10.0, 0.05)
            times.append((time.perf_counter() - t0) * 1000)

        avg_ms = sum(times) / len(times)
        assert avg_ms < 1.0, f"Avg PID latency {avg_ms:.3f}ms > 1ms"

    def test_lateral_controller_latency(self):
        """Lateral controller should complete in < 1ms."""
        ctrl = LateralController()

        times = []
        for _ in range(1000):
            t0 = time.perf_counter()
            ctrl.compute(0, 0, 0, 10, 10, 2, 0.5)
            times.append((time.perf_counter() - t0) * 1000)

        avg_ms = sum(times) / len(times)
        assert avg_ms < 1.0, f"Avg lateral latency {avg_ms:.3f}ms > 1ms"

    def test_audit_trail_bounded(self):
        """Audit trail should not grow unbounded."""
        planner = BehavioralPlanner()
        snap = mk_snapshot(speed=10.0)

        for _ in range(1000):
            planner.decide(snap)

        assert len(planner.audit_trail) <= 500

    def test_command_recorder_bounded(self):
        """Command recorder should respect max_size."""
        rec = CommandRecorder(max_size=100)
        for _ in range(500):
            rec.record(VehicleCommand(throttle=0.5))
        assert len(rec.history) <= 100
