"""
Tests for the vehicle control system.

Covers:
- LongitudinalController: PID correctness, anti-windup, rate limiting, dead band
- LateralController: heading error, cross-track, lane-offset mode, rate limiting
- VehicleCommandBuilder: safety invariants, factory methods
- CommandRecorder: history, averages
- Integration: multi-step simulation convergence
"""

import math

import pytest

from antigravity.control.longitudinal import LongitudinalController, LongitudinalConfig
from antigravity.control.lateral import LateralController, LateralConfig
from antigravity.control.vehicle_command import (
    VehicleCommandBuilder,
    CommandRecorder,
)
from antigravity.common.data_classes import VehicleCommand


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Longitudinal Controller
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestLongitudinalController:
    """PID speed controller tests."""

    def test_throttle_when_below_target(self) -> None:
        """Should apply throttle when current speed < target."""
        ctrl = LongitudinalController(LongitudinalConfig(kp=1.0, ki=0.0, kd=0.0))
        throttle, brake = ctrl.compute(target_speed=10.0, current_speed=5.0)
        assert throttle > 0
        assert brake == 0.0

    def test_brake_when_above_target(self) -> None:
        """Should apply brake when current speed > target."""
        ctrl = LongitudinalController(LongitudinalConfig(kp=1.0, ki=0.0, kd=0.0))
        throttle, brake = ctrl.compute(target_speed=5.0, current_speed=10.0)
        assert throttle == 0.0
        assert brake > 0

    def test_near_zero_at_target(self) -> None:
        """Should output near-zero when at target (within dead band)."""
        cfg = LongitudinalConfig(kp=1.0, ki=0.0, kd=0.0, dead_band=0.2)
        ctrl = LongitudinalController(cfg)
        throttle, brake = ctrl.compute(target_speed=10.0, current_speed=10.0)
        assert throttle == 0.0
        assert brake == 0.0

    def test_throttle_capped(self) -> None:
        """Throttle should never exceed max_throttle."""
        cfg = LongitudinalConfig(kp=10.0, ki=0.0, kd=0.0, max_throttle=0.5)
        ctrl = LongitudinalController(cfg)
        # Run a few steps to pass rate limiter
        for _ in range(20):
            throttle, _ = ctrl.compute(target_speed=100.0, current_speed=0.0)
        assert throttle <= 0.5 + 1e-6

    def test_brake_capped(self) -> None:
        """Brake should never exceed max_brake."""
        cfg = LongitudinalConfig(kp=10.0, ki=0.0, kd=0.0, max_brake=0.5)
        ctrl = LongitudinalController(cfg)
        for _ in range(20):
            _, brake = ctrl.compute(target_speed=0.0, current_speed=100.0)
        assert brake <= 0.5 + 1e-6

    def test_anti_windup(self) -> None:
        """Integral should not exceed clamp limits."""
        cfg = LongitudinalConfig(kp=0.0, ki=1.0, kd=0.0, integral_max=5.0)
        ctrl = LongitudinalController(cfg)
        # Sustained large error
        for _ in range(1000):
            ctrl.compute(target_speed=100.0, current_speed=0.0, dt=0.05)
        assert ctrl.integral <= 5.0

    def test_reset_clears_state(self) -> None:
        """reset() should zero all internal state."""
        ctrl = LongitudinalController()
        ctrl.compute(10.0, 5.0)
        ctrl.reset()
        assert ctrl.integral == 0.0

    def test_rate_limiting_smooths_output(self) -> None:
        """Output should change gradually due to rate limiting."""
        cfg = LongitudinalConfig(kp=5.0, ki=0.0, kd=0.0, throttle_ramp_rate=1.0)
        ctrl = LongitudinalController(cfg)
        t1, _ = ctrl.compute(target_speed=50.0, current_speed=0.0, dt=0.05)
        t2, _ = ctrl.compute(target_speed=50.0, current_speed=0.0, dt=0.05)
        # First tick: limited by ramp rate (1.0 * 0.05 = 0.05)
        assert t1 <= 0.1
        # Output should increase gradually
        assert t2 >= t1

    def test_dead_band_suppresses_jitter(self) -> None:
        """Tiny errors within dead band should produce zero output."""
        cfg = LongitudinalConfig(kp=1.0, ki=0.0, kd=0.0, dead_band=0.5)
        ctrl = LongitudinalController(cfg)
        throttle, brake = ctrl.compute(target_speed=10.0, current_speed=9.8)
        assert throttle == 0.0
        assert brake == 0.0

    def test_derivative_filtering(self) -> None:
        """D term with filtering should be smoother than raw."""
        cfg_raw = LongitudinalConfig(kp=0.0, ki=0.0, kd=1.0, derivative_alpha=0.0, dead_band=0.0)
        cfg_filt = LongitudinalConfig(kp=0.0, ki=0.0, kd=1.0, derivative_alpha=0.8, dead_band=0.0)

        ctrl_raw = LongitudinalController(cfg_raw)
        ctrl_filt = LongitudinalController(cfg_filt)

        # Large sudden error change
        ctrl_raw.compute(0, 0, dt=0.05)
        ctrl_filt.compute(0, 0, dt=0.05)

        t_raw, _ = ctrl_raw.compute(10, 0, dt=0.05)
        t_filt, _ = ctrl_filt.compute(10, 0, dt=0.05)

        # Filtered should be smaller (more damped)
        assert t_filt <= t_raw

    def test_convergence_simulation(self) -> None:
        """PID should converge within reasonable time in a simple simulation."""
        ctrl = LongitudinalController(LongitudinalConfig(
            kp=0.8, ki=0.1, kd=0.05, dead_band=0.0,
            throttle_ramp_rate=5.0, brake_ramp_rate=5.0,
        ))
        target = 10.0  # m/s
        speed = 0.0
        dt = 0.05
        mass = 1500.0  # kg (rough car mass)
        drag = 0.3

        for _ in range(400):  # 20 seconds
            throttle, brake = ctrl.compute(target, speed, dt)
            force = throttle * 5000 - brake * 8000 - drag * speed * speed
            accel = force / mass
            speed += accel * dt
            speed = max(0, speed)

        # Should be within 20% of target after 20 seconds
        assert abs(speed - target) < target * 0.2


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Lateral Controller
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestLateralController:
    """Stanley + PID steering controller tests."""

    def test_zero_steer_when_aligned(self) -> None:
        """No steering when perfectly on trajectory."""
        ctrl = LateralController(LateralConfig(max_steer_rate=100.0))
        steer = ctrl.compute(
            ego_x=0, ego_y=0, ego_yaw=0, ego_speed=10,
            target_x=10, target_y=0, target_heading=0,
        )
        assert abs(steer) < 0.15

    def test_steer_corrects_heading_error(self) -> None:
        """Should steer to match target heading."""
        ctrl = LateralController(LateralConfig(max_steer_rate=100.0))
        steer = ctrl.compute(
            ego_x=0, ego_y=0, ego_yaw=0, ego_speed=10,
            target_x=10, target_y=0, target_heading=math.radians(30),
        )
        assert steer > 0

    def test_steer_corrects_cross_track(self) -> None:
        """Should steer toward the trajectory when offset laterally."""
        ctrl = LateralController(LateralConfig(max_steer_rate=100.0))
        steer = ctrl.compute(
            ego_x=0, ego_y=-2, ego_yaw=0, ego_speed=10,
            target_x=10, target_y=0, target_heading=0,
        )
        # Ego is to the left (y=-2), should steer right (positive)
        assert steer > 0

    def test_steer_clamped(self) -> None:
        """Steering should never exceed max_steer."""
        cfg = LateralConfig(max_steer=0.8, max_steer_rate=100.0)
        ctrl = LateralController(cfg)
        steer = ctrl.compute(
            ego_x=0, ego_y=-10, ego_yaw=math.radians(-90), ego_speed=5,
            target_x=10, target_y=0, target_heading=math.radians(90),
        )
        assert abs(steer) <= 0.8 + 1e-6

    def test_rate_limiting(self) -> None:
        """First tick from zero should be rate-limited."""
        cfg = LateralConfig(max_steer_rate=0.5, kp_heading=5.0)
        ctrl = LateralController(cfg)
        steer = ctrl.compute(
            ego_x=0, ego_y=0, ego_yaw=0, ego_speed=10,
            target_x=0, target_y=0, target_heading=math.radians(90),
            dt=0.05,
        )
        # Max change = 0.5 * 0.05 = 0.025
        assert abs(steer) <= 0.03

    def test_lane_offset_mode(self) -> None:
        """compute_from_offset should steer to correct lane offset."""
        ctrl = LateralController(LateralConfig(
            lane_offset_gain=1.0, max_steer_rate=100.0
        ))
        # Offset right → steer left (negative)
        steer = ctrl.compute_from_offset(center_offset=0.5, ego_speed=10, dt=0.05)
        assert steer < 0

        ctrl.reset()

        # Offset left → steer right (positive)
        steer = ctrl.compute_from_offset(center_offset=-0.5, ego_speed=10, dt=0.05)
        assert steer > 0

    def test_reset_clears_state(self) -> None:
        """reset() should zero internal state."""
        ctrl = LateralController()
        ctrl.compute(0, 0, 0, 10, 10, 5, math.radians(30))
        ctrl.reset()
        assert ctrl._prev_steer == 0.0
        assert ctrl._heading_integral == 0.0

    def test_speed_adaptive_gain(self) -> None:
        """Higher speed should produce smaller correction for same error."""
        cfg = LateralConfig(speed_adaptive=True, max_steer_rate=100.0)
        ctrl_slow = LateralController(cfg)
        ctrl_fast = LateralController(cfg)

        steer_slow = ctrl_slow.compute(
            ego_x=0, ego_y=-2, ego_yaw=0, ego_speed=5,
            target_x=10, target_y=0, target_heading=0,
        )
        steer_fast = ctrl_fast.compute(
            ego_x=0, ego_y=-2, ego_yaw=0, ego_speed=30,
            target_x=10, target_y=0, target_heading=0,
        )
        assert abs(steer_fast) < abs(steer_slow)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  VehicleCommandBuilder
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestVehicleCommandBuilder:
    """Command builder safety and correctness tests."""

    def test_values_clamped(self) -> None:
        cmd = VehicleCommandBuilder.build(throttle=1.5, steer=-2.0, brake=3.0)
        assert cmd.throttle <= 1.0
        assert cmd.steer >= -1.0
        assert cmd.brake <= 1.0

    def test_throttle_brake_mutual_exclusion(self) -> None:
        """When brake > 0, throttle must be 0."""
        cmd = VehicleCommandBuilder.build(throttle=0.5, steer=0.0, brake=0.3)
        assert cmd.throttle == 0.0
        assert cmd.brake == 0.3

    def test_emergency_stop(self) -> None:
        cmd = VehicleCommandBuilder.emergency_stop()
        assert cmd.brake == 1.0
        assert cmd.throttle == 0.0
        assert cmd.hand_brake is True

    def test_coast(self) -> None:
        cmd = VehicleCommandBuilder.coast()
        assert cmd.throttle == 0.0
        assert cmd.brake == 0.0

    def test_from_controllers(self) -> None:
        cmd = VehicleCommandBuilder.from_controllers(
            throttle=0.5, brake=0.0, steer=0.3, steer_correction=-0.1,
        )
        assert abs(cmd.steer - 0.2) < 1e-6
        assert cmd.throttle == 0.5

    def test_negative_values_clamped_to_zero(self) -> None:
        cmd = VehicleCommandBuilder.build(throttle=-0.5, brake=-0.5)
        assert cmd.throttle == 0.0
        assert cmd.brake == 0.0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CommandRecorder
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestCommandRecorder:
    """Command history recorder tests."""

    def test_records_commands(self) -> None:
        rec = CommandRecorder(max_size=100)
        cmd = VehicleCommand(throttle=0.5, steer=0.1, brake=0.0)
        rec.record(cmd, source="pid")
        assert len(rec.history) == 1
        assert rec.last.throttle == 0.5
        assert rec.last.source == "pid"

    def test_max_size_respected(self) -> None:
        rec = CommandRecorder(max_size=5)
        for i in range(10):
            rec.record(VehicleCommand(throttle=i * 0.1))
        assert len(rec.history) == 5

    def test_average_throttle(self) -> None:
        rec = CommandRecorder()
        for _ in range(10):
            rec.record(VehicleCommand(throttle=0.5))
        assert abs(rec.average_throttle(last_n=10) - 0.5) < 1e-6

    def test_clear(self) -> None:
        rec = CommandRecorder()
        rec.record(VehicleCommand())
        rec.clear()
        assert len(rec.history) == 0
        assert rec.last is None
