"""
antigravity.control.lateral — Production Stanley + PID lateral controller.

Implements the Stanley steering controller (front-axle referenced) enhanced with:

    1. Heading error PID   — PID on heading error for smooth convergence
    2. Cross-track damping — Damped cross-track correction avoids oscillation
    3. Speed-adaptive gain — Looser correction at high speed for comfort
    4. Steering rate limit  — Prevents violent steering jerks
    5. Return-to-center    — Smoothly decays steering toward zero
    6. Lane offset input   — Direct lane-centering from perception

Stanley control law:
    δ = heading_error + atan2(k · cross_track_error, k_soft + v)

    Where:
        δ             = steering angle
        heading_error = target_heading - ego_yaw (normalized to [-π, π])
        k             = cross-track gain
        k_soft        = softening constant (prevents division by zero at v=0)
        v             = ego speed

Enhanced with:
    - PID on heading error for integral/derivative corrections
    - Steering rate limiting for smooth output
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import structlog

logger = structlog.get_logger(__name__)


# ─── Configuration ────────────────────────────────────────────────────────────


@dataclass
class LateralConfig:
    """
    Tuning parameters for the lateral (steering) controller.

    Gain tuning guide:
    ┌──────────┬──────────────────────────────────────────────────────────────┐
    │ Param    │ Effect                                                      │
    ├──────────┼──────────────────────────────────────────────────────────────┤
    │ k ↑      │ Stronger cross-track correction (lane centering)            │
    │ k_soft ↑ │ Weaker correction at low speed (more stable at standstill)  │
    │ kp_h ↑   │ Faster heading alignment, but may oscillate                 │
    │ ki_h ↑   │ Eliminates persistent heading drift                         │
    │ kd_h ↑   │ Dampens heading oscillation                                 │
    │ rate ↑   │ Allows faster steering changes (less smooth)                │
    └──────────┴──────────────────────────────────────────────────────────────┘

    Recommended values:
        Highway:   k=0.3, kp_heading=1.0, max_steer_rate=0.5
        Urban:     k=0.5, kp_heading=1.2, max_steer_rate=1.5
        CARLA:     k=0.5, kp_heading=1.0, max_steer_rate=1.0  (default)
    """
    # Stanley cross-track gains
    k: float = 0.5
    k_soft: float = 1.0

    # Heading error PID gains
    kp_heading: float = 1.0
    ki_heading: float = 0.02
    kd_heading: float = 0.1

    # Output limits
    max_steer: float = 1.0        # normalized [-1, 1]

    # Steering rate limiter: max change per second
    max_steer_rate: float = 1.0   # units/s

    # Heading integral clamp
    heading_integral_max: float = 0.5

    # Speed-adaptive gain: reduce cross-track correction at high speed
    speed_adaptive: bool = True
    speed_ref: float = 10.0       # reference speed for gain scaling (m/s)

    # Lane offset direct input gain
    lane_offset_gain: float = 0.5

    # Return-to-center rate when no correction needed
    center_decay: float = 0.9     # per-tick multiplier (1.0 = no decay)


# ─── Controller ───────────────────────────────────────────────────────────────


class LateralController:
    """
    Stanley + PID lateral (steering) controller.

    Supports two modes:
        1. Trajectory following — pass target point + heading
        2. Lane centering      — pass lane center_offset directly

    Usage (trajectory):
        steer = ctrl.compute(ego_x, ego_y, ego_yaw, ego_speed,
                             target_x, target_y, target_heading)

    Usage (lane centering):
        steer = ctrl.compute_from_offset(center_offset, ego_speed)
    """

    def __init__(self, config: LateralConfig | None = None, **kwargs) -> None:
        self._cfg = config or LateralConfig(**{
            k: v for k, v in kwargs.items() if hasattr(LateralConfig, k)
        })

        # Heading PID state
        self._heading_integral: float = 0.0
        self._prev_heading_error: float = 0.0

        # Output smoothing
        self._prev_steer: float = 0.0

    def compute(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        ego_speed: float,
        target_x: float,
        target_y: float,
        target_heading: float,
        dt: float = 0.05,
    ) -> float:
        """
        Compute steering from ego state and a trajectory target point.

        Args:
            ego_x, ego_y: Current world position (m).
            ego_yaw: Current heading (radians, 0 = east, CCW positive).
            ego_speed: Current speed (m/s).
            target_x, target_y: Target trajectory point (m).
            target_heading: Desired heading at the target (radians).
            dt: Time step (s).

        Returns:
            Steering command in [-1.0, 1.0]. Negative = left, positive = right.
        """
        # ── Heading error ─────────────────────────────────────────────────
        heading_error = _normalize_angle(target_heading - ego_yaw)

        # ── Heading error PID ─────────────────────────────────────────────
        heading_correction = self._heading_pid(heading_error, dt)

        # ── Cross-track error (signed) ────────────────────────────────────
        dx = target_x - ego_x
        dy = target_y - ego_y
        cross_track_error = dy * math.cos(ego_yaw) - dx * math.sin(ego_yaw)

        # ── Speed-adaptive gain ───────────────────────────────────────────
        k_effective = self._cfg.k
        if self._cfg.speed_adaptive and ego_speed > 0.1:
            k_effective = self._cfg.k * (self._cfg.speed_ref / (ego_speed + self._cfg.speed_ref))

        # ── Stanley cross-track correction ────────────────────────────────
        cross_track_correction = math.atan2(
            k_effective * cross_track_error,
            self._cfg.k_soft + ego_speed,
        )

        # ── Combine ──────────────────────────────────────────────────────
        raw_steer = heading_correction + cross_track_correction

        # ── Rate limit + clamp ────────────────────────────────────────────
        steer = self._smooth_output(raw_steer, dt)

        return steer

    def compute_from_offset(
        self,
        center_offset: float,
        ego_speed: float,
        dt: float = 0.05,
    ) -> float:
        """
        Compute steering correction from lane center offset.

        This is a simpler interface when only lane offset is available
        (no full trajectory).

        Args:
            center_offset: Distance from lane center (m). Positive = right of center.
            ego_speed: Current speed (m/s).
            dt: Time step (s).

        Returns:
            Steering command in [-1.0, 1.0].
        """
        # Proportional correction based on offset
        correction = -center_offset * self._cfg.lane_offset_gain

        # Speed-adaptive damping
        if self._cfg.speed_adaptive and ego_speed > 1.0:
            damping = self._cfg.speed_ref / (ego_speed + self._cfg.speed_ref)
            correction *= damping

        raw_steer = _clamp(correction, -self._cfg.max_steer, self._cfg.max_steer)
        steer = self._smooth_output(raw_steer, dt)

        return steer

    def reset(self) -> None:
        """Reset all controller state."""
        self._heading_integral = 0.0
        self._prev_heading_error = 0.0
        self._prev_steer = 0.0

    @property
    def config(self) -> LateralConfig:
        return self._cfg

    # ── Internal ──────────────────────────────────────────────────────────

    def _heading_pid(self, heading_error: float, dt: float) -> float:
        """PID on heading error for smooth convergence."""
        # Proportional
        p = self._cfg.kp_heading * heading_error

        # Integral
        self._heading_integral += heading_error * dt
        self._heading_integral = _clamp(
            self._heading_integral,
            -self._cfg.heading_integral_max,
            self._cfg.heading_integral_max,
        )
        i = self._cfg.ki_heading * self._heading_integral

        # Derivative
        d_raw = (heading_error - self._prev_heading_error) / dt if dt > 0 else 0.0
        self._prev_heading_error = heading_error
        d = self._cfg.kd_heading * d_raw

        return p + i + d

    def _smooth_output(self, raw_steer: float, dt: float) -> float:
        """Apply rate limiting and clamping to the steering output."""
        max_change = self._cfg.max_steer_rate * dt
        delta = raw_steer - self._prev_steer

        if abs(delta) > max_change:
            delta = max_change if delta > 0 else -max_change

        steer = self._prev_steer + delta
        steer = _clamp(steer, -self._cfg.max_steer, self._cfg.max_steer)
        self._prev_steer = steer

        return steer


# ─── Utilities ────────────────────────────────────────────────────────────────


def _normalize_angle(angle: float) -> float:
    """Normalize angle to [-π, π]."""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(value, hi))
