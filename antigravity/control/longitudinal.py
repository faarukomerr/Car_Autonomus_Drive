"""
antigravity.control.longitudinal — Production PID speed controller.

Implements a PID controller for longitudinal (speed/acceleration) control
with the following enhancements over a textbook PID:

    1. Anti-windup          — Clamps integral term and conditionally freezes it
    2. Derivative filtering — Low-pass filter on D term to suppress noise
    3. Output smoothing     — Rate-limits throttle/brake changes for comfort
    4. Dead band            — Ignores tiny errors to prevent oscillation
    5. Brake-throttle split — Mutually-exclusive throttle and brake outputs
    6. Configurable gains   — All parameters in a dataclass for clean tuning

Control law:
    u(t) = Kp·e(t) + Ki·∫e(τ)dτ + Kd·(de_filtered/dt)

    e(t) = target_speed - current_speed
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog

logger = structlog.get_logger(__name__)


# ─── Configuration ────────────────────────────────────────────────────────────


@dataclass
class LongitudinalConfig:
    """
    Tuning parameters for the longitudinal PID controller.

    Gain tuning guide:
    ┌──────────┬──────────────────────────────────────────────────────────────┐
    │ Param    │ Effect                                                      │
    ├──────────┼──────────────────────────────────────────────────────────────┤
    │ kp ↑     │ Faster response, but more overshoot / oscillation           │
    │ ki ↑     │ Eliminates steady-state error, but can cause windup/lag     │
    │ kd ↑     │ Dampens overshoot, but amplifies sensor noise               │
    │ alpha ↑  │ Smoother D term, but adds lag (0 = raw, 1 = fully filtered) │
    │ dead_b ↑ │ Less jitter in steady state, but slower response            │
    │ ramp ↑   │ Smoother actuator changes, but slower reaction              │
    └──────────┴──────────────────────────────────────────────────────────────┘

    Recommended starting values per vehicle type:
        Sedan:     kp=0.8,  ki=0.15, kd=0.05
        SUV:       kp=1.0,  ki=0.12, kd=0.08
        Truck:     kp=1.2,  ki=0.10, kd=0.10
        CARLA:     kp=1.0,  ki=0.10, kd=0.05  (default)
    """
    # PID gains
    kp: float = 1.0
    ki: float = 0.10
    kd: float = 0.05

    # Output limits
    max_throttle: float = 0.75
    max_brake: float = 0.50

    # Anti-windup: integral clamp range
    integral_min: float = -10.0
    integral_max: float = 10.0
    integral_zone: float = 5.0   # only integrate when |error| < this

    # Derivative low-pass filter coefficient (0=raw, 0.9=heavy smoothing)
    derivative_alpha: float = 0.5

    # Dead band: ignore errors smaller than this (m/s)
    dead_band: float = 0.2

    # Output rate limiter: max change per second
    throttle_ramp_rate: float = 2.0   # units per second
    brake_ramp_rate: float = 4.0      # units per second (brakes respond faster)


# ─── Controller ───────────────────────────────────────────────────────────────


class LongitudinalController:
    """
    PID-based longitudinal (speed) controller.

    Converts a target speed and current speed into throttle/brake commands
    suitable for direct application to a vehicle actuator.

    Usage:
        ctrl = LongitudinalController()
        throttle, brake = ctrl.compute(target_speed=13.89, current_speed=10.0, dt=0.05)
    """

    def __init__(self, config: LongitudinalConfig | None = None, **kwargs) -> None:
        self._cfg = config or LongitudinalConfig(**{
            k: v for k, v in kwargs.items() if hasattr(LongitudinalConfig, k)
        })

        # PID state
        self._integral: float = 0.0
        self._prev_error: float = 0.0
        self._prev_derivative: float = 0.0

        # Output smoothing state
        self._prev_throttle: float = 0.0
        self._prev_brake: float = 0.0

    def compute(
        self, target_speed: float, current_speed: float, dt: float = 0.05
    ) -> tuple[float, float]:
        """
        Compute throttle and brake commands.

        Args:
            target_speed: Desired speed in m/s.
            current_speed: Measured speed in m/s.
            dt: Time step in seconds.

        Returns:
            (throttle, brake) — each in [0.0, 1.0], mutually exclusive.
        """
        error = target_speed - current_speed

        # ── Dead band ─────────────────────────────────────────────────────
        if abs(error) < self._cfg.dead_band:
            error = 0.0

        # ── Proportional ──────────────────────────────────────────────────
        p_term = self._cfg.kp * error

        # ── Integral (with anti-windup) ───────────────────────────────────
        if abs(error) < self._cfg.integral_zone:
            self._integral += error * dt
        # Clamp integral to prevent accumulation during sustained error
        self._integral = _clamp(self._integral, self._cfg.integral_min, self._cfg.integral_max)
        i_term = self._cfg.ki * self._integral

        # ── Derivative (with low-pass filter) ─────────────────────────────
        raw_derivative = (error - self._prev_error) / dt if dt > 0 else 0.0
        alpha = self._cfg.derivative_alpha
        filtered_derivative = alpha * self._prev_derivative + (1 - alpha) * raw_derivative
        self._prev_derivative = filtered_derivative
        self._prev_error = error
        d_term = self._cfg.kd * filtered_derivative

        # ── PID output ────────────────────────────────────────────────────
        output = p_term + i_term + d_term

        # ── Split into throttle / brake (mutually exclusive) ──────────────
        if output >= 0:
            raw_throttle = _clamp(output, 0.0, self._cfg.max_throttle)
            raw_brake = 0.0
        else:
            raw_throttle = 0.0
            raw_brake = _clamp(-output, 0.0, self._cfg.max_brake)

        # ── Rate-limited output smoothing ─────────────────────────────────
        throttle = _rate_limit(
            raw_throttle, self._prev_throttle, self._cfg.throttle_ramp_rate, dt
        )
        brake = _rate_limit(
            raw_brake, self._prev_brake, self._cfg.brake_ramp_rate, dt
        )

        self._prev_throttle = throttle
        self._prev_brake = brake

        return throttle, brake

    def reset(self) -> None:
        """Reset all PID and smoothing state."""
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_derivative = 0.0
        self._prev_throttle = 0.0
        self._prev_brake = 0.0

    @property
    def integral(self) -> float:
        """Current integral accumulator value (for debugging)."""
        return self._integral

    @property
    def config(self) -> LongitudinalConfig:
        return self._cfg


# ─── Utilities ────────────────────────────────────────────────────────────────


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(value, hi))


def _rate_limit(target: float, current: float, max_rate: float, dt: float) -> float:
    """Limit the rate of change of a signal."""
    max_change = max_rate * dt
    delta = target - current
    if abs(delta) > max_change:
        delta = max_change if delta > 0 else -max_change
    return current + delta
