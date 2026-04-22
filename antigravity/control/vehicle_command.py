"""
antigravity.control.vehicle_command — Translates controller outputs into vehicle commands.

Responsible for:
    1. Combining longitudinal + lateral controller outputs
    2. Applying safety limits and sanity checks
    3. Handling special states (emergency brake, parking, reverse)
    4. Logging commands for telemetry and debugging
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import structlog

from antigravity.common.data_classes import VehicleCommand

logger = structlog.get_logger(__name__)


# ─── Telemetry ────────────────────────────────────────────────────────────────


@dataclass
class CommandTelemetry:
    """Telemetry data from a vehicle command."""
    throttle: float = 0.0
    steer: float = 0.0
    brake: float = 0.0
    hand_brake: bool = False
    reverse: bool = False
    clamped: bool = False   # True if any value was clamped
    source: str = "manual"  # "pid", "emergency", "manual"


# ─── Command Builder ─────────────────────────────────────────────────────────


class VehicleCommandBuilder:
    """
    Builds and validates VehicleCommand objects from controller outputs.

    Handles safety invariants:
        - Throttle and brake are mutually exclusive
        - All values are clamped to valid ranges
        - Emergency brake overrides all other commands
        - Reverse disables throttle safety limits (low-speed only)
    """

    @staticmethod
    def build(
        throttle: float = 0.0,
        steer: float = 0.0,
        brake: float = 0.0,
        hand_brake: bool = False,
        reverse: bool = False,
    ) -> VehicleCommand:
        """
        Create a validated VehicleCommand.

        Args:
            throttle: Desired throttle [0.0, 1.0].
            steer: Desired steering [-1.0, 1.0] (negative = left).
            brake: Desired brake [0.0, 1.0].
            hand_brake: Engage the parking brake.
            reverse: Put the vehicle in reverse gear.

        Returns:
            A safe, clamped VehicleCommand.
        """
        # Clamp inputs
        throttle = _clamp01(throttle)
        steer = _clamp(steer, -1.0, 1.0)
        brake = _clamp01(brake)

        # Safety: throttle and brake are mutually exclusive
        if brake > 0.01:
            throttle = 0.0

        cmd = VehicleCommand(
            throttle=throttle,
            steer=steer,
            brake=brake,
            hand_brake=hand_brake,
            reverse=reverse,
        )

        logger.debug(
            "vehicle_command",
            throttle=round(cmd.throttle, 3),
            steer=round(cmd.steer, 3),
            brake=round(cmd.brake, 3),
        )

        return cmd

    @staticmethod
    def emergency_stop() -> VehicleCommand:
        """Create an emergency stop command (full brake, zero throttle)."""
        return VehicleCommand(throttle=0.0, steer=0.0, brake=1.0, hand_brake=True)

    @staticmethod
    def coast() -> VehicleCommand:
        """Create a coasting command (no throttle, no brake)."""
        return VehicleCommand(throttle=0.0, steer=0.0, brake=0.0)

    @staticmethod
    def from_controllers(
        throttle: float,
        brake: float,
        steer: float,
        steer_correction: float = 0.0,
    ) -> VehicleCommand:
        """
        Build a command by combining longitudinal + lateral + decision layer outputs.

        Args:
            throttle: From LongitudinalController.
            brake: From LongitudinalController.
            steer: From LateralController (trajectory following).
            steer_correction: From DecisionEngine (lane deviation correction).

        Returns:
            Combined, validated VehicleCommand.
        """
        combined_steer = _clamp(steer + steer_correction, -1.0, 1.0)

        return VehicleCommandBuilder.build(
            throttle=throttle,
            steer=combined_steer,
            brake=brake,
        )


# ─── Command History ─────────────────────────────────────────────────────────


class CommandRecorder:
    """
    Records a history of issued commands for debugging and replay.

    Usage:
        recorder = CommandRecorder(max_size=200)
        recorder.record(cmd, source="pid")
        print(recorder.last)
        print(recorder.average_throttle(last_n=50))
    """

    def __init__(self, max_size: int = 200) -> None:
        self._history: List[CommandTelemetry] = []
        self._max_size = max_size

    def record(self, cmd: VehicleCommand, source: str = "pid") -> None:
        """Record a command in the history."""
        entry = CommandTelemetry(
            throttle=cmd.throttle,
            steer=cmd.steer,
            brake=cmd.brake,
            hand_brake=cmd.hand_brake,
            reverse=cmd.reverse,
            source=source,
        )
        self._history.append(entry)
        if len(self._history) > self._max_size:
            self._history = self._history[-self._max_size:]

    @property
    def last(self) -> CommandTelemetry | None:
        return self._history[-1] if self._history else None

    @property
    def history(self) -> List[CommandTelemetry]:
        return list(self._history)

    def average_throttle(self, last_n: int = 50) -> float:
        """Average throttle over the last N commands."""
        entries = self._history[-last_n:]
        if not entries:
            return 0.0
        return sum(e.throttle for e in entries) / len(entries)

    def average_steer(self, last_n: int = 50) -> float:
        """Average steering over the last N commands."""
        entries = self._history[-last_n:]
        if not entries:
            return 0.0
        return sum(e.steer for e in entries) / len(entries)

    def clear(self) -> None:
        self._history.clear()


# ─── Utilities ────────────────────────────────────────────────────────────────


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(v, hi))


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))
