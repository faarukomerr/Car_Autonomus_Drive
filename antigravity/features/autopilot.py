"""
antigravity.features.autopilot — Basic autonomous driving feature.

Orchestrates the full sense → plan → act pipeline for autonomous driving.
Manages activation, deactivation, and fallback logic.
"""

from __future__ import annotations

from typing import List, Optional

import structlog

from antigravity.common.constants import AUTOPILOT_MAX_SPEED_KMH, KMH_TO_MS
from antigravity.common.data_classes import DrivingState, TrajectoryPoint, VehicleCommand, WorldSnapshot
from antigravity.control.lateral import LateralController
from antigravity.control.longitudinal import LongitudinalController
from antigravity.control.vehicle_command import VehicleCommandBuilder
from antigravity.planning.behavioral_planner import BehavioralPlanner

logger = structlog.get_logger(__name__)


class Autopilot:
    """
    Basic autopilot that integrates planning and control for autonomous driving.

    Activation conditions:
    - Vehicle is not in emergency state
    - Speed is within operational limits
    """

    def __init__(
        self,
        max_speed_kmh: float = AUTOPILOT_MAX_SPEED_KMH,
    ) -> None:
        self._max_speed = max_speed_kmh * KMH_TO_MS
        self._active: bool = False
        self._behavioral_planner = BehavioralPlanner()
        self._long_ctrl = LongitudinalController()
        self._lat_ctrl = LateralController()

    @property
    def is_active(self) -> bool:
        return self._active

    def activate(self) -> None:
        """Activate the autopilot."""
        self._active = True
        self._long_ctrl.reset()
        logger.info("autopilot_activated")

    def deactivate(self) -> None:
        """Deactivate the autopilot."""
        self._active = False
        logger.info("autopilot_deactivated")

    def step(
        self,
        snapshot: WorldSnapshot,
        trajectory: Optional[List[TrajectoryPoint]] = None,
        dt: float = 0.05,
    ) -> VehicleCommand:
        """
        Execute one step of the autopilot.

        Args:
            snapshot: Current world state.
            trajectory: Pre-computed trajectory (optional).
            dt: Time delta for controllers.

        Returns:
            VehicleCommand to apply.
        """
        if not self._active:
            return VehicleCommand()

        # Update behavioral planner
        state = self._behavioral_planner.update(snapshot)

        # Emergency brake override
        if state == DrivingState.EMERGENCY_BRAKE:
            logger.warning("emergency_brake_triggered")
            return VehicleCommandBuilder.build(throttle=0.0, steer=0.0, brake=1.0)

        # Compute target speed
        target_speed = min(self._behavioral_planner.target_speed, self._max_speed)

        # Longitudinal control
        throttle, brake = self._long_ctrl.compute(target_speed, snapshot.ego.speed, dt)

        # Lateral control
        steer = 0.0
        if trajectory and len(trajectory) > 1:
            target = trajectory[min(5, len(trajectory) - 1)]  # Look ahead a few points
            steer = self._lat_ctrl.compute(
                ego_x=snapshot.ego.x,
                ego_y=snapshot.ego.y,
                ego_yaw=snapshot.ego.yaw,
                ego_speed=snapshot.ego.speed,
                target_x=target.x,
                target_y=target.y,
                target_heading=target.heading,
            )

        return VehicleCommandBuilder.build(throttle=throttle, steer=steer, brake=brake)
